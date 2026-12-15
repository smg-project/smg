use std::{
    collections::BTreeSet,
    sync::atomic::{AtomicUsize, Ordering},
};

use smg_mesh::{MeshKV, StreamConfig, StreamRouting};

use super::*;
use crate::{
    config::types::PolicyConfig,
    mesh::wiring::PolicyRegistryTreeHandle,
    policies::{CacheAwareConfig, CacheAwarePolicy, PolicyRegistry},
};

fn td_namespace(mesh: &MeshKV) -> Arc<StreamNamespace> {
    mesh.configure_stream_prefix(
        PREFIX,
        StreamConfig {
            max_buffer_bytes: 64 * 1024,
            routing: StreamRouting::Broadcast,
        },
    )
}

fn req_namespace(mesh: &MeshKV) -> Arc<StreamNamespace> {
    mesh.configure_stream_prefix(
        REPAIR_REQUEST_PREFIX,
        StreamConfig {
            max_buffer_bytes: 64 * 1024,
            routing: StreamRouting::Targeted,
        },
    )
}

fn page_namespace(mesh: &MeshKV) -> Arc<StreamNamespace> {
    mesh.configure_stream_prefix(
        REPAIR_PAGE_PREFIX,
        StreamConfig {
            // Generous so tests with multi-MB pages don't
            // FIFO-evict before assertions inspect them.
            max_buffer_bytes: 8 * 1024 * 1024,
            routing: StreamRouting::Targeted,
        },
    )
}

fn delta(hash: u64, worker: &str) -> TreeDelta {
    TreeDelta {
        tree_kind: TreeKind::String,
        node_hash: hash,
        worker_url: worker.into(),
        epoch: 1,
    }
}

/// Test-only [`TreeHandle`]: a set of known `(model, kind,
/// hash)` tuples plus a log of every applied call so tests
/// can assert on apply-side effects. Apply succeeds (returns
/// `true`) iff the hash is in the known set. `streams` lets
/// d-2b tests pre-load `RepairEntry` sequences for
/// `open_repair_stream` lookups.
#[derive(Debug, Default)]
struct MockTreeHandle {
    known: DashMap<(String, TreeKind, u64), ()>,
    applied: Mutex<Vec<(String, TreeKind, u64, String)>>,
    streams: DashMap<(String, TreeKind), Vec<RepairEntry>>,
    bound: Mutex<Vec<(u64, Vec<RepairEntry>)>>,
    applied_pages: Mutex<Vec<TreeRepairPage>>,
    seed_states: DashMap<(String, TreeKind), TreeSeedState>,
    apply_gate: Mutex<Option<Arc<WalkGate>>>,
    insert_gate: Mutex<Option<(u64, Arc<WalkGate>)>>,
}

impl MockTreeHandle {
    fn mark_known(&self, model_id: &str, tree_kind: TreeKind, node_hash: u64) {
        self.known
            .insert((model_id.to_string(), tree_kind, node_hash), ());
    }

    fn set_seed_state(&self, model_id: &str, tree_kind: TreeKind, state: TreeSeedState) {
        self.seed_states
            .insert((model_id.to_string(), tree_kind), state);
    }

    fn applied_calls(&self) -> Vec<(String, TreeKind, u64, String)> {
        self.applied.lock().clone()
    }

    fn set_repair_stream(&self, model_id: &str, tree_kind: TreeKind, entries: Vec<RepairEntry>) {
        self.streams
            .insert((model_id.to_string(), tree_kind), entries);
    }
}

impl TreeHandle for MockTreeHandle {
    fn apply_known_remote_insert(
        &self,
        model_id: &str,
        tree_kind: TreeKind,
        node_hash: u64,
        worker_url: &str,
    ) -> bool {
        let mut slot = self.insert_gate.lock();
        let gate = slot
            .as_ref()
            .is_some_and(|(h, _)| *h == node_hash)
            .then(|| slot.take().unwrap().1);
        drop(slot);
        if let Some(gate) = gate {
            gate.pause();
        }
        if !self
            .known
            .contains_key(&(model_id.to_string(), tree_kind, node_hash))
        {
            return false;
        }
        self.applied.lock().push((
            model_id.to_string(),
            tree_kind,
            node_hash,
            worker_url.to_string(),
        ));
        true
    }

    fn tree_seed_state(&self, model_id: &str, tree_kind: TreeKind) -> TreeSeedState {
        self.seed_states
            .get(&(model_id.to_string(), tree_kind))
            .map_or(TreeSeedState::Unseeded(1), |s| *s.value())
    }

    fn open_repair_stream(
        &self,
        model_id: &str,
        tree_kind: TreeKind,
    ) -> Option<Box<dyn Iterator<Item = RepairEntry> + Send>> {
        let entries = self.streams.get(&(model_id.to_string(), tree_kind))?;
        Some(Box::new(entries.value().clone().into_iter()))
    }

    fn open_repair_stream_bound(
        &self,
        model_id: &str,
        tree_kind: TreeKind,
        policy_id: Option<u64>,
        _: Option<u64>,
    ) -> Option<(u64, Box<dyn Iterator<Item = RepairEntry> + Send>)> {
        let b = self.bound.lock();
        if !b.is_empty() {
            let s = match policy_id {
                Some(id) => b.iter().find(|(pid, _)| *pid == id),
                None => b.iter().find(|(_, e)| !e.is_empty()).or_else(|| b.last()),
            }?;
            return Some((s.0, Box::new(s.1.clone().into_iter())));
        }
        drop(b);
        self.open_repair_stream(model_id, tree_kind).map(|s| (0, s))
    }

    fn apply_repair_page(&self, page: &TreeRepairPage) -> usize {
        // Variant-matching count: only entries whose variant
        // matches `page.tree_kind` count toward the applied
        // total — mirroring the production impl's semantics.
        let applied = page
            .entries
            .iter()
            .filter(|e| {
                matches!(
                    (page.tree_kind, e),
                    (TreeKind::String, RepairEntry::String { .. })
                        | (TreeKind::Token, RepairEntry::Token { .. })
                )
            })
            .count();
        self.applied_pages.lock().push(page.clone());
        if let Some(gate) = self.apply_gate.lock().take() {
            gate.pause();
        }
        applied
    }
}

fn empty_handle() -> Arc<MockTreeHandle> {
    Arc::new(MockTreeHandle::default())
}

/// Test-only [`PeerList`] returning a fixed list of peers.
#[derive(Debug, Default)]
struct MockPeerList {
    peers: Mutex<Vec<String>>,
}

impl MockPeerList {
    fn with(peers: &[&str]) -> Arc<Self> {
        Arc::new(Self {
            peers: Mutex::new(peers.iter().map(|s| (*s).into()).collect()),
        })
    }
}

impl PeerList for MockPeerList {
    fn alive_peers(&self) -> Vec<String> {
        self.peers.lock().clone()
    }
}

fn empty_peers() -> Arc<MockPeerList> {
    Arc::new(MockPeerList::default())
}

/// The adapter the tests drive: the three namespaces over `mesh`, `tree`
/// behind it, `peers` in reach, named `node-a`.
fn adapter_over(
    mesh: &MeshKV,
    tree: Arc<dyn TreeHandle>,
    peers: Arc<dyn PeerList>,
) -> Arc<TreeSyncAdapter> {
    let td = td_namespace(mesh);
    let req = req_namespace(mesh);
    let pages = page_namespace(mesh);
    TreeSyncAdapter::new(td, req, pages, tree, peers, "node-a".into())
}

fn adapter_with_empty_handle(mesh: &MeshKV) -> Arc<TreeSyncAdapter> {
    adapter_over(mesh, empty_handle(), empty_peers())
}

#[tokio::test]
async fn tree_delta_bincode_round_trip() {
    let batch = vec![
        TreeDelta {
            tree_kind: TreeKind::String,
            node_hash: 7,
            worker_url: "http://w1".into(),
            epoch: 42,
        },
        TreeDelta {
            tree_kind: TreeKind::Token,
            node_hash: u64::MAX,
            worker_url: "http://w2".into(),
            epoch: 0,
        },
    ];
    let bytes = bincode::serialize(&batch).unwrap();
    let decoded: Vec<TreeDelta> = bincode::deserialize(&bytes).unwrap();
    assert_eq!(decoded, batch);
}

#[tokio::test]
async fn on_local_insert_buffers_per_model() {
    let mesh = MeshKV::new("node-a".into());
    let adapter = adapter_with_empty_handle(&mesh);

    adapter.on_local_insert("model-1", delta(1, "http://w1"));
    adapter.on_local_insert("model-1", delta(2, "http://w1"));
    adapter.on_local_insert("model-2", delta(3, "http://w2"));

    assert_eq!(adapter.pending_deltas.get("model-1").unwrap().len(), 2);
    assert_eq!(adapter.pending_deltas.get("model-2").unwrap().len(), 1);
}

#[tokio::test]
async fn inserts_after_the_first_land_in_the_same_buffer_in_order() {
    // The first insert of a model builds its buffer; the inserts after it
    // find the buffer by a borrowed lookup. All land in one buffer, in
    // order, drain as one batch, and an insert after the drain rebuilds
    // the buffer.
    let mesh = MeshKV::new("node-a".into());
    let adapter = adapter_with_empty_handle(&mesh);

    adapter.on_local_insert("model-1", delta(1, "http://w1"));
    adapter.on_local_insert("model-1", delta(2, "http://w1"));
    adapter.on_local_insert("model-1", delta(3, "http://w2"));

    let hashes: Vec<u64> = adapter
        .pending_deltas
        .get("model-1")
        .unwrap()
        .iter()
        .map(|d| d.node_hash)
        .collect();
    assert_eq!(hashes, [1, 2, 3]);

    let entries = adapter.drain_pending_deltas();
    assert_eq!(entries.len(), 1, "one batch for the model");
    let batch: Vec<TreeDelta> = bincode::deserialize(&entries[0].1).unwrap();
    let drained: Vec<u64> = batch.iter().map(|d| d.node_hash).collect();
    assert_eq!(drained, [1, 2, 3]);
    assert!(
        adapter.pending_deltas.get("model-1").is_none(),
        "the drain takes the buffer with it"
    );

    adapter.on_local_insert("model-1", delta(4, "http://w1"));
    assert_eq!(
        adapter.pending_deltas.get("model-1").unwrap().len(),
        1,
        "an insert after the drain rebuilds the buffer"
    );
}

#[tokio::test]
async fn drain_batches_per_model_and_clears_buffer() {
    let mesh = MeshKV::new("node-a".into());
    let adapter = adapter_with_empty_handle(&mesh);

    adapter.on_local_insert("model-1", delta(1, "http://w1"));
    adapter.on_local_insert("model-1", delta(2, "http://w1"));
    adapter.on_local_insert("model-2", delta(3, "http://w2"));

    let entries = adapter.drain_pending_deltas();
    assert_eq!(entries.len(), 2, "one batch per model");

    // Each batch round-trips into the original per-model deltas.
    let mut by_key: std::collections::HashMap<String, Vec<TreeDelta>> =
        std::collections::HashMap::new();
    for (key, bytes) in entries {
        let batch: Vec<TreeDelta> = bincode::deserialize(&bytes).unwrap();
        by_key.insert(key, batch);
    }
    assert_eq!(by_key.get("td:model-1").unwrap().len(), 2);
    assert_eq!(by_key.get("td:model-2").unwrap().len(), 1);

    // Buffer is emptied on drain so the next round starts fresh.
    assert!(adapter.pending_deltas.is_empty());
}

#[tokio::test]
async fn drain_skips_empty_model_buffers() {
    // Cleared model buckets must not emit empty batches.
    let mesh = MeshKV::new("node-a".into());
    let adapter = adapter_with_empty_handle(&mesh);

    adapter
        .pending_deltas
        .insert("model-empty".into(), Vec::new());

    let entries = adapter.drain_pending_deltas();
    assert!(entries.is_empty());
}

#[tokio::test]
async fn start_registers_drain_with_mesh_round_collector() {
    // End-to-end outbound: start → drain registration →
    // collect_round_batch pulls our entries.
    let mesh = MeshKV::new("node-a".into());
    let adapter = adapter_with_empty_handle(&mesh);
    adapter.start();

    adapter.on_local_insert("model-1", delta(10, "http://w1"));
    adapter.on_local_insert("model-2", delta(20, "http://w2"));

    let round = mesh.collect_round_batch();
    let keys: HashSet<String> = round.drain_entries.iter().map(|(k, _)| k.clone()).collect();
    assert!(keys.contains("td:model-1"));
    assert!(keys.contains("td:model-2"));
}

#[tokio::test]
async fn drain_closure_uses_weak_reference() {
    // Dropping the last strong Arc must actually drop the
    // adapter; a strong Arc in the drain closure would cycle
    // through DrainRegistry and leak it.
    let mesh = MeshKV::new("node-a".into());
    let adapter = adapter_with_empty_handle(&mesh);
    adapter.start();

    let weak = Arc::downgrade(&adapter);
    drop(adapter);
    assert!(
        weak.upgrade().is_none(),
        "drain closure must not strongly hold the adapter",
    );

    // Drain is now a no-op; round produces no td: entries.
    let round = mesh.collect_round_batch();
    let td_entries: Vec<_> = round
        .drain_entries
        .iter()
        .filter(|(k, _)| k.starts_with("td:"))
        .collect();
    assert!(td_entries.is_empty());
}

#[tokio::test]
async fn handle_incoming_batch_applies_known_and_skips_unknown() {
    // Known deltas hit `apply_known_remote_insert`; unknown
    // ones don't (and trigger repair, exercised in dedicated
    // tests below). Kinds must not alias: same hash on a
    // different `TreeKind` is a different (model, kind, hash)
    // tuple and stays unknown.
    let mesh = MeshKV::new("node-a".into());
    let tree = Arc::new(MockTreeHandle::default());
    tree.mark_known("model-1", TreeKind::String, 42);
    let adapter = adapter_over(&mesh, tree.clone(), MockPeerList::with(&["node-b"]));

    let batch = vec![
        TreeDelta {
            tree_kind: TreeKind::String,
            node_hash: 42, // known
            worker_url: "http://w1".into(),
            epoch: 1,
        },
        TreeDelta {
            tree_kind: TreeKind::String,
            node_hash: 99, // unknown
            worker_url: "http://w2".into(),
            epoch: 1,
        },
        TreeDelta {
            tree_kind: TreeKind::Token,
            node_hash: 42, // same hash, different kind — must not alias
            worker_url: "http://w3".into(),
            epoch: 1,
        },
    ];
    let bytes = Bytes::from(bincode::serialize(&batch).unwrap());
    adapter.handle_incoming_batch("model-1", &[bytes]);

    let applied = tree.applied_calls();
    assert_eq!(
        applied,
        vec![(
            "model-1".to_string(),
            TreeKind::String,
            42,
            "http://w1".to_string(),
        )],
        "only the (String, 42) delta applied; unknown String:99 and Token:42 did not",
    );
}

/// A remote delta's lines name its worker masked, applied or not: the
/// address is the one the publishing gateway registered. The tree is still
/// given it whole, as the key its tenants are held under.
#[tokio::test]
async fn a_remote_deltas_lines_name_its_worker_masked() {
    use crate::observability::logging::test_support::every_line;
    let logs = every_line();
    let mesh = MeshKV::new("node-a".into());
    let tree = Arc::new(MockTreeHandle::default());
    tree.mark_known("model-1", TreeKind::String, 42);
    let adapter = adapter_over(&mesh, tree.clone(), MockPeerList::with(&["node-b"]));
    let worker = "http://user:s3cret@w1:8000/v1?token=s3cret";

    let batch = vec![delta(42, worker), delta(99, worker)];
    let bytes = Bytes::from(bincode::serialize(&batch).unwrap());
    adapter.handle_incoming_batch("model-1", &[bytes]);

    assert_eq!(
        tree.applied_calls(),
        vec![(
            "model-1".to_string(),
            TreeKind::String,
            42,
            worker.to_string()
        )]
    );
    logs.assert(|lines: &[&str]| {
        for message in [
            "applied remote tenant delta against local tree",
            "unknown remote tenant delta hash, requesting repair",
        ] {
            let line = lines
                .iter()
                .find(|line| line.contains(message))
                .ok_or_else(|| format!("no line: {message}"))?;
            if !line.contains("worker_url=http://***@w1:8000/v1 ") {
                return Err(format!("the worker is not named masked: {line}"));
            }
        }
        match lines.iter().find(|line| line.contains("s3cret")) {
            Some(line) => Err(format!("a line carries the secret: {line}")),
            None => Ok(()),
        }
    });
}

#[tokio::test]
async fn handle_incoming_batch_ignores_malformed_payload() {
    // Corrupt batch → no propagation, no panic.
    let mesh = MeshKV::new("node-a".into());
    let adapter = adapter_with_empty_handle(&mesh);

    adapter.handle_incoming_batch("model-1", &[Bytes::from_static(b"not-bincode")]);
}

/// A fragment set that does not decode is dropped on each of the three
/// paths with one warning and nothing else: no delta reaches the tree, no
/// page is published, no repair session is opened.
#[tokio::test]
async fn an_undecodable_payload_is_dropped_with_one_warning_on_each_path() {
    use crate::observability::logging::test_support::every_line;
    let logs = every_line();
    let mesh = MeshKV::new("node-a".into());
    let adapter = adapter_with_empty_handle(&mesh);
    let garbage = [Bytes::from_static(b"not-bincode")];

    adapter.handle_incoming_batch("model-1", &garbage);
    adapter.handle_incoming_repair_request(&garbage);
    adapter.handle_incoming_repair_page(&garbage);
    tokio::task::yield_now().await;

    assert!(adapter.outstanding_repairs.is_empty());
    assert!(drain_page_publishes(&mesh).is_empty());
    logs.assert(|lines: &[&str]| {
        let warnings = lines
            .iter()
            .filter(|line| line.contains("WARN") && line.contains("failed to decode"))
            .count();
        if warnings == 3 {
            Ok(())
        } else {
            Err(format!("{warnings} decode warnings, expected one per path"))
        }
    });
}

#[tokio::test]
#[should_panic(expected = "TreeSyncAdapter requires a tenant-delta namespace scoped to `td:`")]
async fn new_rejects_wrong_td_prefix() {
    // Pass the repair-request namespace as the td: arg.
    let mesh = MeshKV::new("node-a".into());
    let req = req_namespace(&mesh);
    let pages = page_namespace(&mesh);
    let req_again = mesh.configure_stream_prefix(
        "td-misnamed:",
        StreamConfig {
            max_buffer_bytes: 64 * 1024,
            routing: StreamRouting::Broadcast,
        },
    );
    let tree: Arc<dyn TreeHandle> = empty_handle();
    let peers: Arc<dyn PeerList> = empty_peers();
    let _ = TreeSyncAdapter::new(req_again, req, pages, tree, peers, "node-a".into());
}

#[tokio::test]
#[should_panic(
    expected = "TreeSyncAdapter requires a repair-request namespace scoped to `tree:req:`"
)]
async fn new_rejects_wrong_repair_prefix() {
    // Pass the td: namespace as the repair-request arg.
    let mesh = MeshKV::new("node-a".into());
    let td = td_namespace(&mesh);
    let pages = page_namespace(&mesh);
    let td_again = mesh.configure_stream_prefix(
        "td-also:",
        StreamConfig {
            max_buffer_bytes: 64 * 1024,
            routing: StreamRouting::Broadcast,
        },
    );
    let tree: Arc<dyn TreeHandle> = empty_handle();
    let peers: Arc<dyn PeerList> = empty_peers();
    let _ = TreeSyncAdapter::new(td, td_again, pages, tree, peers, "node-a".into());
}

#[tokio::test]
#[should_panic(expected = "node_name must not be empty")]
async fn new_rejects_empty_node_name() {
    let mesh = MeshKV::new("node-a".into());
    let td = td_namespace(&mesh);
    let req = req_namespace(&mesh);
    let pages = page_namespace(&mesh);
    let tree: Arc<dyn TreeHandle> = empty_handle();
    let peers: Arc<dyn PeerList> = empty_peers();
    let _ = TreeSyncAdapter::new(td, req, pages, tree, peers, String::new());
}

#[tokio::test]
#[should_panic(expected = "drain already registered for prefix 'td:'")]
async fn start_is_fused() {
    // Second start must panic at the mesh's
    // one-drain-per-prefix invariant.
    let mesh = MeshKV::new("node-a".into());
    let adapter = adapter_with_empty_handle(&mesh);
    adapter.start();
    adapter.start();
}

#[tokio::test]
async fn tree_repair_request_bincode_round_trip() {
    let req = TreeRepairRequest {
        session_id: Uuid::now_v7(),
        requester_peer_id: "node-a".into(),
        target_peer_id: "node-b".into(),
        model_id: "model-1".into(),
        tree_kind: TreeKind::Token,
        cursor: Some(vec![1, 2, 3]),
        reason: RepairReason::UnknownHash(42),
    };
    let bytes = bincode::serialize(&req).unwrap();
    let decoded: TreeRepairRequest = bincode::deserialize(&bytes).unwrap();
    assert_eq!(decoded, req);
}

/// Drain the targeted-stream side buffer for repair requests
/// so we can inspect what the adapter published.
fn drain_repair_publishes(mesh: &MeshKV) -> Vec<(String, String, Bytes)> {
    let round = mesh.collect_round_batch();
    round
        .targeted_entries
        .into_iter()
        .filter(|(_, key, _)| key.starts_with(REPAIR_REQUEST_PREFIX))
        .collect()
}

#[tokio::test]
async fn unknown_hash_publishes_repair_request_to_alive_peer() {
    let mesh = MeshKV::new("node-a".into());
    let adapter = adapter_over(&mesh, empty_handle(), MockPeerList::with(&["node-b"]));

    // Single unknown delta → one targeted publish to node-b.
    let batch = vec![delta(99, "http://w1")];
    let bytes = Bytes::from(bincode::serialize(&batch).unwrap());
    adapter.handle_incoming_batch("model-1", &[bytes]);

    let publishes = drain_repair_publishes(&mesh);
    assert_eq!(publishes.len(), 1, "exactly one repair request");
    let (target, key, payload) = &publishes[0];
    assert_eq!(target, "node-b");
    assert!(key.starts_with(REPAIR_REQUEST_PREFIX));

    let request: TreeRepairRequest = bincode::deserialize(payload).unwrap();
    assert_eq!(request.requester_peer_id, "node-a");
    assert_eq!(request.target_peer_id, "node-b");
    assert_eq!(request.model_id, "model-1");
    assert_eq!(request.tree_kind, TreeKind::String);
    assert_eq!(request.reason, RepairReason::UnknownHash(99));
    assert!(request.cursor.is_none());

    // Outstanding-session bookkeeping records the in-flight key.
    assert!(adapter
        .outstanding_repairs
        .contains_key(&("model-1".to_string(), TreeKind::String)),);
}

#[tokio::test]
async fn coalesces_duplicate_repair_for_same_model_kind() {
    // Two unknown hashes for the same (model, kind) within one
    // batch must produce only one repair request — the
    // in-flight session covers both.
    let mesh = MeshKV::new("node-a".into());
    let adapter = adapter_over(&mesh, empty_handle(), MockPeerList::with(&["node-b"]));

    let batch = vec![delta(101, "http://w1"), delta(102, "http://w2")];
    let bytes = Bytes::from(bincode::serialize(&batch).unwrap());
    adapter.handle_incoming_batch("model-1", &[bytes]);

    let publishes = drain_repair_publishes(&mesh);
    assert_eq!(publishes.len(), 1, "duplicate request should coalesce");
}

#[tokio::test]
async fn separate_kinds_get_separate_repair_sessions() {
    // String and Token unknown hashes for the same model are
    // distinct sessions — coalescing keys on (model, kind).
    let mesh = MeshKV::new("node-a".into());
    let adapter = adapter_over(&mesh, empty_handle(), MockPeerList::with(&["node-b"]));

    let batch = vec![
        TreeDelta {
            tree_kind: TreeKind::String,
            node_hash: 1,
            worker_url: "http://w1".into(),
            epoch: 1,
        },
        TreeDelta {
            tree_kind: TreeKind::Token,
            node_hash: 1,
            worker_url: "http://w2".into(),
            epoch: 1,
        },
    ];
    let bytes = Bytes::from(bincode::serialize(&batch).unwrap());
    adapter.handle_incoming_batch("model-1", &[bytes]);

    let publishes = drain_repair_publishes(&mesh);
    assert_eq!(publishes.len(), 2, "one per (model, kind) pair");
}

#[tokio::test]
async fn no_alive_peers_skips_repair_silently() {
    // Empty peer list → no publish, no panic, and no entry
    // recorded so a future delta retries once peers come up.
    let mesh = MeshKV::new("node-a".into());
    let adapter = adapter_with_empty_handle(&mesh);

    let batch = vec![delta(99, "http://w1")];
    let bytes = Bytes::from(bincode::serialize(&batch).unwrap());
    adapter.handle_incoming_batch("model-1", &[bytes]);

    let publishes = drain_repair_publishes(&mesh);
    assert!(publishes.is_empty(), "no peers means nothing published");
    assert!(
        adapter.outstanding_repairs.is_empty(),
        "no session recorded so the next delta can retry",
    );
}

#[tokio::test]
async fn no_policy_skips_repair_request_for_unknown_hash() {
    let (mesh, tree) = (MeshKV::new("node-a".into()), empty_handle());
    tree.set_seed_state("model-1", TreeKind::String, TreeSeedState::NoPolicy);
    let adapter = adapter_over(&mesh, tree, MockPeerList::with(&["node-b"]));
    let bytes = Bytes::from(bincode::serialize(&vec![delta(99, "http://w1")]).unwrap());
    adapter.handle_incoming_batch("model-1", &[bytes]);
    assert!(drain_repair_publishes(&mesh).is_empty() && adapter.outstanding_repairs.is_empty());
}

#[tokio::test]
async fn known_hashes_do_not_trigger_repair() {
    let mesh = MeshKV::new("node-a".into());
    let tree = Arc::new(MockTreeHandle::default());
    tree.mark_known("model-1", TreeKind::String, 42);
    let adapter = adapter_over(&mesh, tree.clone(), MockPeerList::with(&["node-b"]));

    let batch = vec![delta(42, "http://w1")];
    let bytes = Bytes::from(bincode::serialize(&batch).unwrap());
    adapter.handle_incoming_batch("model-1", &[bytes]);

    let publishes = drain_repair_publishes(&mesh);
    assert!(publishes.is_empty(), "known hash skips repair entirely");
}

// ----- d-2b: repair page wire format + responder -----

fn string_entry(path: &str, tenants: &[(&str, u64)]) -> RepairEntry {
    RepairEntry::String {
        path: path.into(),
        tenants: tenants.iter().map(|(t, e)| (Arc::from(*t), *e)).collect(),
    }
}

fn token_entry(tokens: &[u32], tenants: &[(&str, u64)]) -> RepairEntry {
    RepairEntry::Token {
        tokens: tokens.to_vec(),
        tenants: tenants.iter().map(|(t, e)| (Arc::from(*t), *e)).collect(),
    }
}

fn drain_page_publishes(mesh: &MeshKV) -> Vec<(String, String, Bytes)> {
    let round = mesh.collect_round_batch();
    round
        .targeted_entries
        .into_iter()
        .filter(|(_, key, _)| key.starts_with(REPAIR_PAGE_PREFIX))
        .collect()
}

fn make_request(
    session_id: Uuid,
    target: &str,
    requester: &str,
    model_id: &str,
    kind: TreeKind,
    cursor: Option<Vec<u8>>,
) -> TreeRepairRequest {
    TreeRepairRequest {
        session_id,
        requester_peer_id: requester.into(),
        target_peer_id: target.into(),
        model_id: model_id.into(),
        tree_kind: kind,
        cursor,
        reason: RepairReason::UnknownHash(0xdead_beef),
    }
}

#[tokio::test]
async fn repair_entry_and_page_round_trip_through_bincode() {
    let entries = vec![
        string_entry("hello", &[("worker-1", 7)]),
        string_entry("hello world", &[("worker-1", 8), ("worker-2", 9)]),
    ];
    let page = TreeRepairPage {
        session_id: Uuid::now_v7(),
        model_id: "model-1".into(),
        tree_kind: TreeKind::String,
        page_index: 3,
        entries: entries.clone(),
        next_cursor: Some(vec![1, 2, 3]),
        is_last: false,
    };
    let bytes = bincode::serialize(&page).unwrap();
    let decoded: TreeRepairPage = bincode::deserialize(&bytes).unwrap();
    assert_eq!(decoded, page);

    // Token variant round-trips too.
    let tk_entries = vec![token_entry(&[1, 2, 3, 4], &[("worker-1", 0)])];
    let tk_page = TreeRepairPage {
        session_id: Uuid::now_v7(),
        model_id: "model-2".into(),
        tree_kind: TreeKind::Token,
        page_index: 0,
        entries: tk_entries.clone(),
        next_cursor: None,
        is_last: true,
    };
    let bytes = bincode::serialize(&tk_page).unwrap();
    let decoded: TreeRepairPage = bincode::deserialize(&bytes).unwrap();
    assert_eq!(decoded, tk_page);
}

#[tokio::test]
async fn paging_drops_entries_above_wire_ceiling() {
    // Entry serialized size > REPAIR_ENTRY_HARD_CEILING must be
    // dropped, not emitted — otherwise the mesh chunking layer
    // would split the page across wire frames and the spec
    // forbids `tree:page:*` from entering that path.
    let huge_path: String = "x".repeat(REPAIR_ENTRY_HARD_CEILING + 1024);
    let small = string_entry("small", &[("w1", 1)]);
    let entries: Vec<RepairEntry> = vec![
        RepairEntry::String {
            path: huge_path,
            tenants: vec![(Arc::from("w1"), 0)],
        },
        small.clone(),
    ];

    let pager = PagingIter::new(
        Box::new(entries.into_iter()),
        Uuid::now_v7(),
        "m".into(),
        TreeKind::String,
        TREE_REPAIR_PAGE_BYTE_CAP,
        0,
        &|| true,
    );
    let pages: Vec<_> = pager.collect();
    // The huge entry is dropped; only `small` survives. We
    // should see exactly one page (the terminal one) carrying
    // just the small entry.
    let surviving: Vec<RepairEntry> = pages.iter().flat_map(|p| p.entries.clone()).collect();
    assert_eq!(surviving, vec![small], "huge entry dropped, small survives");
    assert!(pages.last().unwrap().is_last);
}

#[tokio::test]
async fn paging_pages_never_exceed_wire_ceiling() {
    // Invariant test: no `TreeRepairPage` produced by paging
    // serializes above `TREE_REPAIR_PAGE_HARD_CEILING`. Mix
    // entries at three sizes — small, between soft and hard,
    // and above hard — and assert every emitted page fits.
    let between = "y".repeat(TREE_REPAIR_PAGE_BYTE_CAP + 16 * 1024); // ~2 MB + 16 KB
    let above = "z".repeat(REPAIR_ENTRY_HARD_CEILING + 1024);

    let entries: Vec<RepairEntry> = vec![
        string_entry("small-1", &[("w1", 1)]),
        RepairEntry::String {
            path: between,
            tenants: vec![(Arc::from("w1"), 0)],
        },
        string_entry("small-2", &[("w1", 2)]),
        RepairEntry::String {
            path: above,
            tenants: vec![(Arc::from("w1"), 0)],
        },
        string_entry("small-3", &[("w1", 3)]),
    ];

    let pager = PagingIter::new(
        Box::new(entries.into_iter()),
        Uuid::now_v7(),
        "m".into(),
        TreeKind::String,
        TREE_REPAIR_PAGE_BYTE_CAP,
        0,
        &|| true,
    );
    let pages: Vec<_> = pager.collect();
    for (i, p) in pages.iter().enumerate() {
        let size = bincode::serialized_size(p).unwrap() as usize;
        assert!(
            size <= TREE_REPAIR_PAGE_HARD_CEILING,
            "page {i} (size {size}) exceeds hard wire ceiling \
                 ({TREE_REPAIR_PAGE_HARD_CEILING}) — would invoke \
                 multi-chunk path forbidden for tree:page:*",
        );
    }
}

#[tokio::test]
async fn paging_empty_stream_emits_one_is_last_page() {
    // Empty input → one page so the requester sees an ACK.
    let stream: Box<dyn Iterator<Item = RepairEntry> + Send> = Box::new(std::iter::empty());
    let pager = PagingIter::new(
        stream,
        Uuid::now_v7(),
        "m".into(),
        TreeKind::String,
        TREE_REPAIR_PAGE_BYTE_CAP,
        0,
        &|| true,
    );
    let pages: Vec<_> = pager.collect();
    assert_eq!(pages.len(), 1);
    assert!(pages[0].is_last);
    assert!(pages[0].entries.is_empty());
    assert!(pages[0].next_cursor.is_none());
    assert_eq!(pages[0].page_index, 0);
}

#[tokio::test]
async fn paging_chunks_by_byte_cap_and_marks_last() {
    // Build entries large enough that a tiny cap forces
    // multiple pages. Use ~1 KB string paths and a 4 KB
    // entry budget so each page holds ~3-4 entries.
    let big_path: String = "a".repeat(1024);
    let entries: Vec<RepairEntry> = (0..12)
        .map(|i| RepairEntry::String {
            path: format!("{big_path}-{i}"),
            tenants: vec![(Arc::from("worker-1"), i as u64)],
        })
        .collect();
    let total = entries.len();

    // 4 KB cap; entry size ~1 KB + bincode overhead.
    let pager = PagingIter::new(
        Box::new(entries.clone().into_iter()),
        Uuid::now_v7(),
        "m".into(),
        TreeKind::String,
        4 * 1024,
        0,
        &|| true,
    );
    let pages: Vec<_> = pager.collect();
    assert!(pages.len() >= 2, "small cap must produce multiple pages");

    // Total entries preserved; only the final page is marked
    // last; each non-last page carries a non-None cursor.
    let total_entries: usize = pages.iter().map(|p| p.entries.len()).sum();
    assert_eq!(total_entries, total);
    for (i, p) in pages.iter().enumerate() {
        let is_last = i == pages.len() - 1;
        assert_eq!(p.is_last, is_last, "page {i} is_last");
        assert_eq!(p.next_cursor.is_none(), is_last, "page {i} cursor parity");
        assert_eq!(p.page_index, i as u32, "page index sequential");
        // Every page that's not the last must have at least
        // one entry (we always pack at least one per page).
        if !is_last {
            assert!(!p.entries.is_empty(), "non-last page must be non-empty");
        }
    }

    // Each non-last page's serialized bincode size stays
    // close to the cap once header overhead is added back.
    for p in &pages {
        let size = bincode::serialized_size(p).unwrap() as usize;
        // Final page may be smaller; just assert non-final
        // pages don't exceed `cap + slop` for the slop budget
        // (header overhead already reserved).
        assert!(
            size <= 4 * 1024 + TREE_REPAIR_PAGE_HEADER_OVERHEAD,
            "page size {size} exceeds cap + header budget",
        );
    }
}

#[tokio::test]
async fn paging_oversized_single_entry_still_emits_one_per_page() {
    // A single entry larger than the cap must still go out
    // — we never produce an empty non-last page.
    let huge: RepairEntry = RepairEntry::String {
        path: "x".repeat(8 * 1024),
        tenants: vec![(Arc::from("w1"), 0)],
    };
    let pager = PagingIter::new(
        Box::new(vec![huge].into_iter()),
        Uuid::now_v7(),
        "m".into(),
        TreeKind::String,
        1024, // cap < entry size
        0,
        &|| true,
    );
    let pages: Vec<_> = pager.collect();
    assert_eq!(pages.len(), 1, "single entry yields exactly one page");
    assert!(pages[0].is_last);
    assert_eq!(pages[0].entries.len(), 1);
}

#[tokio::test]
async fn paging_cursor_resume_yields_same_total() {
    let big_path: String = "p".repeat(1024);
    let entries: Vec<RepairEntry> = (0..10)
        .map(|i| RepairEntry::String {
            path: format!("{big_path}-{i}"),
            tenants: vec![(Arc::from("w1"), i as u64)],
        })
        .collect();

    // Full pass.
    let full: Vec<RepairEntry> = PagingIter::new(
        Box::new(entries.clone().into_iter()),
        Uuid::now_v7(),
        "m".into(),
        TreeKind::String,
        4 * 1024,
        0,
        &|| true,
    )
    .flat_map(|p| p.entries)
    .collect();
    assert_eq!(full.len(), entries.len());
    assert_eq!(full, entries);

    // Resume halfway: skip 5 → final pass yields the last 5.
    let resumed: Vec<RepairEntry> = PagingIter::new(
        Box::new(entries.clone().into_iter()),
        Uuid::now_v7(),
        "m".into(),
        TreeKind::String,
        4 * 1024,
        5,
        &|| true,
    )
    .flat_map(|p| p.entries)
    .collect();
    assert_eq!(resumed.len(), 5);
    assert_eq!(resumed, entries[5..]);
}

#[tokio::test]
async fn paging_cursor_encodes_cumulative_count() {
    // Each non-last page's `next_cursor` must decode to the
    // total items consumed so far — usable as a resume key.
    let big_path: String = "c".repeat(1024);
    let entries: Vec<RepairEntry> = (0..8)
        .map(|i| RepairEntry::String {
            path: format!("{big_path}-{i}"),
            tenants: vec![(Arc::from("w1"), i as u64)],
        })
        .collect();
    let pager = PagingIter::new(
        Box::new(entries.into_iter()),
        Uuid::now_v7(),
        "m".into(),
        TreeKind::String,
        4 * 1024,
        0,
        &|| true,
    );
    let pages: Vec<_> = pager.collect();
    let mut running_total = 0usize;
    for (i, p) in pages.iter().enumerate() {
        running_total += p.entries.len();
        if i < pages.len() - 1 {
            let cursor_bytes = p.next_cursor.as_ref().expect("non-last has cursor");
            let decoded: u64 = bincode::deserialize(cursor_bytes).unwrap();
            assert_eq!(decoded as usize, running_total, "page {i} cursor matches");
        }
    }
}

#[tokio::test]
async fn responder_publishes_pages_targeted_at_requester() {
    let mesh = MeshKV::new("node-a".into());
    let tree = Arc::new(MockTreeHandle::default());
    tree.set_repair_stream(
        "model-1",
        TreeKind::String,
        vec![
            string_entry("hello", &[("w1", 1)]),
            string_entry("hello world", &[("w1", 2), ("w2", 3)]),
        ],
    );
    let adapter = adapter_over(&mesh, tree.clone(), MockPeerList::with(&["node-b"]));

    let session_id = Uuid::now_v7();
    let request = make_request(
        session_id,
        "node-a", // targeted at us
        "node-b", // requester
        "model-1",
        TreeKind::String,
        None,
    );
    adapter.respond_to_repair_request(request, || true);

    let publishes = drain_page_publishes(&mesh);
    assert!(
        !publishes.is_empty(),
        "responder must publish at least one page"
    );
    for (target, key, _payload) in &publishes {
        assert_eq!(target, "node-b", "all pages targeted at requester");
        let expected_prefix = format!("{REPAIR_PAGE_PREFIX}{session_id}:");
        assert!(
            key.starts_with(&expected_prefix),
            "key {key} matches tree:page:{session_id}:N",
        );
    }

    // Reconstruct the page sequence and verify entries cover
    // the input set.
    let mut all_entries: Vec<RepairEntry> = Vec::new();
    for (_, _, payload) in &publishes {
        let page: TreeRepairPage = bincode::deserialize(payload).unwrap();
        all_entries.extend(page.entries);
    }
    assert_eq!(all_entries.len(), 2);
}

#[tokio::test]
async fn responder_emits_empty_ack_for_unknown_model() {
    // Same shape as "tree exists but is empty" — one is_last
    // page with no entries — gives the requester an ACK.
    let mesh = MeshKV::new("node-a".into());
    let adapter = adapter_with_empty_handle(&mesh);

    let request = make_request(
        Uuid::now_v7(),
        "node-a",
        "node-b",
        "unknown-model",
        TreeKind::String,
        None,
    );
    adapter.respond_to_repair_request(request, || true);

    let publishes = drain_page_publishes(&mesh);
    assert_eq!(publishes.len(), 1, "exactly one ACK page");
    let page: TreeRepairPage = bincode::deserialize(&publishes[0].2).unwrap();
    assert!(page.is_last);
    assert!(page.entries.is_empty());
    assert!(page.next_cursor.is_none());
}

#[tokio::test]
async fn responder_drops_request_with_mismatched_target() {
    let mesh = MeshKV::new("node-a".into());
    let tree = Arc::new(MockTreeHandle::default());
    tree.set_repair_stream(
        "model-1",
        TreeKind::String,
        vec![string_entry("p", &[("w1", 1)])],
    );
    let adapter = adapter_over(&mesh, tree.clone(), empty_peers());

    // Target is some other peer — drop, no spawn, no publish.
    let request = make_request(
        Uuid::now_v7(),
        "node-elsewhere",
        "node-b",
        "model-1",
        TreeKind::String,
        None,
    );
    let bytes = bincode::serialize(&request).unwrap();
    adapter.handle_incoming_repair_request(&[Bytes::from(bytes)]);
    // Yield once to let any spurious spawn observe state;
    // none is expected.
    tokio::task::yield_now().await;

    let publishes = drain_page_publishes(&mesh);
    assert!(
        publishes.is_empty(),
        "mismatched target_peer_id must drop the request",
    );
}

#[tokio::test]
async fn responder_handles_two_distinct_sessions_independently() {
    let mesh = MeshKV::new("node-a".into());
    let tree = Arc::new(MockTreeHandle::default());
    tree.set_repair_stream(
        "model-1",
        TreeKind::String,
        vec![string_entry("a", &[("w1", 1)])],
    );
    tree.set_repair_stream(
        "model-2",
        TreeKind::Token,
        vec![token_entry(&[1, 2, 3], &[("w2", 2)])],
    );
    let adapter = adapter_over(&mesh, tree.clone(), empty_peers());

    let session_a = Uuid::now_v7();
    let session_b = Uuid::now_v7();
    adapter.respond_to_repair_request(
        make_request(
            session_a,
            "node-a",
            "node-b",
            "model-1",
            TreeKind::String,
            None,
        ),
        || true,
    );
    adapter.respond_to_repair_request(
        make_request(
            session_b,
            "node-a",
            "node-c",
            "model-2",
            TreeKind::Token,
            None,
        ),
        || true,
    );

    let publishes = drain_page_publishes(&mesh);
    let mut by_session: std::collections::HashMap<Uuid, Vec<TreeRepairPage>> =
        std::collections::HashMap::new();
    for (_, _, payload) in &publishes {
        let page: TreeRepairPage = bincode::deserialize(payload).unwrap();
        by_session.entry(page.session_id).or_default().push(page);
    }
    assert!(by_session.contains_key(&session_a));
    assert!(by_session.contains_key(&session_b));
    // Each session ends with exactly one is_last=true page.
    for pages in by_session.values() {
        let last = pages.iter().filter(|p| p.is_last).count();
        assert_eq!(last, 1, "each session has exactly one terminal page");
    }
}

#[tokio::test]
async fn responder_resumes_from_request_cursor() {
    let big_path: String = "r".repeat(1024);
    let canned: Vec<RepairEntry> = (0..6)
        .map(|i| RepairEntry::String {
            path: format!("{big_path}-{i}"),
            tenants: vec![(Arc::from("w1"), i as u64)],
        })
        .collect();
    let mesh = MeshKV::new("node-a".into());
    let tree = Arc::new(MockTreeHandle::default());
    tree.set_repair_stream("model-1", TreeKind::String, canned.clone());
    let adapter = adapter_over(&mesh, tree.clone(), empty_peers());

    // Resume at offset 4 → response covers the last 2 entries.
    let cursor = bincode::serialize(&4u64).unwrap();
    adapter.respond_to_repair_request(
        make_request(
            Uuid::now_v7(),
            "node-a",
            "node-b",
            "model-1",
            TreeKind::String,
            Some(cursor),
        ),
        || true,
    );

    let publishes = drain_page_publishes(&mesh);
    let mut all_entries: Vec<RepairEntry> = Vec::new();
    for (_, _, payload) in &publishes {
        let page: TreeRepairPage = bincode::deserialize(payload).unwrap();
        all_entries.extend(page.entries);
    }
    assert_eq!(all_entries.len(), 2);
    assert_eq!(all_entries, canned[4..]);
}

#[tokio::test]
#[should_panic(
    expected = "TreeSyncAdapter requires a repair-page namespace scoped to `tree:page:`"
)]
async fn new_rejects_wrong_pages_prefix() {
    // Pass the repair-request namespace as the pages arg.
    let mesh = MeshKV::new("node-a".into());
    let td = td_namespace(&mesh);
    let req = req_namespace(&mesh);
    let req_again = mesh.configure_stream_prefix(
        "tree:page-misnamed:",
        StreamConfig {
            max_buffer_bytes: 64 * 1024,
            routing: StreamRouting::Targeted,
        },
    );
    let tree: Arc<dyn TreeHandle> = empty_handle();
    let peers: Arc<dyn PeerList> = empty_peers();
    let _ = TreeSyncAdapter::new(td, req, req_again, tree, peers, "node-a".into());
}

// ----- d-2c: receiver side of the repair protocol -----

fn make_page(
    session_id: Uuid,
    model_id: &str,
    tree_kind: TreeKind,
    page_index: u32,
    entries: Vec<RepairEntry>,
    next_cursor: Option<u64>,
    is_last: bool,
) -> TreeRepairPage {
    TreeRepairPage {
        session_id,
        model_id: model_id.into(),
        tree_kind,
        page_index,
        entries,
        next_cursor: next_cursor.map(|n| bincode::serialize(&n).unwrap()),
        is_last,
    }
}

fn page_bytes(page: &TreeRepairPage) -> Bytes {
    Bytes::from(bincode::serialize(page).unwrap())
}

fn seed_outstanding(
    adapter: &TreeSyncAdapter,
    model_id: &str,
    tree_kind: TreeKind,
    session_id: Uuid,
    target: &str,
) {
    adapter.outstanding_repairs.insert(
        (model_id.to_string(), tree_kind),
        RepairProgress::new(session_id, target.into(), Instant::now()),
    );
}

fn applied_pages(tree: &MockTreeHandle) -> Vec<TreeRepairPage> {
    tree.applied_pages.lock().clone()
}

#[tokio::test]
async fn receiver_applies_page_and_records_session_progress() {
    let mesh = MeshKV::new("node-a".into());
    let tree = Arc::new(MockTreeHandle::default());
    let adapter = adapter_over(&mesh, tree.clone(), empty_peers());

    let session = Uuid::now_v7();
    seed_outstanding(&adapter, "model-1", TreeKind::String, session, "node-b");

    let page = make_page(
        session,
        "model-1",
        TreeKind::String,
        0,
        vec![string_entry("p", &[("w1", 7)])],
        Some(1),
        false,
    );
    adapter.handle_incoming_repair_page(&[page_bytes(&page)]);

    // Page was applied via TreeHandle.
    let calls = applied_pages(&tree);
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].session_id, session);
    assert_eq!(calls[0].page_index, 0);

    // Session progress recorded with cursor and no terminal
    // page observed yet.
    let entry = adapter
        .outstanding_repairs
        .get(&("model-1".to_string(), TreeKind::String))
        .expect("session present");
    assert!(entry.applied.contains_key(&0));
    assert_eq!(
        entry.contiguous_cursor(),
        Some(bincode::serialize(&1u64).unwrap())
    );
    assert_eq!(entry.terminal_page_index, None);
    assert!(!entry.is_contiguously_complete());
}

#[tokio::test]
async fn receiver_dedupes_same_page_index() {
    let mesh = MeshKV::new("node-a".into());
    let tree = Arc::new(MockTreeHandle::default());
    let adapter = adapter_over(&mesh, tree.clone(), empty_peers());

    let session = Uuid::now_v7();
    seed_outstanding(&adapter, "model-1", TreeKind::String, session, "node-b");
    let page = make_page(
        session,
        "model-1",
        TreeKind::String,
        0,
        vec![string_entry("p", &[("w1", 1)])],
        Some(1),
        false,
    );

    adapter.handle_incoming_repair_page(&[page_bytes(&page)]);
    adapter.handle_incoming_repair_page(&[page_bytes(&page)]);

    assert_eq!(
        applied_pages(&tree).len(),
        1,
        "duplicate page must not be applied twice",
    );
}

#[tokio::test]
async fn receiver_drops_page_for_unknown_session() {
    let mesh = MeshKV::new("node-a".into());
    let tree = Arc::new(MockTreeHandle::default());
    let adapter = adapter_over(&mesh, tree.clone(), empty_peers());

    // No outstanding session — page should be dropped.
    let page = make_page(
        Uuid::now_v7(),
        "model-1",
        TreeKind::String,
        0,
        vec![string_entry("p", &[("w1", 1)])],
        None,
        true,
    );
    adapter.handle_incoming_repair_page(&[page_bytes(&page)]);

    assert!(
        applied_pages(&tree).is_empty(),
        "page with no matching session must not be applied",
    );
}

#[tokio::test]
async fn receiver_drops_page_with_mismatched_session_id() {
    let mesh = MeshKV::new("node-a".into());
    let tree = Arc::new(MockTreeHandle::default());
    let adapter = adapter_over(&mesh, tree.clone(), empty_peers());

    // Live session is `live_session`; incoming page carries
    // a different session_id (e.g., a delayed retry response).
    let live_session = Uuid::now_v7();
    let stale_session = Uuid::now_v7();
    seed_outstanding(
        &adapter,
        "model-1",
        TreeKind::String,
        live_session,
        "node-b",
    );

    let page = make_page(
        stale_session,
        "model-1",
        TreeKind::String,
        0,
        vec![string_entry("p", &[("w1", 1)])],
        None,
        true,
    );
    adapter.handle_incoming_repair_page(&[page_bytes(&page)]);

    assert!(applied_pages(&tree).is_empty(), "stale session_id rejected");
    // Live session not affected.
    let entry = adapter
        .outstanding_repairs
        .get(&("model-1".to_string(), TreeKind::String))
        .expect("live session retained");
    assert_eq!(entry.session_id, live_session);
    assert!(entry.applied.is_empty());
}

#[tokio::test]
async fn terminal_page_clears_outstanding_session() {
    let mesh = MeshKV::new("node-a".into());
    let tree = Arc::new(MockTreeHandle::default());
    let adapter = adapter_over(&mesh, tree.clone(), empty_peers());

    let session = Uuid::now_v7();
    seed_outstanding(&adapter, "model-1", TreeKind::String, session, "node-b");
    let page = make_page(
        session,
        "model-1",
        TreeKind::String,
        0,
        vec![string_entry("p", &[("w1", 1)])],
        None,
        true,
    );
    adapter.handle_incoming_repair_page(&[page_bytes(&page)]);

    assert!(
        !adapter
            .outstanding_repairs
            .contains_key(&("model-1".to_string(), TreeKind::String)),
        "terminal page must clear the outstanding session",
    );
}

#[tokio::test]
async fn terminal_page_with_gap_keeps_session_open() {
    let mesh = MeshKV::new("node-a".into());
    let tree = Arc::new(MockTreeHandle::default());
    let adapter = adapter_over(&mesh, tree.clone(), empty_peers());

    let session = Uuid::now_v7();
    seed_outstanding(&adapter, "model-1", TreeKind::String, session, "node-b");
    let page0 = make_page(
        session,
        "model-1",
        TreeKind::String,
        0,
        vec![string_entry("a", &[("w1", 1)])],
        Some(1),
        false,
    );
    let terminal_page2 = make_page(
        session,
        "model-1",
        TreeKind::String,
        2,
        vec![string_entry("c", &[("w1", 1)])],
        None,
        true,
    );
    adapter.handle_incoming_repair_page(&[page_bytes(&page0)]);
    adapter.handle_incoming_repair_page(&[page_bytes(&terminal_page2)]);

    let entry = adapter
        .outstanding_repairs
        .get(&("model-1".to_string(), TreeKind::String))
        .expect("gapped terminal session stays open for retry");
    assert_eq!(entry.terminal_page_index, Some(2));
    assert!(!entry.is_contiguously_complete());
    assert_eq!(
        entry.contiguous_cursor(),
        Some(bincode::serialize(&1u64).unwrap()),
        "retry should resume after the contiguous prefix only",
    );
}

#[tokio::test]
async fn contiguous_cursor_handles_out_of_order_pages() {
    let mesh = MeshKV::new("node-a".into());
    let tree = Arc::new(MockTreeHandle::default());
    let adapter = adapter_over(&mesh, tree.clone(), empty_peers());

    let session = Uuid::now_v7();
    seed_outstanding(&adapter, "model-1", TreeKind::String, session, "node-b");

    // Apply page 0 (cursor=1), then page 2 (cursor=3),
    // skipping page 1. contiguous cursor must reflect
    // page 0 only — not page 2.
    let p0 = make_page(
        session,
        "model-1",
        TreeKind::String,
        0,
        vec![string_entry("a", &[("w1", 1)])],
        Some(1),
        false,
    );
    let p2 = make_page(
        session,
        "model-1",
        TreeKind::String,
        2,
        vec![string_entry("c", &[("w1", 1)])],
        Some(3),
        false,
    );
    adapter.handle_incoming_repair_page(&[page_bytes(&p0)]);
    adapter.handle_incoming_repair_page(&[page_bytes(&p2)]);

    let entry = adapter
        .outstanding_repairs
        .get(&("model-1".to_string(), TreeKind::String))
        .expect("session present");
    assert!(entry.applied.contains_key(&0));
    assert!(entry.applied.contains_key(&2));
    assert_eq!(
        entry.contiguous_cursor(),
        Some(bincode::serialize(&1u64).unwrap()),
        "contiguous cursor must reflect page 0, not page 2",
    );
}

#[tokio::test]
async fn retry_scan_reissues_stale_session_with_contiguous_cursor() {
    let mesh = MeshKV::new("node-a".into());
    let tree = Arc::new(MockTreeHandle::default());
    let adapter = adapter_over(
        &mesh,
        tree.clone(),
        MockPeerList::with(&["node-b", "node-c"]),
    );

    // Seed an old session that has applied page 0; pretend
    // it started 10s ago (> 5s timeout).
    let old_session = Uuid::now_v7();
    let mut progress = RepairProgress::new(
        old_session,
        "node-b".into(),
        Instant::now() - Duration::from_secs(10),
    );
    progress
        .applied
        .insert(0, Some(bincode::serialize(&5u64).unwrap()));
    adapter
        .outstanding_repairs
        .insert(("model-1".to_string(), TreeKind::String), progress);

    // Run scan with retry_timeout=5s, max_retries=3.
    adapter.scan_for_retries(Instant::now(), Duration::from_secs(5), 3);

    // A new request was published — same model+kind, fresh
    // session_id, cursor = bincode(5).
    let publishes = drain_repair_publishes(&mesh);
    assert_eq!(publishes.len(), 1, "exactly one retry request");
    let (_target, _key, payload) = &publishes[0];
    let request: TreeRepairRequest = bincode::deserialize(payload).unwrap();
    assert_eq!(request.model_id, "model-1");
    assert_eq!(request.tree_kind, TreeKind::String);
    assert_ne!(request.session_id, old_session, "fresh session_id on retry");
    assert_eq!(
        request.cursor.as_deref(),
        Some(bincode::serialize(&5u64).unwrap().as_slice()),
        "retry carries contiguous cursor",
    );

    // outstanding_repairs replaced with a fresh progress
    // entry under the new session_id, retry_count=1.
    let entry = adapter
        .outstanding_repairs
        .get(&("model-1".to_string(), TreeKind::String))
        .expect("session retained");
    assert_eq!(entry.session_id, request.session_id);
    assert_eq!(entry.retry_count, 1);
    assert!(entry.applied.is_empty(), "applied set reset on retry");
}

#[tokio::test]
async fn retry_scan_skips_session_with_recent_page_progress() {
    let mesh = MeshKV::new("node-a".into());
    let tree = Arc::new(MockTreeHandle::default());
    let adapter = adapter_over(&mesh, tree.clone(), MockPeerList::with(&["node-b"]));

    let session = Uuid::now_v7();
    adapter.outstanding_repairs.insert(
        ("model-1".to_string(), TreeKind::String),
        RepairProgress::new(
            session,
            "node-b".into(),
            Instant::now() - Duration::from_secs(10),
        ),
    );

    let page = make_page(
        session,
        "model-1",
        TreeKind::String,
        0,
        vec![string_entry("a", &[("w1", 1)])],
        Some(1),
        false,
    );
    adapter.handle_incoming_repair_page(&[page_bytes(&page)]);

    adapter.scan_for_retries(Instant::now(), Duration::from_secs(5), 3);

    assert!(
        drain_repair_publishes(&mesh).is_empty(),
        "recent page progress should suppress retry",
    );
    let entry = adapter
        .outstanding_repairs
        .get(&("model-1".to_string(), TreeKind::String))
        .expect("session retained");
    assert_eq!(entry.session_id, session);
    assert_eq!(entry.retry_count, 0);
}

#[tokio::test]
async fn retry_scan_gives_up_after_max_retries() {
    let mesh = MeshKV::new("node-a".into());
    let adapter = adapter_over(&mesh, empty_handle(), MockPeerList::with(&["node-b"]));

    let mut progress = RepairProgress::new(
        Uuid::now_v7(),
        "node-b".into(),
        Instant::now() - Duration::from_secs(60),
    );
    progress.retry_count = 3; // already at max
    adapter
        .outstanding_repairs
        .insert(("model-1".to_string(), TreeKind::String), progress);

    adapter.scan_for_retries(Instant::now(), Duration::from_secs(5), 3);

    assert!(
        adapter.outstanding_repairs.is_empty(),
        "session removed after exceeding max retries",
    );
    let publishes = drain_repair_publishes(&mesh);
    assert!(publishes.is_empty(), "no retry request emitted at limit");
}

#[tokio::test]
async fn retry_scan_prefers_different_peer() {
    let mesh = MeshKV::new("node-a".into());
    let adapter = adapter_over(
        &mesh,
        empty_handle(),
        MockPeerList::with(&["node-b", "node-c"]),
    );

    let progress = RepairProgress::new(
        Uuid::now_v7(),
        "node-b".into(),
        Instant::now() - Duration::from_secs(10),
    );
    adapter
        .outstanding_repairs
        .insert(("model-1".to_string(), TreeKind::String), progress);

    adapter.scan_for_retries(Instant::now(), Duration::from_secs(5), 3);

    let publishes = drain_repair_publishes(&mesh);
    assert_eq!(publishes.len(), 1);
    let (target, _, _) = &publishes[0];
    assert_eq!(target, "node-c", "retry must avoid the previous target");
}

#[tokio::test]
async fn variant_mismatch_is_skipped_not_panic() {
    // A page declared as String containing a Token entry
    // must drop the Token entry without panicking and not
    // count it toward the applied total.
    let mesh = MeshKV::new("node-a".into());
    let tree = Arc::new(MockTreeHandle::default());
    let adapter = adapter_over(&mesh, tree.clone(), empty_peers());

    let session = Uuid::now_v7();
    seed_outstanding(&adapter, "model-1", TreeKind::String, session, "node-b");
    let page = make_page(
        session,
        "model-1",
        TreeKind::String,
        0,
        vec![
            string_entry("ok", &[("w1", 1)]),
            token_entry(&[1, 2, 3], &[("w1", 2)]), // wrong variant
        ],
        None,
        true,
    );
    adapter.handle_incoming_repair_page(&[page_bytes(&page)]);

    // Mock counts only matching variants — string entry yes,
    // token entry no.
    let calls = applied_pages(&tree);
    assert_eq!(calls.len(), 1);
}

/// The walks a [`HeldWalkTree`] opened, the pulls that reached the gate and
/// the walks that ended, and the gate that holds each walk at its first
/// entry until the case lets it go, in the order the walks opened.
#[derive(Debug, Default)]
struct WalkGate {
    started: AtomicUsize,
    waiting: AtomicUsize,
    ended: AtomicUsize,
    let_go: Mutex<usize>,
    wake: parking_lot::Condvar,
}

impl WalkGate {
    fn started(&self) -> usize {
        self.started.load(Ordering::SeqCst)
    }

    fn waiting(&self) -> usize {
        self.waiting.load(Ordering::SeqCst)
    }

    fn ended(&self) -> usize {
        self.ended.load(Ordering::SeqCst)
    }

    /// Lets the next held walk go, in the order the walks opened.
    fn let_go_next(&self) {
        *self.let_go.lock() += 1;
        self.wake.notify_all();
    }

    fn let_go_all(&self) {
        *self.let_go.lock() = usize::MAX;
        self.wake.notify_all();
    }

    fn pause(&self) {
        let mut g = self.let_go.lock();
        self.waiting.fetch_add(1, Ordering::SeqCst);
        self.wake.notify_all();
        while *g == 0 {
            let r = self.wake.wait_for(&mut g, Duration::from_secs(5));
            assert!(!r.timed_out(), "gate release timeout");
        }
    }

    fn mark_ended(&self) {
        let _g = self.let_go.lock();
        self.ended.fetch_add(1, Ordering::SeqCst);
        self.wake.notify_all();
    }

    fn wait_entered(&self) {
        let mut g = self.let_go.lock();
        while self.waiting() == 0 && self.ended() == 0 {
            let r = self.wake.wait_for(&mut g, Duration::from_secs(5));
            assert!(!r.timed_out(), "gate enter timeout");
        }
        assert!(
            self.waiting() > 0,
            "spawned replay exited without hitting gate"
        );
    }
}

/// Opens its gate when dropped, so a case that fails still lets every held
/// walk end.
struct LetGoOnDrop(Arc<WalkGate>);

impl Drop for LetGoOnDrop {
    fn drop(&mut self) {
        self.0.let_go_all();
    }
}

/// One repair walk of a [`HeldWalkTree`]: two entries of more than half a
/// page each, so that each fills a page; the first waits for the gate.
struct HeldWalk {
    gate: Arc<WalkGate>,
    walk: usize,
    entries: std::vec::IntoIter<RepairEntry>,
}

impl Iterator for HeldWalk {
    type Item = RepairEntry;

    fn next(&mut self) -> Option<RepairEntry> {
        self.gate.waiting.fetch_add(1, Ordering::SeqCst);
        let mut let_go = self.gate.let_go.lock();
        while *let_go <= self.walk {
            self.gate.wake.wait(&mut let_go);
        }
        drop(let_go);
        self.entries.next()
    }
}

impl Drop for HeldWalk {
    fn drop(&mut self) {
        self.gate.ended.fetch_add(1, Ordering::SeqCst);
    }
}

/// Test-only [`TreeHandle`] whose every repair walk is a [`HeldWalk`].
#[derive(Debug, Default)]
struct HeldWalkTree(Arc<WalkGate>);

impl TreeHandle for HeldWalkTree {
    fn apply_known_remote_insert(&self, _: &str, _: TreeKind, _: u64, _: &str) -> bool {
        false
    }

    fn open_repair_stream(
        &self,
        _model_id: &str,
        _tree_kind: TreeKind,
    ) -> Option<Box<dyn Iterator<Item = RepairEntry> + Send>> {
        let half_page = TREE_REPAIR_PAGE_BYTE_CAP / 2 + 1;
        Some(Box::new(HeldWalk {
            gate: Arc::clone(&self.0),
            walk: self.0.started.fetch_add(1, Ordering::SeqCst),
            entries: vec![
                string_entry(&"a".repeat(half_page), &[("w1", 1)]),
                string_entry(&"b".repeat(half_page), &[("w1", 1)]),
            ]
            .into_iter(),
        }))
    }

    fn apply_repair_page(&self, _: &TreeRepairPage) -> usize {
        0
    }
}

/// Waits up to ten seconds for `count` to read at least `at_least` and
/// returns the count it read last.
async fn count_within(count: impl Fn() -> usize, at_least: usize) -> usize {
    let deadline = Instant::now() + Duration::from_secs(10);
    while count() < at_least && Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    count()
}

#[tokio::test]
async fn a_repair_retry_replaces_the_walk_in_flight() {
    let mesh = MeshKV::new("node-a".into());
    let tree = Arc::new(HeldWalkTree::default());
    let gate = Arc::clone(&tree.0);
    let _let_go = LetGoOnDrop(Arc::clone(&gate));
    let adapter = adapter_over(&mesh, tree, empty_peers());
    let ask = |session_id: Uuid| {
        let request = make_request(
            session_id,
            "node-a",
            "node-b",
            "model-1",
            TreeKind::String,
            None,
        );
        [Bytes::from(bincode::serialize(&request).unwrap())]
    };
    let page = |session_id: Uuid, page_index: u32| {
        format!("{REPAIR_PAGE_PREFIX}{session_id}:{page_index}")
    };

    // node-b asks and its walk waits at the gate; its retry, a new session
    // for the same tree, lands while that walk runs and is walked too.
    let first = Uuid::now_v7();
    adapter.handle_incoming_repair_request(&ask(first));
    assert_eq!(count_within(|| gate.waiting(), 1).await, 1);
    let retry = Uuid::now_v7();
    adapter.handle_incoming_repair_request(&ask(retry));
    assert_eq!(
        count_within(|| gate.started(), 2).await,
        2,
        "the retry is walked"
    );

    // The first walk ends after the page it was on; the retry is walked to
    // its last page.
    gate.let_go_next();
    assert_eq!(count_within(|| gate.ended(), 1).await, 1);
    gate.let_go_next();
    assert_eq!(count_within(|| gate.ended(), 2).await, 2);
    let sent: BTreeSet<String> = drain_page_publishes(&mesh)
        .into_iter()
        .map(|(_, key, _)| key)
        .collect();
    assert_eq!(
        sent,
        BTreeSet::from([page(first, 0), page(retry, 0), page(retry, 1)])
    );
}

/// Test-only [`TreeHandle`] whose repair walk yields `entries` entries of
/// more than half a page each, so that a page budget holds two of them,
/// and counts the entries its walks pulled.
#[derive(Debug, Default)]
struct CountingTree {
    entries: usize,
    pulled: Arc<AtomicUsize>,
}

impl TreeHandle for CountingTree {
    fn apply_known_remote_insert(&self, _: &str, _: TreeKind, _: u64, _: &str) -> bool {
        false
    }

    fn open_repair_stream(
        &self,
        _model_id: &str,
        _tree_kind: TreeKind,
    ) -> Option<Box<dyn Iterator<Item = RepairEntry> + Send>> {
        let pulled = Arc::clone(&self.pulled);
        let half_page = TREE_REPAIR_PAGE_BYTE_CAP / 2 + 1;
        Some(Box::new((0..self.entries).map(move |_| {
            pulled.fetch_add(1, Ordering::SeqCst);
            string_entry(&"a".repeat(half_page), &[("w1", 1)])
        })))
    }

    fn apply_repair_page(&self, _: &TreeRepairPage) -> usize {
        0
    }
}

#[tokio::test]
async fn a_replaced_repair_walk_stops_ahead_of_and_inside_its_skip() {
    let mesh = MeshKV::new("node-a".into());
    let tree = Arc::new(CountingTree {
        entries: 10,
        ..CountingTree::default()
    });
    let pulled = Arc::clone(&tree.pulled);
    let adapter = adapter_over(&mesh, tree, empty_peers());
    // The cursor skips four page budgets of entries.
    let resume = || {
        make_request(
            Uuid::now_v7(),
            "node-a",
            "node-b",
            "model-1",
            TreeKind::String,
            Some(bincode::serialize(&8u64).unwrap()),
        )
    };

    adapter.respond_to_repair_request(resume(), || false);
    assert_eq!(
        pulled.load(Ordering::SeqCst),
        0,
        "a walk replaced before it starts pulls no entry"
    );

    // The key holds at the first read and is gone at the next.
    let reads = AtomicUsize::new(0);
    let first_read_only = || reads.fetch_add(1, Ordering::SeqCst) == 0;
    adapter.respond_to_repair_request(resume(), first_read_only);
    assert!(
        pulled.load(Ordering::SeqCst) <= 2,
        "a walk replaced inside its skip pulls at most a page budget of entries"
    );
    assert!(drain_page_publishes(&mesh).is_empty());
}

fn collect_pages(a: &TreeSyncAdapter, m: &MeshKV, req: TreeRepairRequest) -> Vec<TreeRepairPage> {
    a.respond_to_repair_request(req, || true);
    let ps = drain_page_publishes(m);
    ps.into_iter()
        .map(|(_, _, p)| bincode::deserialize(&p).unwrap())
        .collect()
}
fn collect_entries(a: &TreeSyncAdapter, m: &MeshKV, req: TreeRepairRequest) -> Vec<RepairEntry> {
    collect_pages(a, m, req)
        .into_iter()
        .flat_map(|p| p.entries)
        .collect()
}
#[tokio::test]
async fn bound_repair_cursor_reopens_same_policy_and_resets_across_peers_or_replacement() {
    let big = "d".repeat(1500 * 1024);
    let decode_entries: Vec<RepairEntry> = (0..3)
        .map(|i| string_entry(&format!("{big}-{i}"), &[("http://d0:8000", i as u64 + 1)]))
        .collect();
    let tree = empty_handle();
    *tree.bound.lock() = vec![(11, Vec::new()), (22, decode_entries.clone())];
    let ks = TreeKind::String;
    let req = |t: &str, c| make_request(Uuid::now_v7(), t, "node-b", "model-1", ks, c);
    let mesh_a = MeshKV::new("node-a".into());
    let adapter_a = adapter_over(&mesh_a, tree.clone(), empty_peers());
    let initial = collect_pages(&adapter_a, &mesh_a, req("node-a", None));
    assert!(initial.len() >= 2);
    let cur = initial[0].next_cursor.clone().unwrap();
    assert_eq!(bincode::deserialize::<u64>(&cur).unwrap(), 0);
    let prefill_only = vec![string_entry("prefill-only", &[("http://p0:8000", 99)])];
    tree.bound.lock()[0].1 = prefill_only.clone();
    let got = collect_entries(&adapter_a, &mesh_a, req("node-a", Some(cur.clone())));
    assert_eq!(got, decode_entries[1..]);
    let legacy = bincode::serialize(&2u64).unwrap();
    let stale = encode_cursor(2, 999, adapter_a.responder_instance_id);
    for (node, c) in [("node-a", cur.clone()), ("node-c", cur)] {
        let m = MeshKV::new(node.into());
        let a = adapter_over(&m, tree.clone(), empty_peers());
        assert_eq!(collect_entries(&a, &m, req(node, Some(c))), prefill_only);
    }
    for c in [legacy, stale] {
        let got = collect_entries(&adapter_a, &mesh_a, req("node-a", Some(c)));
        assert_eq!(got, prefill_only);
    }
}
#[tokio::test]
async fn retry_scan_prefers_original_peer_with_cursor_and_clears_cursor_on_failover() {
    let cur = encode_cursor(4, 22, 12345);
    let past = Instant::now() - Duration::from_secs(10);
    let setup = |peers: &[&str], th: u64| {
        let m = MeshKV::new("node-a".into());
        let a = adapter_over(&m, empty_handle(), MockPeerList::with(peers));
        let mut p = RepairProgress::with_trigger_hash(Uuid::now_v7(), "node-b".into(), past, th);
        p.applied.insert(0, Some(cur.clone()));
        let k = ("model-1".into(), TreeKind::String);
        a.outstanding_repairs.insert(k, p);
        (m, a)
    };
    let (mesh, adapter) = setup(&["node-b", "node-c"], 0xfeed_face);
    adapter.scan_for_retries(Instant::now(), Duration::from_secs(5), 3);
    let r1 = next_repair_req(&mesh).unwrap();
    let h = RepairReason::UnknownHash(0xfeed_face);
    assert!(r1.target_peer_id == "node-b" && r1.cursor.as_deref() == Some(cur.as_slice()));
    assert_eq!(r1.reason, h);
    let now = Instant::now();
    adapter.scan_for_retries(now + Duration::from_secs(10), Duration::from_secs(5), 3);
    let r2 = next_repair_req(&mesh).unwrap();
    assert_eq!(
        (r2.target_peer_id.as_str(), r2.cursor, r2.reason),
        ("node-c", None, h)
    );
    let (mesh_fo, adapter_fo) = setup(&["node-c"], 0);
    let pre_wait = Instant::now();
    adapter_fo.scan_for_retries(pre_wait - Duration::from_secs(3), Duration::from_secs(5), 3);
    let rfo = next_repair_req(&mesh_fo).unwrap();
    let k = ("model-1".into(), TreeKind::String);
    let rp = adapter_fo.outstanding_repairs.get(&k).unwrap();
    assert!(rp.started_at >= pre_wait && rp.last_activity_at >= pre_wait);
    assert_eq!((rfo.target_peer_id.as_str(), rfo.cursor), ("node-c", None));
}
struct PdEnv {
    reg: Arc<PolicyRegistry>,
    pre: Arc<CacheAwarePolicy>,
    dec: Option<Arc<CacheAwarePolicy>>,
    h: Arc<PolicyRegistryTreeHandle>,
    m: MeshKV,
    a: Arc<TreeSyncAdapter>,
}
fn pd_ad(p_blk: usize, d_blk: Option<usize>) -> PdEnv {
    let reg = Arc::new(PolicyRegistry::new(PolicyConfig::Random));
    let mk = |bs| {
        let c = CacheAwareConfig {
            block_size: bs,
            ..Default::default()
        };
        Arc::new(CacheAwarePolicy::with_config(c))
    };
    let pre = mk(p_blk);
    reg.set_prefill_policy(pre.clone());
    let dec = d_blk.map(|bs| {
        let p = mk(bs);
        reg.set_decode_policy(p.clone());
        p
    });
    let h = Arc::new(PolicyRegistryTreeHandle::new(reg.clone()));
    let m = MeshKV::new("node-b".into());
    let a = adapter_over(&m, h.clone(), MockPeerList::with(&["node-a"]));
    reg.set_mesh_tree_sync(Some(a.clone()));
    PdEnv {
        reg,
        pre,
        dec,
        h,
        m,
        a,
    }
}
fn send_t(a: &TreeSyncAdapter, items: &[(u64, &str)]) {
    let mut batch = Vec::with_capacity(items.len());
    for &(h, w) in items {
        let mut d = delta(h, w);
        d.tree_kind = TreeKind::Token;
        batch.push(d);
    }
    a.handle_incoming_batch("glm-5", &[Bytes::from(bincode::serialize(&batch).unwrap())]);
}
fn deliv(a: &TreeSyncAdapter, sid: Uuid, idx: u32, entries: Vec<RepairEntry>, last: bool) {
    let page = make_page(sid, "glm-5", TreeKind::Token, idx, entries, None, last);
    a.handle_incoming_repair_page(&[page_bytes(&page)]);
}
fn deliv1(a: &TreeSyncAdapter, sid: Uuid, idx: u32, toks: &[u32], url: &str, last: bool) {
    deliv(a, sid, idx, vec![token_entry(toks, &[(url, 1)])], last);
}
fn seed_tok(p: &CacheAwarePolicy, toks: &[u32], url: &str) {
    let e = vec![token_entry(toks, &[(url, 1)])];
    let pg = make_page(Uuid::nil(), "glm-5", TreeKind::Token, 0, e, None, true);
    p.apply_repair_page(&pg);
}
fn next_repair_req(mesh: &MeshKV) -> Option<TreeRepairRequest> {
    let mut reqs = drain_repair_publishes(mesh);
    if reqs.is_empty() {
        return None;
    }
    assert_eq!(reqs.len(), 1);
    Some(bincode::deserialize(&reqs.remove(0).2).unwrap())
}
fn ins_tok(h: &dyn TreeHandle, hash: u64, url: &str) -> bool {
    h.apply_known_remote_insert("glm-5", TreeKind::Token, hash, url)
}
fn tok_entry(p: &CacheAwarePolicy, hash: u64) -> Option<Vec<String>> {
    match p.lookup_repair_entry("glm-5", TreeKind::Token, hash)? {
        RepairEntry::Token { tenants, .. } => {
            let mut urls: Vec<_> = tenants.into_iter().map(|(u, _)| u.to_string()).collect();
            urls.sort_unstable();
            Some(urls)
        }
        RepairEntry::String { .. } => None,
    }
}
#[tokio::test]
async fn unknown_hash_repair_routes_to_matching_policy_and_coalesces_siblings() {
    use kv_index::hash_token_path;

    let (p32_toks, d48_toks): (Vec<u32>, Vec<u32>) = ((500..532).collect(), (1..=48).collect());
    let (h32, h48) = (hash_token_path(&p32_toks), hash_token_path(&d48_toks));
    let (resp, tk) = (pd_ad(32, Some(16)), TreeKind::Token);
    seed_tok(&resp.pre, &p32_toks, "http://p0:8000");
    seed_tok(resp.dec.as_ref().unwrap(), &d48_toks, "http://d0:8000");
    let rm = MeshKV::new("node-a".into());
    let responder = adapter_over(&rm, resp.h, empty_peers());
    let mut req = make_request(Uuid::now_v7(), "node-a", "node-b", "glm-5", tk, None);
    req.reason = RepairReason::UnknownHash(h48);
    let pages = collect_pages(&responder, &rm, req);
    assert!(!pages.is_empty());
    let re = pd_ad(32, Some(16));
    for page in &pages {
        re.h.apply_repair_page(page);
    }
    let dec_r = re.dec.unwrap();
    assert!(
        dec_r.lookup_repair_entry("glm-5", tk, h48).is_some()
            && ins_tok(re.h.as_ref(), h48, "http://d1:8000")
    );
    let c = pd_ad(32, Some(16));
    send_t(&c.a, &[(h48, "http://d0:8000"), (h32, "http://p0:8000")]);
    let r_dec = next_repair_req(&c.m).unwrap();
    assert_eq!(r_dec.reason, RepairReason::UnknownHash(h48));
    deliv1(&c.a, r_dec.session_id, 0, &d48_toks, "http://d0:8000", true);
    assert_eq!(
        next_repair_req(&c.m).unwrap().reason,
        RepairReason::UnknownHash(h32)
    );
    let b = pd_ad(32, None);
    let burst: Vec<_> = (1..=10)
        .map(|i| (0xDEAD_0000 + i, "http://p0:8000"))
        .collect();
    send_t(&b.a, &burst);
    let mut repairs = 0usize;
    while let Some(req) = next_repair_req(&b.m) {
        repairs += 1;
        deliv(&b.a, req.session_id, 0, Vec::new(), true);
    }
    assert_eq!(repairs, usize::from(MAX_COALESCED_REPLAY_HOPS) + 1);
    let shared: Vec<u32> = (900..932).collect();
    let shared_h = hash_token_path(&shared);
    let im = pd_ad(16, Some(16));
    let (dt, po) = ("http://d-trigger:8000", "http://p-only:8000");
    send_t(&im.a, &[(shared_h, dt)]);
    let ireq = next_repair_req(&im.m).unwrap();
    deliv1(&im.a, ireq.session_id, 0, &shared, po, true);
    assert_eq!(
        tok_entry(im.dec.as_deref().unwrap(), shared_h).unwrap(),
        vec![dt, po]
    );
}
#[tokio::test]
async fn out_of_order_repair_promotes_trigger_and_coalesced_aliases_past_cap() {
    use kv_index::hash_token_path;

    let shared_32: Vec<u32> = (10..42).collect();
    let (mut entries, mut hashes) = (Vec::with_capacity(280), Vec::with_capacity(280));
    for idx in 0..280u32 {
        let mut p = shared_32.clone();
        p.extend(50_000 + idx * 16..50_016 + idx * 16);
        hashes.push(hash_token_path(&p));
        entries.push(token_entry(&p, &[("http://w0:8000", 1)]));
    }
    let (env, tk) = (pd_ad(32, None), TreeKind::Token);
    let e256 = entries[..256].to_vec();
    let init = make_page(Uuid::now_v7(), "glm-5", tk, 0, e256, None, true);
    assert_eq!(env.h.apply_repair_page(&init), 256);
    let (t0, t1, w0, h) = (hashes[260], hashes[261], "http://w0:8000", env.h.as_ref());
    assert!(!ins_tok(h, t0, w0) && !ins_tok(h, t1, w0));
    let ins_prog = |sid, th| {
        let p = RepairProgress::with_trigger_hash(sid, "node-a".into(), Instant::now(), th);
        env.a.outstanding_repairs.insert(("glm-5".into(), tk), p)
    };
    let (sid_a, sid_b) = (Uuid::now_v7(), Uuid::now_v7());
    ins_prog(sid_a, t0);
    deliv(&env.a, sid_a, 1, vec![entries[260].clone()], true);
    let mut p0 = entries[..260].to_vec();
    p0.extend_from_slice(&entries[261..]);
    deliv(&env.a, sid_a, 0, p0, false);
    assert!(ins_tok(h, t0, "http://w1:8000"));
    ins_prog(sid_b, t1);
    deliv(&env.a, sid_b, 0, entries.clone(), true);
    assert!(ins_tok(h, t1, "http://w2:8000") && ins_tok(h, t0, "http://w3:8000"));
    let c = pd_ad(32, None);
    let tail: Vec<_> = (256..261)
        .map(|i| (hashes[i], "http://w-tail:8000"))
        .collect();
    send_t(&c.a, &tail);
    let creq = next_repair_req(&c.m).unwrap();
    deliv(&c.a, creq.session_id, 0, entries[..261].to_vec(), true);
    assert!(next_repair_req(&c.m).is_none());
    for (i, &hash) in hashes[256..261].iter().enumerate() {
        let u = format!("http://w-after-{i}:8000");
        assert!(ins_tok(c.h.as_ref(), hash, &u));
    }
}

#[tokio::test]
async fn repair_purge_guard_serializes_completion_exhaustion_and_attaches_live_sibling() {
    use kv_index::hash_token_path;

    let (d1, tk) = (deliv1, TreeKind::Token);
    let rm = |r: &PolicyRegistry, w: &str| {
        r.remove_workers_from_cache_aware("glm-5", &HashSet::from([w.into()]));
    };
    let dec_tok = |p: &PdEnv, h| tok_entry(p.dec.as_deref().unwrap(), h).unwrap();
    let (purge_p, other_p): (Vec<u32>, Vec<u32>) = ((1200..1248).collect(), (1300..1332).collect());
    let (purge_h, purged_w) = (hash_token_path(&purge_p), "http://w-purged:8000");
    let e = pd_ad(32, None);
    send_t(&e.a, &[(purge_h, purged_w)]);
    let sid = next_repair_req(&e.m).unwrap().session_id;
    d1(&e.a, sid, 0, &purge_p, purged_w, false);
    rm(&e.reg, purged_w);
    d1(&e.a, sid, 1, &other_p, "http://w-live:8000", true);
    let root_h = hash_token_path(&purge_p[..32]);
    assert!(e.pre.lookup_repair_entry("glm-5", tk, root_h).is_none());
    let shared: Vec<u32> = (1400..1432).collect();
    let shared_h = hash_token_path(&shared);
    let pd = pd_ad(16, Some(16));
    let (pw, dw) = ("http://p-only:8000", "http://d-live:8000");
    send_t(&pd.a, &[(shared_h, pw), (shared_h, dw)]);
    let pd_sid = next_repair_req(&pd.m).unwrap().session_id;
    d1(&pd.a, pd_sid, 0, &shared, pw, false);
    rm(&pd.reg, pw);
    d1(&pd.a, pd_sid, 1, &other_p, "http://p-other:8000", true);
    assert!(next_repair_req(&pd.m).is_none() && dec_tok(&pd, shared_h) == vec![dw]);
    let full: Vec<u32> = (1500..1548).collect();
    let (h32, h48) = (hash_token_path(&full[..32]), hash_token_path(&full));
    let pd2 = pd_ad(16, Some(32));
    send_t(&pd2.a, &[(h48, pw), (h32, dw)]);
    let pd2_sid = next_repair_req(&pd2.m).unwrap().session_id;
    d1(&pd2.a, pd2_sid, 0, &full, pw, false);
    rm(&pd2.reg, pw);
    d1(&pd2.a, pd2_sid, 1, &other_p, "http://p-other:8000", true);
    assert!(next_repair_req(&pd2.m).is_none() && dec_tok(&pd2, h32) == vec![dw]);
    let mock = empty_handle();
    let (live_h, purged_h, other_h) = (0xA001, 0xA002, 0xB001);
    let known = [
        ("glm-5", live_h),
        ("glm-5", purged_h),
        ("other-model", other_h),
    ];
    for (m, h) in known {
        mock.mark_known(m, tk, h);
    }
    let ex_a = adapter_over(&MeshKV::new("node-b".into()), mock.clone(), empty_peers());
    let add = |sid, model: &str, th, age: Duration, items: &[(u64, &str)]| {
        let mut p = RepairProgress::with_trigger_hash(sid, "n".into(), Instant::now() - age, th);
        if !age.is_zero() {
            p.retry_count = TREE_REPAIR_MAX_RETRIES;
        }
        for &(h, w) in items {
            let mut td = delta(h, w);
            td.tree_kind = tk;
            p.push_coalesced_delta(&td);
        }
        ex_a.outstanding_repairs.insert((model.into(), tk), p);
    };
    let (live_w, ten_s) = ("http://w-live:8000", Duration::from_secs(10));
    let items = [(live_h, live_w), (purged_h, purged_w)];
    add(Uuid::now_v7(), "glm-5", live_h, ten_s, &items);
    let (other_sid, om, ow) = (Uuid::now_v7(), "other-model", "http://w-other:8000");
    add(other_sid, om, other_h, Duration::ZERO, &[(other_h, ow)]);
    ex_a.with_repair_purge_guard(Some("glm-5"), |w| w == purged_w, || {});
    for idx in 0..260u32 {
        let u = format!("http://c-{idx}:8000");
        ex_a.with_repair_purge_guard(Some("churn-model"), |w| w == u, || {});
    }
    let (rt, mr) = (TREE_REPAIR_RETRY_TIMEOUT, TREE_REPAIR_MAX_RETRIES);
    ex_a.scan_for_retries(Instant::now(), rt, mr);
    let end = make_page(other_sid, om, tk, 0, vec![], None, true);
    ex_a.handle_incoming_repair_page(&[page_bytes(&end)]);
    let applied = mock.applied_calls();
    assert!(applied.contains(&("glm-5".into(), tk, live_h, live_w.into())));
    assert!(applied.contains(&(om.into(), tk, other_h, ow.into())));
    assert!(!applied.iter().any(|(_, _, _, w)| w == purged_w));
    let (cap, tw) = (MAX_COALESCED_DELTAS_PER_REPAIR, "http://t:8000");
    let k = ("glm-5".to_string(), tk);
    let mk = || {
        let (m, g) = (MeshKV::new("b".into()), empty_handle());
        let a = adapter_over(&m, g.clone(), MockPeerList::with(&["node-a"]));
        (m, g, a)
    };
    struct MarkEnded(Arc<WalkGate>);
    impl Drop for MarkEnded {
        fn drop(&mut self) {
            self.0.mark_ended();
        }
    }
    let p0 = |a: &TreeSyncAdapter, sid, last| d1(a, sid, 0, &other_p, "http://p-other:8000", last);
    let run = |a: &TreeSyncAdapter, sid, last, g: &Arc<WalkGate>, mid: &dyn Fn()| {
        std::thread::scope(|s| {
            let bg = s.spawn(|| {
                let _ex = MarkEnded(g.clone());
                p0(a, sid, last);
            });
            let _rel = LetGoOnDrop(g.clone());
            g.wait_entered();
            mid();
            g.let_go_all();
            bg.join().unwrap();
        });
    };
    let (m2, g2, ca2) = mk();
    let init_255: Vec<_> = (0..cap - 1).map(|i| (0xC000 + i as u64, tw)).collect();
    send_t(&ca2, &init_255);
    let c_sid = next_repair_req(&m2).unwrap().session_id;
    let gt2 = Arc::new(WalkGate::default());
    *g2.apply_gate.lock() = Some(gt2.clone());
    let dup = [(0xC000, tw), (0xDEAD, tw), (0xBEEF, tw)];
    run(&ca2, c_sid, false, &gt2, &|| send_t(&ca2, &dup));
    let rp = ca2.outstanding_repairs.get(&k).unwrap();
    let cd = &rp.coalesced_deltas;
    let q2: HashSet<_> = cd.iter().map(|q| q.delta.node_hash).collect();
    assert!(
        cd.len() == cap
            && init_255.iter().all(|(h, _)| q2.contains(h))
            && q2.contains(&0xDEAD)
            && !q2.contains(&0xBEEF)
            && rp.coalesced_hashes == q2
    );
    drop(rp);
    let (m3, g3, ca3) = mk();
    send_t(&ca3, &[(0xE1, tw), (0xE3, tw), (0xE2, tw)]);
    let sid3 = next_repair_req(&m3).unwrap().session_id;
    for h in [0xE1, 0xE3] {
        g3.mark_known("glm-5", tk, h);
    }
    let gt3 = Arc::new(WalkGate::default());
    *g3.insert_gate.lock() = Some((0xE2, gt3.clone()));
    run(&ca3, sid3, false, &gt3, &|| {
        g3.known.remove(&("glm-5".into(), tk, 0xE1));
        send_t(&ca3, &[(0xE1, tw)]);
    });
    let rp3 = ca3.outstanding_repairs.get(&k).unwrap();
    let q3: Vec<_> = rp3
        .coalesced_deltas
        .iter()
        .map(|q| (q.delta.node_hash, q.revision))
        .collect();
    assert_eq!(q3, vec![(0xE1, 1), (0xE2, 0)]);
    let (m4, g4, ca4) = mk();
    send_t(&ca4, &[(0xF1, tw), (0xF2, tw)]);
    let sid4 = next_repair_req(&m4).unwrap().session_id;
    let mut e4 = ca4.outstanding_repairs.get_mut(&k).unwrap();
    e4.coalesced_deltas[1].replay_hops = MAX_COALESCED_REPLAY_HOPS - 1;
    drop(e4);
    g4.mark_known("glm-5", tk, 0xF1);
    let gt4 = Arc::new(WalkGate::default());
    *g4.insert_gate.lock() = Some((0xF2, gt4.clone()));
    run(&ca4, sid4, true, &gt4, &|| {
        g4.known.remove(&("glm-5".into(), tk, 0xF1));
        send_t(&ca4, &[(0xF1, tw), (0xF3, tw)]);
    });
    for h in [0xF2, 0xF3, 0xF1] {
        let req = next_repair_req(&m4).unwrap();
        assert_eq!(req.reason, RepairReason::UnknownHash(h));
        g4.mark_known("glm-5", tk, h);
        p0(&ca4, req.session_id, true);
    }
    assert!(ca4.outstanding_repairs.is_empty());
    let (m5, g5, ca5) = mk();
    let full_256: Vec<_> = (0..cap).map(|i| (0xD000 + i as u64, tw)).collect();
    send_t(&ca5, &full_256);
    let sid5 = next_repair_req(&m5).unwrap().session_id;
    for &(h, _) in &full_256 {
        g5.mark_known("glm-5", tk, h);
    }
    let gt5 = Arc::new(WalkGate::default());
    *g5.insert_gate.lock() = Some((0xD000 + (cap - 1) as u64, gt5.clone()));
    std::thread::scope(|s| {
        let bg = s.spawn(|| {
            let _ex = MarkEnded(gt5.clone());
            p0(&ca5, sid5, true);
        });
        let _rel = LetGoOnDrop(gt5.clone());
        gt5.wait_entered();
        let mut d257 = delta(0xBEEF_0257, tw);
        d257.tree_kind = tk;
        let mut e5 = ca5.outstanding_repairs.get_mut(&k).unwrap();
        let out = e5.push_coalesced_delta(&d257);
        drop(e5);
        assert_eq!(out, CoalesceOutcome::CompletingFull);
        let h2 = s.spawn(|| send_t(&ca5, &[(0xBEEF_0257, tw)]));
        let dl = Instant::now() + Duration::from_secs(5);
        while ca5.completing_full_waits.load(Ordering::Acquire) == 0 {
            assert!(Instant::now() < dl);
            std::thread::yield_now();
        }
        gt5.let_go_all();
        bg.join().unwrap();
        h2.join().unwrap();
    });
    let r5 = next_repair_req(&m5).unwrap();
    assert_eq!(r5.reason, RepairReason::UnknownHash(0xBEEF_0257));
    let (m6, g6, ca6) = mk();
    send_t(&ca6, &[(0xA0, tw), (0xA1, tw), (0xA2, tw), (0xA3, tw)]);
    let sid6 = next_repair_req(&m6).unwrap().session_id;
    deliv(&ca6, sid6, 0, Vec::new(), true);
    let req_a = next_repair_req(&m6).unwrap();
    assert_eq!(req_a.reason, RepairReason::UnknownHash(0xA1));
    send_t(&ca6, &[(0xA2, tw), (0xA4, tw)]);
    g6.mark_known("glm-5", tk, 0xA1);
    p0(&ca6, req_a.session_id, true);
    for h in [0xA2, 0xA3, 0xA4] {
        let req = next_repair_req(&m6).unwrap();
        assert_eq!(req.reason, RepairReason::UnknownHash(h));
        g6.mark_known("glm-5", tk, h);
        p0(&ca6, req.session_id, true);
    }
    assert!(ca6.outstanding_repairs.is_empty());
}
