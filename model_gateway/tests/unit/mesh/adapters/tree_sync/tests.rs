use std::{
    collections::BTreeSet,
    sync::atomic::{AtomicUsize, Ordering},
};

use smg_mesh::{MeshKV, StreamConfig, StreamRouting};

use super::*;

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
    /// Pages received via `apply_repair_page` (d-2c). Tests
    /// use this to assert what the receiver actually applied.
    applied_pages: Mutex<Vec<TreeRepairPage>>,
    seed_states: DashMap<(String, TreeKind), TreeSeedState>,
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
    let mesh = MeshKV::new("node-a".into());
    let tree = Arc::new(MockTreeHandle::default());
    tree.set_seed_state("model-1", TreeKind::String, TreeSeedState::NoPolicy);
    let adapter = adapter_over(&mesh, tree, MockPeerList::with(&["node-b"]));

    let batch = vec![delta(99, "http://w1")];
    let bytes = Bytes::from(bincode::serialize(&batch).unwrap());
    adapter.handle_incoming_batch("model-1", &[bytes]);

    assert!(
        drain_repair_publishes(&mesh).is_empty(),
        "NoPolicy gateway must not request repairs it cannot apply",
    );
    assert!(adapter.outstanding_repairs.is_empty());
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

#[tokio::test]
async fn bound_repair_cursor_reopens_same_policy_and_resets_across_peers_or_replacement() {
    #[derive(Debug)]
    struct PolicySwitchingTree {
        prefill_id: u64,
        decode_id: u64,
        prefill_entries: Mutex<Vec<RepairEntry>>,
        decode_entries: Vec<RepairEntry>,
    }

    impl TreeHandle for PolicySwitchingTree {
        fn apply_known_remote_insert(&self, _: &str, _: TreeKind, _: u64, _: &str) -> bool {
            false
        }
        fn open_repair_stream(
            &self,
            model_id: &str,
            tree_kind: TreeKind,
        ) -> Option<Box<dyn Iterator<Item = RepairEntry> + Send>> {
            self.open_repair_stream_bound(model_id, tree_kind, None, None)
                .map(|(_, s)| s)
        }
        fn open_repair_stream_bound(
            &self,
            _: &str,
            _: TreeKind,
            preferred_policy_id: Option<u64>,
            _preferred_hash: Option<u64>,
        ) -> Option<(u64, Box<dyn Iterator<Item = RepairEntry> + Send>)> {
            match preferred_policy_id {
                Some(id) if id == self.decode_id => Some((
                    self.decode_id,
                    Box::new(self.decode_entries.clone().into_iter()),
                )),
                Some(id) if id == self.prefill_id => Some((
                    self.prefill_id,
                    Box::new(self.prefill_entries.lock().clone().into_iter()),
                )),
                Some(_) => None,
                None => {
                    let prefill = self.prefill_entries.lock().clone();
                    if prefill.is_empty() {
                        Some((
                            self.decode_id,
                            Box::new(self.decode_entries.clone().into_iter()),
                        ))
                    } else {
                        Some((self.prefill_id, Box::new(prefill.into_iter())))
                    }
                }
            }
        }
        fn apply_repair_page(&self, _: &TreeRepairPage) -> usize {
            0
        }
    }

    // Build 3 large decode entries (~1.5 MiB each) so page 0 carries 1 entry
    // and emits a policy-bound `next_cursor` pointing to `decode_id`.
    let big = "d".repeat(1500 * 1024);
    let decode_entries: Vec<RepairEntry> = (0..3)
        .map(|i| RepairEntry::String {
            path: format!("{big}-{i}"),
            tenants: vec![(Arc::from("http://d0:8000"), i as u64 + 1)],
        })
        .collect();
    let tree = Arc::new(PolicySwitchingTree {
        prefill_id: 11,
        decode_id: 22,
        prefill_entries: Mutex::new(Vec::new()),
        decode_entries: decode_entries.clone(),
    });

    let mesh_a = MeshKV::new("node-a".into());
    let adapter_a = adapter_over(&mesh_a, tree.clone(), empty_peers());
    adapter_a.respond_to_repair_request(
        make_request(
            Uuid::now_v7(),
            "node-a",
            "node-b",
            "model-1",
            TreeKind::String,
            None,
        ),
        || true,
    );
    let initial_pages: Vec<TreeRepairPage> = drain_page_publishes(&mesh_a)
        .into_iter()
        .map(|(_, _, payload)| bincode::deserialize(&payload).unwrap())
        .collect();
    assert!(initial_pages.len() >= 2);
    let page0_cursor = initial_pages[0]
        .next_cursor
        .clone()
        .expect("page 0 emits policy-bound cursor");
    // Rolling-upgrade safety: an older responder reading the bound cursor as a
    // legacy `u64` skip count sees `0` and restarts cleanly from the start.
    assert_eq!(
        bincode::deserialize::<u64>(&page0_cursor).unwrap(),
        0,
        "bound cursor must decode as 0u64 on older responders"
    );

    // Prefill now receives its first prompt (1 short entry). A retry on the
    // SAME responder (`node-a`) with `page0_cursor` must reopen decode (id 22)
    // and deliver the remaining 2 decode entries, NOT skip past prefill.
    *tree.prefill_entries.lock() = vec![string_entry("prefill-only", &[("http://p0:8000", 99)])];
    adapter_a.respond_to_repair_request(
        make_request(
            Uuid::now_v7(),
            "node-a",
            "node-b",
            "model-1",
            TreeKind::String,
            Some(page0_cursor.clone()),
        ),
        || true,
    );
    let retry_entries: Vec<RepairEntry> = drain_page_publishes(&mesh_a)
        .into_iter()
        .flat_map(|(_, _, payload)| {
            let page: TreeRepairPage = bincode::deserialize(&payload).unwrap();
            page.entries
        })
        .collect();
    assert_eq!(
        retry_entries,
        decode_entries[1..],
        "same-responder retry must reopen decode policy and emit all remaining decode entries"
    );

    // A restarted responder with the SAME node_name (`node-a`) gets a fresh
    // `responder_instance_id` and must NOT apply the previous process's cursor.
    let mesh_restarted = MeshKV::new("node-a".into());
    let adapter_restarted = adapter_over(&mesh_restarted, tree.clone(), empty_peers());
    adapter_restarted.respond_to_repair_request(
        make_request(
            Uuid::now_v7(),
            "node-a",
            "node-b",
            "model-1",
            TreeKind::String,
            Some(page0_cursor.clone()),
        ),
        || true,
    );
    let restarted_entries: Vec<RepairEntry> = drain_page_publishes(&mesh_restarted)
        .into_iter()
        .flat_map(|(_, _, payload)| {
            let page: TreeRepairPage = bincode::deserialize(&payload).unwrap();
            page.entries
        })
        .collect();
    assert_eq!(
        restarted_entries,
        vec![string_entry("prefill-only", &[("http://p0:8000", 99)])],
        "restarted responder with same node_name must reset skip to 0"
    );

    // If the retry moves to a DIFFERENT responder (`node-c`), the bound cursor
    // resets to 0 and streams `node-c`'s populated policy from the beginning.
    let mesh_c = MeshKV::new("node-c".into());
    let adapter_c = TreeSyncAdapter::new(
        td_namespace(&mesh_c),
        req_namespace(&mesh_c),
        page_namespace(&mesh_c),
        tree.clone(),
        empty_peers(),
        "node-c".into(),
    );
    adapter_c.respond_to_repair_request(
        make_request(
            Uuid::now_v7(),
            "node-c",
            "node-b",
            "model-1",
            TreeKind::String,
            Some(page0_cursor),
        ),
        || true,
    );
    let peer_switch_entries: Vec<RepairEntry> = drain_page_publishes(&mesh_c)
        .into_iter()
        .flat_map(|(_, _, payload)| {
            let page: TreeRepairPage = bincode::deserialize(&payload).unwrap();
            page.entries
        })
        .collect();
    assert_eq!(
        peer_switch_entries,
        vec![string_entry("prefill-only", &[("http://p0:8000", 99)])],
        "cross-peer retry must reset skip to 0 instead of applying another peer's cursor"
    );

    // Rolling-upgrade safety (legacy requester -> new bound responder): a
    // legacy 8-byte skip cursor carries no policy/responder identity and must
    // restart a bound stream from 0 rather than skipping entries.
    let legacy_cursor = bincode::serialize(&2u64).unwrap();
    adapter_a.respond_to_repair_request(
        make_request(
            Uuid::now_v7(),
            "node-a",
            "node-b",
            "model-1",
            TreeKind::String,
            Some(legacy_cursor),
        ),
        || true,
    );
    let legacy_entries: Vec<RepairEntry> = drain_page_publishes(&mesh_a)
        .into_iter()
        .flat_map(|(_, _, payload)| {
            let page: TreeRepairPage = bincode::deserialize(&payload).unwrap();
            page.entries
        })
        .collect();
    assert_eq!(
        legacy_entries,
        vec![string_entry("prefill-only", &[("http://p0:8000", 99)])],
        "legacy 8-byte cursor must reset skip to 0 on a bound policy stream"
    );

    // If the pinned policy was replaced on the same responder, restart from 0.
    let stale_cursor = encode_cursor(2, 999, adapter_a.responder_instance_id);
    adapter_a.respond_to_repair_request(
        make_request(
            Uuid::now_v7(),
            "node-a",
            "node-b",
            "model-1",
            TreeKind::String,
            Some(stale_cursor),
        ),
        || true,
    );
    let replaced_entries: Vec<RepairEntry> = drain_page_publishes(&mesh_a)
        .into_iter()
        .flat_map(|(_, _, payload)| {
            let page: TreeRepairPage = bincode::deserialize(&payload).unwrap();
            page.entries
        })
        .collect();
    assert_eq!(
        replaced_entries,
        vec![string_entry("prefill-only", &[("http://p0:8000", 99)])],
        "replaced policy id must reset skip to 0 instead of skipping into another tree"
    );
}

#[tokio::test]
async fn retry_scan_prefers_original_peer_with_cursor_and_clears_cursor_on_failover() {
    let mesh = MeshKV::new("node-a".into());
    let adapter = adapter_over(
        &mesh,
        empty_handle(),
        MockPeerList::with(&["node-b", "node-c"]),
    );

    // Progress exists on live `node-b`: first retry keeps `node-b` + cursor so
    // bound progress is not discarded across two live responders.
    let bound_cursor = encode_cursor(4, 22, 12345);
    let mut progress = RepairProgress::with_trigger_hash(
        Uuid::now_v7(),
        "node-b".into(),
        Instant::now() - Duration::from_secs(10),
        0xfeed_face,
    );
    progress.applied.insert(0, Some(bound_cursor.clone()));
    adapter
        .outstanding_repairs
        .insert(("model-1".to_string(), TreeKind::String), progress);

    adapter.scan_for_retries(Instant::now(), Duration::from_secs(5), 3);
    let first_retry = drain_repair_publishes(&mesh);
    assert_eq!(first_retry.len(), 1);
    let (target1, _, payload1) = &first_retry[0];
    let req1: TreeRepairRequest = bincode::deserialize(payload1).unwrap();
    assert_eq!(
        target1, "node-b",
        "retry with contiguous cursor must prefer original live responder"
    );
    assert_eq!(req1.cursor.as_deref(), Some(bound_cursor.as_slice()));
    assert_eq!(
        req1.reason,
        RepairReason::UnknownHash(0xfeed_face),
        "retry must preserve the original triggering hash"
    );

    // If `node-b` still fails to deliver any page on that retry, the next
    // timeout has no new applied pages (`cursor == None`) and fails over to
    // `node-c` starting at 0 while still carrying `trigger_hash`.
    adapter.scan_for_retries(
        Instant::now() + Duration::from_secs(10),
        Duration::from_secs(5),
        3,
    );
    let second_retry = drain_repair_publishes(&mesh);
    assert_eq!(second_retry.len(), 1);
    let (target2, _, payload2) = &second_retry[0];
    let req2: TreeRepairRequest = bincode::deserialize(payload2).unwrap();
    assert_eq!(
        target2, "node-c",
        "subsequent timeout without progress must fail over to another peer"
    );
    assert_eq!(req2.cursor, None);
    assert_eq!(
        req2.reason,
        RepairReason::UnknownHash(0xfeed_face),
        "failover must preserve the original triggering hash for policy selection"
    );

    // If the original responder leaves `alive_peers` while a cursor exists,
    // failover to `node-c` explicitly clears the cursor to `None`.
    let mesh_failover = MeshKV::new("node-a".into());
    let adapter_failover = adapter_over(
        &mesh_failover,
        empty_handle(),
        MockPeerList::with(&["node-c"]),
    );
    let mut dead_peer_progress = RepairProgress::new(
        Uuid::now_v7(),
        "node-b".into(),
        Instant::now() - Duration::from_secs(10),
    );
    dead_peer_progress.applied.insert(0, Some(bound_cursor));
    adapter_failover.outstanding_repairs.insert(
        ("model-1".to_string(), TreeKind::String),
        dead_peer_progress,
    );

    adapter_failover.scan_for_retries(Instant::now(), Duration::from_secs(5), 3);
    let failover_publishes = drain_repair_publishes(&mesh_failover);
    assert_eq!(failover_publishes.len(), 1);
    let (target_fo, _, payload_fo) = &failover_publishes[0];
    let req_fo: TreeRepairRequest = bincode::deserialize(payload_fo).unwrap();
    assert_eq!(target_fo, "node-c");
    assert_eq!(
        req_fo.cursor, None,
        "failover to a different peer must clear the old responder's cursor"
    );
}

#[tokio::test]
async fn unknown_hash_repair_selects_matching_policy_and_preserves_triggering_alias() {
    use kv_index::hash_token_path;

    use crate::{
        config::types::PolicyConfig,
        mesh::wiring::PolicyRegistryTreeHandle,
        policies::{CacheAwareConfig, CacheAwarePolicy, PolicyRegistry},
    };

    // Part 1: Responder has BOTH a populated 32-token prefill policy (first in
    // chain) and a 16-token decode policy holding a 48-token prefix. When a
    // peer sends `RepairReason::UnknownHash(hash_48)`, the responder must serve
    // `decode_16`'s stream rather than repeatedly sending `prefill_32`.
    let responder_reg = Arc::new(PolicyRegistry::new(PolicyConfig::Random));
    let responder_prefill_32 = Arc::new(CacheAwarePolicy::with_config(CacheAwareConfig {
        block_size: 32,
        ..CacheAwareConfig::default()
    }));
    let responder_decode_16 = Arc::new(CacheAwarePolicy::with_config(CacheAwareConfig {
        block_size: 16,
        ..CacheAwareConfig::default()
    }));
    responder_reg.set_prefill_policy(responder_prefill_32.clone());
    responder_reg.set_decode_policy(responder_decode_16.clone());

    let prefill_only_32: Vec<u32> = (500..532).collect();
    let decode_48: Vec<u32> = (1..=48).collect();
    let hash_48 = hash_token_path(&decode_48);
    assert_eq!(
        responder_prefill_32.apply_repair_page(&TreeRepairPage {
            session_id: Uuid::nil(),
            model_id: "glm-5".into(),
            tree_kind: TreeKind::Token,
            page_index: 0,
            entries: vec![RepairEntry::Token {
                tokens: prefill_only_32,
                tenants: vec![(Arc::from("http://p0:8000"), 1)],
            }],
            next_cursor: None,
            is_last: true,
        }),
        1
    );
    assert_eq!(
        responder_decode_16.apply_repair_page(&TreeRepairPage {
            session_id: Uuid::nil(),
            model_id: "glm-5".into(),
            tree_kind: TreeKind::Token,
            page_index: 0,
            entries: vec![RepairEntry::Token {
                tokens: decode_48.clone(),
                tenants: vec![(Arc::from("http://d0:8000"), 1)],
            }],
            next_cursor: None,
            is_last: true,
        }),
        1
    );

    let responder_handle: Arc<dyn TreeHandle> =
        Arc::new(PolicyRegistryTreeHandle::new(responder_reg));
    let responder_mesh = MeshKV::new("node-a".into());
    let responder = adapter_over(&responder_mesh, responder_handle, empty_peers());
    responder.respond_to_repair_request(
        TreeRepairRequest {
            session_id: Uuid::now_v7(),
            target_peer_id: "node-a".into(),
            requester_peer_id: "node-b".into(),
            model_id: "glm-5".into(),
            tree_kind: TreeKind::Token,
            cursor: None,
            reason: RepairReason::UnknownHash(hash_48),
        },
        || true,
    );
    let pages: Vec<TreeRepairPage> = drain_page_publishes(&responder_mesh)
        .into_iter()
        .map(|(_, _, payload)| bincode::deserialize(&payload).unwrap())
        .collect();
    assert!(!pages.is_empty());

    let requester_reg = Arc::new(PolicyRegistry::new(PolicyConfig::Random));
    let requester_prefill_32 = Arc::new(CacheAwarePolicy::with_config(CacheAwareConfig {
        block_size: 32,
        ..CacheAwareConfig::default()
    }));
    let requester_decode_16 = Arc::new(CacheAwarePolicy::with_config(CacheAwareConfig {
        block_size: 16,
        ..CacheAwareConfig::default()
    }));
    requester_reg.set_prefill_policy(requester_prefill_32);
    requester_reg.set_decode_policy(requester_decode_16.clone());
    let requester_handle = PolicyRegistryTreeHandle::new(requester_reg);
    for page in &pages {
        requester_handle.apply_repair_page(page);
    }
    assert!(
        requester_decode_16
            .lookup_repair_entry("glm-5", TreeKind::Token, hash_48)
            .is_some(),
        "responder must serve decode_16 stream so requester restores the 48-token path"
    );
    assert!(
        requester_handle.apply_known_remote_insert(
            "glm-5",
            TreeKind::Token,
            hash_48,
            "http://d1:8000",
        ),
        "subsequent 48-token delta must succeed after responder-driven repair"
    );

    // Part 2: When >256 distinct 48-token suffixes share one 32-token prefix
    // and pages arrive OUT OF ORDER, the requester captures the triggering
    // entry on whichever page delivers it and refreshes it at completion;
    // subsequent alternating repairs of a second hot suffix do not evict the
    // first because bulk replay protects hot aliases.
    let shared_32: Vec<u32> = (10..42).collect();
    let mut suffix_entries = Vec::with_capacity(280);
    let mut suffix_hashes = Vec::with_capacity(280);
    for idx in 0..280u32 {
        let mut path_48 = shared_32.clone();
        let base = 50_000 + idx * 16;
        path_48.extend(base..base + 16);
        suffix_hashes.push(hash_token_path(&path_48));
        suffix_entries.push(RepairEntry::Token {
            tokens: path_48,
            tenants: vec![(Arc::from("http://w0:8000"), 1)],
        });
    }

    let coarse_reg = Arc::new(PolicyRegistry::new(PolicyConfig::Random));
    let coarse_32 = Arc::new(CacheAwarePolicy::with_config(CacheAwareConfig {
        block_size: 32,
        ..CacheAwareConfig::default()
    }));
    coarse_reg.set_prefill_policy(coarse_32);
    let coarse_handle: Arc<dyn TreeHandle> = Arc::new(PolicyRegistryTreeHandle::new(coarse_reg));
    let coarse_mesh = MeshKV::new("node-b".into());
    let coarse_adapter = TreeSyncAdapter::new(
        td_namespace(&coarse_mesh),
        req_namespace(&coarse_mesh),
        page_namespace(&coarse_mesh),
        coarse_handle.clone(),
        MockPeerList::with(&["node-a"]),
        "node-b".into(),
    );

    // Prepopulate all 256 alias slots on the 32-token node with entries 0..256,
    // then choose two absent trigger hashes (`trigger_0 = [260]`, `trigger_1 = [261]`)
    // and assert they initially miss before verifying out-of-order promotion
    // and retention across bulk replay.
    assert_eq!(
        coarse_handle.apply_repair_page(&TreeRepairPage {
            session_id: Uuid::now_v7(),
            model_id: "glm-5".into(),
            tree_kind: TreeKind::Token,
            page_index: 0,
            entries: suffix_entries[..256].to_vec(),
            next_cursor: None,
            is_last: true,
        }),
        256
    );
    let trigger_0 = suffix_hashes[260];
    let trigger_1 = suffix_hashes[261];
    assert!(
        !coarse_handle.apply_known_remote_insert(
            "glm-5",
            TreeKind::Token,
            trigger_0,
            "http://w0:8000",
        ),
        "trigger_0 must initially miss when all 256 alias slots are occupied"
    );
    assert!(
        !coarse_handle.apply_known_remote_insert(
            "glm-5",
            TreeKind::Token,
            trigger_1,
            "http://w0:8000",
        ),
        "trigger_1 must initially miss when all 256 alias slots are occupied"
    );

    // Deliver page 1 (terminal, carrying trigger_0) BEFORE delayed page 0
    // (carrying 279 other suffixes).
    let sid_a = Uuid::now_v7();
    coarse_adapter.outstanding_repairs.insert(
        ("glm-5".into(), TreeKind::Token),
        RepairProgress::with_trigger_hash(sid_a, "node-a".into(), Instant::now(), trigger_0),
    );
    let page_1_bytes = Bytes::from(
        bincode::serialize(&TreeRepairPage {
            session_id: sid_a,
            model_id: "glm-5".into(),
            tree_kind: TreeKind::Token,
            page_index: 1,
            entries: vec![suffix_entries[260].clone()],
            next_cursor: None,
            is_last: true,
        })
        .unwrap(),
    );
    let mut page_0_entries = suffix_entries[..260].to_vec();
    page_0_entries.extend_from_slice(&suffix_entries[261..]);
    let page_0_bytes = Bytes::from(
        bincode::serialize(&TreeRepairPage {
            session_id: sid_a,
            model_id: "glm-5".into(),
            tree_kind: TreeKind::Token,
            page_index: 0,
            entries: page_0_entries,
            next_cursor: None,
            is_last: false,
        })
        .unwrap(),
    );
    coarse_adapter.handle_incoming_repair_page(&[page_1_bytes]);
    coarse_adapter.handle_incoming_repair_page(&[page_0_bytes]);
    assert!(
        coarse_handle.apply_known_remote_insert(
            "glm-5",
            TreeKind::Token,
            trigger_0,
            "http://w1:8000"
        ),
        "trigger_0 must be promoted and survive out-of-order delivery of >256 competing suffixes"
    );

    // Now repair a second hot suffix (`trigger_1`) via another full replay:
    // bulk replay must NOT evict `trigger_0`, so both stay hot without thrashing.
    let sid_b = Uuid::now_v7();
    coarse_adapter.outstanding_repairs.insert(
        ("glm-5".into(), TreeKind::Token),
        RepairProgress::with_trigger_hash(sid_b, "node-a".into(), Instant::now(), trigger_1),
    );
    let full_page = Bytes::from(
        bincode::serialize(&TreeRepairPage {
            session_id: sid_b,
            model_id: "glm-5".into(),
            tree_kind: TreeKind::Token,
            page_index: 0,
            entries: suffix_entries.clone(),
            next_cursor: None,
            is_last: true,
        })
        .unwrap(),
    );
    coarse_adapter.handle_incoming_repair_page(&[full_page]);
    assert!(
        coarse_handle.apply_known_remote_insert(
            "glm-5",
            TreeKind::Token,
            trigger_1,
            "http://w2:8000"
        ),
        "trigger_1 must hit immediately after completion"
    );
    assert!(
        coarse_handle.apply_known_remote_insert(
            "glm-5",
            TreeKind::Token,
            trigger_0,
            "http://w3:8000"
        ),
        "trigger_0 must remain resident across bulk replay for trigger_1"
    );

    // Part 2b: Batching 5 tail hashes (`256..261`) on a cold 32-token requester
    // must promote all 5 as their entries arrive in a single walk, resolving
    // every buffered delta with zero follow-up repair requests.
    let cold_reg = Arc::new(PolicyRegistry::new(PolicyConfig::Random));
    cold_reg.set_prefill_policy(Arc::new(CacheAwarePolicy::with_config(CacheAwareConfig {
        block_size: 32,
        ..CacheAwareConfig::default()
    })));
    let cold_handle: Arc<dyn TreeHandle> = Arc::new(PolicyRegistryTreeHandle::new(cold_reg));
    let cold_mesh = MeshKV::new("node-b".into());
    let cold_adapter = TreeSyncAdapter::new(
        td_namespace(&cold_mesh),
        req_namespace(&cold_mesh),
        page_namespace(&cold_mesh),
        cold_handle.clone(),
        MockPeerList::with(&["node-a"]),
        "node-b".into(),
    );
    let tail_five_deltas: Vec<TreeDelta> = (256..261)
        .map(|i| TreeDelta {
            tree_kind: TreeKind::Token,
            node_hash: suffix_hashes[i],
            worker_url: format!("http://w-tail-{i}:8000"),
            epoch: 1,
        })
        .collect();
    cold_adapter.handle_incoming_batch(
        "glm-5",
        &[Bytes::from(bincode::serialize(&tail_five_deltas).unwrap())],
    );
    let cold_reqs = drain_repair_publishes(&cold_mesh);
    assert_eq!(cold_reqs.len(), 1);
    let cold_req: TreeRepairRequest = bincode::deserialize(&cold_reqs[0].2).unwrap();
    let cold_page = Bytes::from(
        bincode::serialize(&TreeRepairPage {
            session_id: cold_req.session_id,
            model_id: "glm-5".into(),
            tree_kind: TreeKind::Token,
            page_index: 0,
            entries: suffix_entries[..261].to_vec(),
            next_cursor: None,
            is_last: true,
        })
        .unwrap(),
    );
    cold_adapter.handle_incoming_repair_page(&[cold_page]);
    assert!(
        drain_repair_publishes(&cold_mesh).is_empty(),
        "all 5 tail coalesced hashes must promote on arrival with zero follow-up repairs"
    );
    for (i, &hash) in suffix_hashes[256..261].iter().enumerate() {
        assert!(
            cold_handle.apply_known_remote_insert(
                "glm-5",
                TreeKind::Token,
                hash,
                &format!("http://w-after-{i}:8000"),
            ),
            "tail hash #{i} must resolve immediately after single repair walk"
        );
    }

    // Part 3: Coalesced prefill-only miss arriving during an in-flight decode
    // repair must be replayed on completion and trigger a follow-up repair for
    // the prefill hash instead of being silently dropped.
    let prefill_only_32_again: Vec<u32> = (500..532).collect();
    let prefill_hash = hash_token_path(&prefill_only_32_again);
    let coal_reg = Arc::new(PolicyRegistry::new(PolicyConfig::Random));
    let coal_prefill = Arc::new(CacheAwarePolicy::with_config(CacheAwareConfig {
        block_size: 32,
        ..CacheAwareConfig::default()
    }));
    let coal_decode = Arc::new(CacheAwarePolicy::with_config(CacheAwareConfig {
        block_size: 16,
        ..CacheAwareConfig::default()
    }));
    coal_reg.set_prefill_policy(coal_prefill);
    coal_reg.set_decode_policy(coal_decode);
    let coal_mesh = MeshKV::new("node-b".into());
    let coal_adapter = TreeSyncAdapter::new(
        td_namespace(&coal_mesh),
        req_namespace(&coal_mesh),
        page_namespace(&coal_mesh),
        Arc::new(PolicyRegistryTreeHandle::new(coal_reg)),
        MockPeerList::with(&["node-a"]),
        "node-b".into(),
    );
    let batch = Bytes::from(
        bincode::serialize(&vec![
            TreeDelta {
                tree_kind: TreeKind::Token,
                node_hash: hash_48,
                worker_url: "http://d0:8000".into(),
                epoch: 1,
            },
            TreeDelta {
                tree_kind: TreeKind::Token,
                node_hash: prefill_hash,
                worker_url: "http://p0:8000".into(),
                epoch: 1,
            },
        ])
        .unwrap(),
    );
    coal_adapter.handle_incoming_batch("glm-5", &[batch]);
    let reqs_1 = drain_repair_publishes(&coal_mesh);
    assert_eq!(reqs_1.len(), 1);
    let req_decode: TreeRepairRequest = bincode::deserialize(&reqs_1[0].2).unwrap();
    assert_eq!(req_decode.reason, RepairReason::UnknownHash(hash_48));

    // Complete decode-only repair (responder returned `decode_16`, without `prefill_hash`).
    let decode_page = Bytes::from(
        bincode::serialize(&TreeRepairPage {
            session_id: req_decode.session_id,
            model_id: "glm-5".into(),
            tree_kind: TreeKind::Token,
            page_index: 0,
            entries: vec![RepairEntry::Token {
                tokens: decode_48,
                tenants: vec![(Arc::from("http://d0:8000"), 1)],
            }],
            next_cursor: None,
            is_last: true,
        })
        .unwrap(),
    );
    coal_adapter.handle_incoming_repair_page(&[decode_page]);
    let reqs_2 = drain_repair_publishes(&coal_mesh);
    assert_eq!(
        reqs_2.len(),
        1,
        "coalesced prefill-only miss must trigger follow-up repair after decode repair completes"
    );
    let req_prefill: TreeRepairRequest = bincode::deserialize(&reqs_2[0].2).unwrap();
    assert_eq!(req_prefill.reason, RepairReason::UnknownHash(prefill_hash));

    // Part 4: A burst of unresolvable unknown-hash deltas must stop cascading
    // once `MAX_COALESCED_REPLAY_HOPS` follow-up repairs have run instead of
    // triggering one full-tree repair per delta.
    let burst_reg = Arc::new(PolicyRegistry::new(PolicyConfig::Random));
    burst_reg.set_prefill_policy(Arc::new(CacheAwarePolicy::with_config(CacheAwareConfig {
        block_size: 32,
        ..CacheAwareConfig::default()
    })));
    let burst_mesh = MeshKV::new("node-b".into());
    let burst_adapter = TreeSyncAdapter::new(
        td_namespace(&burst_mesh),
        req_namespace(&burst_mesh),
        page_namespace(&burst_mesh),
        Arc::new(PolicyRegistryTreeHandle::new(burst_reg)),
        MockPeerList::with(&["node-a"]),
        "node-b".into(),
    );
    let burst_deltas: Vec<TreeDelta> = (1u64..=10)
        .map(|i| TreeDelta {
            tree_kind: TreeKind::Token,
            node_hash: 0xDEAD_0000 + i,
            worker_url: "http://p0:8000".into(),
            epoch: 1,
        })
        .collect();
    burst_adapter.handle_incoming_batch(
        "glm-5",
        &[Bytes::from(bincode::serialize(&burst_deltas).unwrap())],
    );
    let mut repairs_triggered = 0usize;
    loop {
        let reqs = drain_repair_publishes(&burst_mesh);
        if reqs.is_empty() {
            break;
        }
        assert_eq!(reqs.len(), 1);
        repairs_triggered += 1;
        let req: TreeRepairRequest = bincode::deserialize(&reqs[0].2).unwrap();
        let empty_page = Bytes::from(
            bincode::serialize(&TreeRepairPage {
                session_id: req.session_id,
                model_id: "glm-5".into(),
                tree_kind: TreeKind::Token,
                page_index: 0,
                entries: Vec::new(),
                next_cursor: None,
                is_last: true,
            })
            .unwrap(),
        );
        burst_adapter.handle_incoming_repair_page(&[empty_page]);
        assert!(
            repairs_triggered <= usize::from(MAX_COALESCED_REPLAY_HOPS) + 2,
            "unresolvable burst must stop cascading at MAX_COALESCED_REPLAY_HOPS"
        );
    }
    assert_eq!(
        repairs_triggered,
        usize::from(MAX_COALESCED_REPLAY_HOPS) + 1,
        "burst of 10 unresolvable deltas must cap at 1 initial + MAX_COALESCED_REPLAY_HOPS follow-up repairs"
    );

    // Part 5: Initiating worker is preserved even when the responder serves a
    // sibling policy's stream that only contains another worker on the same
    // hash (e.g. prefill has P, decode delta arrives for D).
    let init_reg = Arc::new(PolicyRegistry::new(PolicyConfig::Random));
    let init_prefill = Arc::new(CacheAwarePolicy::with_config(CacheAwareConfig {
        block_size: 16,
        ..CacheAwareConfig::default()
    }));
    let init_decode = Arc::new(CacheAwarePolicy::with_config(CacheAwareConfig {
        block_size: 16,
        ..CacheAwareConfig::default()
    }));
    init_reg.set_prefill_policy(init_prefill.clone());
    init_reg.set_decode_policy(init_decode.clone());
    let init_handle = Arc::new(PolicyRegistryTreeHandle::new(init_reg.clone()));
    let init_mesh = MeshKV::new("node-b".into());
    let init_adapter = TreeSyncAdapter::new(
        td_namespace(&init_mesh),
        req_namespace(&init_mesh),
        page_namespace(&init_mesh),
        init_handle.clone(),
        MockPeerList::with(&["node-a"]),
        "node-b".into(),
    );
    init_reg.set_mesh_tree_sync(Some(init_adapter.clone()));

    let shared_path: Vec<u32> = (900..932).collect();
    let shared_hash = hash_token_path(&shared_path);
    init_adapter.handle_incoming_batch(
        "glm-5",
        &[Bytes::from(
            bincode::serialize(&vec![TreeDelta {
                tree_kind: TreeKind::Token,
                node_hash: shared_hash,
                worker_url: "http://d-trigger:8000".into(),
                epoch: 1,
            }])
            .unwrap(),
        )],
    );
    let init_reqs = drain_repair_publishes(&init_mesh);
    assert_eq!(init_reqs.len(), 1);
    let init_req: TreeRepairRequest = bincode::deserialize(&init_reqs[0].2).unwrap();
    // Responder serves only prefill's stream (`http://p-only:8000`), omitting `d-trigger`.
    init_adapter.handle_incoming_repair_page(&[Bytes::from(
        bincode::serialize(&TreeRepairPage {
            session_id: init_req.session_id,
            model_id: "glm-5".into(),
            tree_kind: TreeKind::Token,
            page_index: 0,
            entries: vec![RepairEntry::Token {
                tokens: shared_path.clone(),
                tenants: vec![(Arc::from("http://p-only:8000"), 1)],
            }],
            next_cursor: None,
            is_last: true,
        })
        .unwrap(),
    )]);
    let repaired_entry = init_decode
        .lookup_repair_entry("glm-5", TreeKind::Token, shared_hash)
        .expect("repaired shared path");
    let RepairEntry::Token { tenants, .. } = repaired_entry else {
        panic!("expected token entry");
    };
    let mut urls: Vec<&str> = tenants.iter().map(|(u, _)| u.as_ref()).collect();
    urls.sort_unstable();
    assert_eq!(
        urls,
        vec!["http://d-trigger:8000", "http://p-only:8000"],
        "initiating worker D must be replayed onto the resolved path when responder stream only held P"
    );

    // Part 6: Removing a worker mid-repair must not be undone when the repair
    // completes (neither by alias promotion nor by buffered delta replay).
    let purge_path: Vec<u32> = (1200..1248).collect();
    let purge_hash = hash_token_path(&purge_path);
    let other_path: Vec<u32> = (1300..1332).collect();
    let purged_worker = "http://w-purged:8000";
    let purge_reg = Arc::new(PolicyRegistry::new(PolicyConfig::Random));
    let purge_policy = Arc::new(CacheAwarePolicy::with_config(CacheAwareConfig {
        block_size: 32,
        ..CacheAwareConfig::default()
    }));
    purge_reg.set_prefill_policy(purge_policy.clone());
    let purge_handle = Arc::new(PolicyRegistryTreeHandle::new(purge_reg.clone()));
    let purge_mesh = MeshKV::new("node-b".into());
    let purge_adapter = TreeSyncAdapter::new(
        td_namespace(&purge_mesh),
        req_namespace(&purge_mesh),
        page_namespace(&purge_mesh),
        purge_handle,
        MockPeerList::with(&["node-a"]),
        "node-b".into(),
    );
    purge_reg.set_mesh_tree_sync(Some(purge_adapter.clone()));

    purge_adapter.handle_incoming_batch(
        "glm-5",
        &[Bytes::from(
            bincode::serialize(&vec![TreeDelta {
                tree_kind: TreeKind::Token,
                node_hash: purge_hash,
                worker_url: purged_worker.into(),
                epoch: 1,
            }])
            .unwrap(),
        )],
    );
    let purge_reqs = drain_repair_publishes(&purge_mesh);
    assert_eq!(purge_reqs.len(), 1);
    let purge_req: TreeRepairRequest = bincode::deserialize(&purge_reqs[0].2).unwrap();

    // Page 0 delivers `purge_path` with `purged_worker`.
    purge_adapter.handle_incoming_repair_page(&[Bytes::from(
        bincode::serialize(&TreeRepairPage {
            session_id: purge_req.session_id,
            model_id: "glm-5".into(),
            tree_kind: TreeKind::Token,
            page_index: 0,
            entries: vec![RepairEntry::Token {
                tokens: purge_path.clone(),
                tenants: vec![(Arc::from(purged_worker), 1)],
            }],
            next_cursor: None,
            is_last: false,
        })
        .unwrap(),
    )]);

    // Worker is purged mid-repair before page 1 completes the session.
    let removed = HashSet::from([purged_worker.to_string()]);
    purge_reg.remove_workers_from_cache_aware("glm-5", &removed);

    // Page 1 (unrelated entry) completes the repair session.
    purge_adapter.handle_incoming_repair_page(&[Bytes::from(
        bincode::serialize(&TreeRepairPage {
            session_id: purge_req.session_id,
            model_id: "glm-5".into(),
            tree_kind: TreeKind::Token,
            page_index: 1,
            entries: vec![RepairEntry::Token {
                tokens: other_path,
                tenants: vec![(Arc::from("http://w-live:8000"), 1)],
            }],
            next_cursor: None,
            is_last: true,
        })
        .unwrap(),
    )]);

    let aligned_purge_hash = hash_token_path(&purge_path[..32]);
    assert!(
        purge_policy
            .lookup_repair_entry("glm-5", TreeKind::Token, aligned_purge_hash)
            .is_none(),
        "completing a repair session after worker removal must not resurrect the purged worker"
    );
}
