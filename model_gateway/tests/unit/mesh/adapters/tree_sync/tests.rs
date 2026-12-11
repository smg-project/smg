use std::{
    collections::BTreeSet,
    slice,
    sync::atomic::{AtomicBool, AtomicUsize, Ordering},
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
#[derive(Debug)]
struct MockTreeHandle {
    known: DashMap<(String, TreeKind, u64), ()>,
    applied: Mutex<Vec<(String, TreeKind, u64, String)>>,
    streams: DashMap<(String, TreeKind), Vec<RepairEntry>>,
    /// Pages received via `apply_repair_page` (d-2c). Tests
    /// use this to assert what the receiver actually applied.
    applied_pages: Mutex<Vec<TreeRepairPage>>,
    seeded: Mutex<HashSet<(String, TreeKind)>>,
    no_policy: AtomicBool,
    generation: AtomicU64,
}

impl Default for MockTreeHandle {
    fn default() -> Self {
        Self {
            known: DashMap::new(),
            applied: Mutex::new(Vec::new()),
            streams: DashMap::new(),
            applied_pages: Mutex::new(Vec::new()),
            seeded: Mutex::new(HashSet::new()),
            no_policy: AtomicBool::new(false),
            generation: AtomicU64::new(1),
        }
    }
}

impl MockTreeHandle {
    fn mark_known(&self, model_id: &str, tree_kind: TreeKind, node_hash: u64) {
        self.known
            .insert((model_id.to_string(), tree_kind, node_hash), ());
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

    fn tree_seed_state(&self, model_id: &str, tree_kind: TreeKind) -> TreeSeedState {
        if self.no_policy.load(Ordering::Relaxed) {
            return TreeSeedState::NoPolicy;
        }
        let gen = self.generation.load(Ordering::Relaxed);
        if self
            .seeded
            .lock()
            .contains(&(model_id.to_owned(), tree_kind))
        {
            TreeSeedState::Seeded(gen)
        } else {
            TreeSeedState::Unseeded(gen)
        }
    }

    fn mark_tree_seeded(&self, model_id: &str, tree_kind: TreeKind, expected_generation: u64) {
        if self.no_policy.load(Ordering::Relaxed) {
            return;
        }
        if self.generation.load(Ordering::Relaxed) == expected_generation {
            self.seeded.lock().insert((model_id.to_owned(), tree_kind));
        }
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

    fn set_peers(&self, peers: &[&str]) {
        *self.peers.lock() = peers.iter().map(|s| (*s).into()).collect();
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
    let mut by_key: HashMap<String, Vec<TreeDelta>> = HashMap::new();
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
    assert_eq!(
        decode_cursor(request.cursor.as_deref()),
        0,
        "initial repair starts at offset 0 for legacy and v2 responders alike"
    );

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
    let mut by_session: HashMap<Uuid, Vec<TreeRepairPage>> = HashMap::new();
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
async fn unknown_hash_targets_delta_sender_over_other_alive_peers() {
    let mesh = MeshKV::new("router-1".into());
    let adapter = adapter_over(
        &mesh,
        empty_handle(),
        MockPeerList::with(&["router-0", "router-2", "router-3", "router-4"]),
    );

    // Repeat across multiple models so random selection cannot pass by chance.
    for i in 0..8 {
        let model = format!("model-{i}");
        let batch = vec![delta(100 + i, "http://p0")];
        let bytes = Bytes::from(bincode::serialize(&batch).unwrap());
        adapter.handle_incoming_batch_from(Some("router-0"), &model, &[bytes]);
    }

    let publishes = drain_repair_publishes(&mesh);
    assert_eq!(publishes.len(), 8);
    for (target, _, payload) in &publishes {
        assert_eq!(
            target, "router-0",
            "repair must target the delta's sender when alive"
        );
        let request: TreeRepairRequest = bincode::deserialize(payload).unwrap();
        assert_eq!(request.target_peer_id, "router-0");
    }
}

#[derive(Debug)]
struct TargetedLookupTree {
    by_hash: DashMap<(String, TreeKind, u64), RepairEntry>,
    full_walk_calls: AtomicUsize,
}

impl TargetedLookupTree {
    fn new() -> Self {
        Self {
            by_hash: DashMap::new(),
            full_walk_calls: AtomicUsize::new(0),
        }
    }
}

impl TreeHandle for TargetedLookupTree {
    fn apply_known_remote_insert(&self, _: &str, _: TreeKind, _: u64, _: &str) -> bool {
        false
    }

    fn lookup_repair_entry(
        &self,
        model_id: &str,
        tree_kind: TreeKind,
        node_hash: u64,
    ) -> Option<RepairEntry> {
        self.by_hash
            .get(&(model_id.to_string(), tree_kind, node_hash))
            .map(|e| e.value().clone())
    }

    fn open_repair_stream(
        &self,
        _model_id: &str,
        _tree_kind: TreeKind,
    ) -> Option<Box<dyn Iterator<Item = RepairEntry> + Send>> {
        self.full_walk_calls.fetch_add(1, Ordering::SeqCst);
        None
    }

    fn apply_repair_page(&self, _: &TreeRepairPage) -> usize {
        0
    }
}

#[tokio::test]
async fn responder_serves_targeted_hash_lookup_without_walking_full_tree() {
    let mesh = MeshKV::new("router-0".into());
    let tree = Arc::new(TargetedLookupTree::new());
    tree.by_hash.insert(
        ("glm-5".into(), TreeKind::Token, 77),
        token_entry(&[1, 2, 3, 4], &[("http://p0", 1)]),
    );
    tree.by_hash.insert(
        ("glm-5".into(), TreeKind::Token, 88),
        token_entry(&[5, 6, 7, 8], &[("http://p1", 2)]),
    );
    let adapter = adapter_over(&mesh, tree.clone(), empty_peers());

    let request = TreeRepairRequest {
        session_id: Uuid::now_v7(),
        requester_peer_id: "router-1".into(),
        target_peer_id: "router-0".into(),
        model_id: "glm-5".into(),
        tree_kind: TreeKind::Token,
        cursor: Some(encode_v2_cursor(
            0,
            &RepairStreamMode::Targeted(vec![77, 88]),
        )),
        reason: RepairReason::UnknownHash(77),
    };
    adapter.respond_to_repair_request(request, || true);

    assert_eq!(
        tree.full_walk_calls.load(Ordering::SeqCst),
        0,
        "targeted hash lookup must not walk the full tree"
    );
    let publishes = drain_page_publishes(&mesh);
    assert_eq!(publishes.len(), 1);
    let page: TreeRepairPage = bincode::deserialize(&publishes[0].2).unwrap();
    assert!(page.is_last);
    assert!(page.next_cursor.is_none());
    assert_eq!(page.entries.len(), 2);
}

#[tokio::test]
async fn fresh_requester_runs_cold_start_full_sync_before_targeted_lookups() {
    let mesh = MeshKV::new("router-1".into());
    let adapter = adapter_over(&mesh, empty_handle(), MockPeerList::with(&["router-0"]));

    // First unknown delta on an unseeded tree must request a full sync.
    let first = vec![delta(11, "http://p0")];
    adapter.handle_incoming_batch_from(
        Some("router-0"),
        "glm-5",
        &[Bytes::from(bincode::serialize(&first).unwrap())],
    );
    let reqs = drain_repair_publishes(&mesh);
    assert_eq!(reqs.len(), 1);
    let cold_req: TreeRepairRequest = bincode::deserialize(&reqs[0].2).unwrap();
    assert!(matches!(
        parse_cursor(cold_req.cursor.as_deref()),
        ParsedCursor::V2 {
            offset: 0,
            mode: RepairStreamMode::Full
        }
    ));

    // Complete the cold-start full sync.
    let ack = make_page(
        cold_req.session_id,
        "glm-5",
        TreeKind::String,
        0,
        vec![string_entry("seed", &[("http://p0", 1)])],
        None,
        true,
    );
    adapter.handle_incoming_repair_page(&[page_bytes(&ack)]);
    assert!(adapter.outstanding_repairs.is_empty());

    // Subsequent unknown hashes must use targeted lookup rather than full sync.
    let next = vec![delta(22, "http://p0"), delta(33, "http://p0")];
    adapter.handle_incoming_batch_from(
        Some("router-0"),
        "glm-5",
        &[Bytes::from(bincode::serialize(&next).unwrap())],
    );
    let reqs2 = drain_repair_publishes(&mesh);
    assert_eq!(reqs2.len(), 1);
    let warm_req: TreeRepairRequest = bincode::deserialize(&reqs2[0].2).unwrap();
    assert!(matches!(
        parse_cursor(warm_req.cursor.as_deref()),
        ParsedCursor::V2 {
            offset: 0,
            mode: RepairStreamMode::Targeted(ref hashes)
        } if hashes == &[22, 33]
    ));
}

#[tokio::test]
async fn rolling_upgrade_cursor_negotiation_handles_legacy_responders_and_requesters() {
    // New requester -> legacy responder: v2 cursor prefix decodes as legacy u64 offset.
    let v2 = encode_v2_cursor(42, &RepairStreamMode::Full);
    assert_eq!(
        decode_cursor(Some(&v2)),
        42,
        "legacy responders reading bincode u64 must see the exact entry offset"
    );

    // Legacy requester (cursor=None) -> new responder: emits unwindowed legacy pages
    // whose terminal page always has next_cursor=None.
    let mesh = MeshKV::new("router-0".into());
    let td = td_namespace(&mesh);
    let req_ns = req_namespace(&mesh);
    let page_ns = mesh.configure_stream_prefix(
        REPAIR_PAGE_PREFIX,
        StreamConfig {
            max_buffer_bytes: 16 * 1024 * 1024,
            routing: StreamRouting::Targeted,
        },
    );
    let half_page = TREE_REPAIR_PAGE_BYTE_CAP / 2 + 1;
    let canned: Vec<RepairEntry> = (0..4)
        .map(|i| {
            string_entry(
                &format!("legacy-{i}-{}", "y".repeat(half_page)),
                &[("http://p0", i)],
            )
        })
        .collect();
    let tree = Arc::new(MockTreeHandle::default());
    tree.set_repair_stream("model-1", TreeKind::String, canned.clone());
    let responder = TreeSyncAdapter::new(
        td,
        req_ns,
        page_ns,
        tree,
        MockPeerList::with(&["legacy-peer"]),
        "router-0".into(),
    );

    let legacy_req = make_request(
        Uuid::now_v7(),
        "router-0",
        "legacy-peer",
        "model-1",
        TreeKind::String,
        None,
    );
    responder.respond_to_repair_request(legacy_req, || true);

    let pages: Vec<TreeRepairPage> = drain_page_publishes(&mesh)
        .into_iter()
        .map(|(_, _, p)| bincode::deserialize(&p).unwrap())
        .collect();
    assert_eq!(
        pages.len(),
        4,
        "legacy requester receives all 4 pages in one pass"
    );
    for (idx, page) in pages.iter().enumerate() {
        let is_last = idx == pages.len() - 1;
        assert_eq!(page.is_last, is_last);
        assert_eq!(page.next_cursor.is_none(), is_last);
    }
}

#[tokio::test]
async fn windowed_paging_accounts_for_oversized_deferred_entry_size() {
    // Two 3 MiB entries (each valid as a sole-entry oversized page > 2 MiB
    // soft cap, < 9.9 MiB wire ceiling) under a 4 MiB window budget must be
    // split into two 1-page windows rather than emitted together as a 6 MiB window.
    let oversized_len = TREE_REPAIR_PAGE_BYTE_CAP + 1024 * 1024; // ~3 MiB
    let entries = vec![
        string_entry(&"a".repeat(oversized_len), &[("w1", 1)]),
        string_entry(&"b".repeat(oversized_len), &[("w1", 2)]),
    ];
    let pager = PagingIter::new(
        Box::new(entries.into_iter()),
        Uuid::now_v7(),
        "m".into(),
        TreeKind::String,
        TREE_REPAIR_PAGE_BYTE_CAP,
        0,
        &|| true,
    )
    .with_window(8, 4 * 1024 * 1024, RepairStreamMode::Full);

    let pages: Vec<TreeRepairPage> = pager.collect();
    assert_eq!(
        pages.len(),
        1,
        "second 3 MiB oversized entry must defer to the next window instead of exceeding 4 MiB"
    );
    assert!(pages[0].is_last);
    assert!(pages[0].next_cursor.is_some());
}

#[tokio::test]
async fn responder_resumes_parked_iterator_across_windows_without_reopening_tree() {
    let responder_mesh = MeshKV::new("router-0".into());
    let responder_td = td_namespace(&responder_mesh);
    let responder_req = req_namespace(&responder_mesh);
    let responder_pages = responder_mesh.configure_stream_prefix(
        REPAIR_PAGE_PREFIX,
        StreamConfig {
            max_buffer_bytes: 4 * 1024 * 1024,
            routing: StreamRouting::Targeted,
        },
    );
    let open_calls = Arc::new(AtomicUsize::new(0));
    #[derive(Debug)]
    struct CountingOpenTree {
        opens: Arc<AtomicUsize>,
        entries: Vec<RepairEntry>,
    }
    impl TreeHandle for CountingOpenTree {
        fn apply_known_remote_insert(&self, _: &str, _: TreeKind, _: u64, _: &str) -> bool {
            false
        }
        fn open_repair_stream(
            &self,
            _: &str,
            _: TreeKind,
        ) -> Option<Box<dyn Iterator<Item = RepairEntry> + Send>> {
            self.opens.fetch_add(1, Ordering::SeqCst);
            Some(Box::new(self.entries.clone().into_iter()))
        }
        fn apply_repair_page(&self, _: &TreeRepairPage) -> usize {
            0
        }
    }
    let half_page = TREE_REPAIR_PAGE_BYTE_CAP / 2 + 1;
    let canned: Vec<RepairEntry> = (0..4)
        .map(|i| string_entry(&format!("p{i}-{}", "z".repeat(half_page)), &[("w1", i)]))
        .collect();
    let responder = TreeSyncAdapter::new(
        responder_td,
        responder_req,
        responder_pages,
        Arc::new(CountingOpenTree {
            opens: Arc::clone(&open_calls),
            entries: canned.clone(),
        }),
        MockPeerList::with(&["router-1"]),
        "router-0".into(),
    );

    let mut cursor = Some(encode_v2_cursor(0, &RepairStreamMode::Full));
    let mut received = Vec::new();
    while let Some(cur) = cursor.take() {
        let req = TreeRepairRequest {
            session_id: Uuid::now_v7(),
            requester_peer_id: "router-1".into(),
            target_peer_id: "router-0".into(),
            model_id: "m".into(),
            tree_kind: TreeKind::String,
            cursor: Some(cur),
            reason: RepairReason::UnknownHash(0),
        };
        responder.respond_to_repair_request(req, || true);
        let pages: Vec<TreeRepairPage> = drain_page_publishes(&responder_mesh)
            .into_iter()
            .map(|(_, _, p)| bincode::deserialize(&p).unwrap())
            .collect();
        for page in pages {
            received.extend(page.entries);
            if page.is_last {
                cursor = page.next_cursor;
            }
        }
    }

    assert_eq!(received, canned);
    assert_eq!(
        open_calls.load(Ordering::SeqCst),
        1,
        "parked iterator must be resumed across windows without reopening the tree"
    );
}

#[tokio::test]
async fn windowed_full_repair_completes_without_fifo_buffer_eviction() {
    // Responder has a 4 MiB page buffer (window budget = 2 MiB, i.e. 1 page per
    // window) and a 6-entry (~6 MiB) tree that would FIFO-evict earlier pages
    // if pushed in one unwindowed burst.
    let responder_mesh = MeshKV::new("router-0".into());
    let responder_td = td_namespace(&responder_mesh);
    let responder_req = req_namespace(&responder_mesh);
    let responder_pages = responder_mesh.configure_stream_prefix(
        REPAIR_PAGE_PREFIX,
        StreamConfig {
            max_buffer_bytes: 4 * 1024 * 1024,
            routing: StreamRouting::Targeted,
        },
    );
    let half_page = TREE_REPAIR_PAGE_BYTE_CAP / 2 + 1;
    let canned: Vec<RepairEntry> = (0..6)
        .map(|i| {
            string_entry(
                &format!("{i}-{}", "x".repeat(half_page)),
                &[("http://p0", i)],
            )
        })
        .collect();
    let responder_tree = Arc::new(MockTreeHandle::default());
    responder_tree.set_repair_stream("model-big", TreeKind::String, canned.clone());
    let responder = TreeSyncAdapter::new(
        responder_td,
        responder_req,
        responder_pages,
        responder_tree,
        MockPeerList::with(&["router-1"]),
        "router-0".into(),
    );

    let requester_mesh = MeshKV::new("router-1".into());
    let requester_tree = Arc::new(MockTreeHandle::default());
    let requester = adapter_over(
        &requester_mesh,
        requester_tree.clone(),
        MockPeerList::with(&["router-0"]),
    );

    // Kick off repair from an unknown delta.
    let batch = vec![delta(999, "http://p0")];
    requester.handle_incoming_batch_from(
        Some("router-0"),
        "model-big",
        &[Bytes::from(bincode::serialize(&batch).unwrap())],
    );

    let mut windows = 0usize;
    let mut received: Vec<RepairEntry> = Vec::new();
    for _ in 0..16 {
        let reqs = drain_repair_publishes(&requester_mesh);
        if reqs.is_empty() {
            break;
        }
        assert_eq!(reqs.len(), 1);
        windows += 1;
        let request: TreeRepairRequest = bincode::deserialize(&reqs[0].2).unwrap();
        responder.respond_to_repair_request(request, || true);

        let pages = drain_page_publishes(&responder_mesh);
        assert!(
            !pages.is_empty(),
            "window {windows} must emit at least one page without eviction"
        );
        for (_, _, payload) in pages {
            let page: TreeRepairPage = bincode::deserialize(&payload).unwrap();
            received.extend(page.entries.clone());
            requester.handle_incoming_repair_page(&[payload]);
        }
    }

    assert!(
        windows >= 2,
        "tree larger than send buffer must transfer across multiple windows (got {windows})"
    );
    assert!(
        requester.outstanding_repairs.is_empty(),
        "multi-window repair must close cleanly"
    );
    assert_eq!(received, canned, "every entry must arrive without loss");
}

#[tokio::test]
async fn unknown_hashes_arriving_mid_repair_flush_to_origin_peer_after_completion() {
    let mesh = MeshKV::new("router-1".into());
    let adapter = adapter_over(
        &mesh,
        empty_handle(),
        MockPeerList::with(&["router-0", "router-2"]),
    );

    // Start an initial cold-start repair targeted at router-0.
    let first = vec![delta(10, "http://p0")];
    adapter.handle_incoming_batch_from(
        Some("router-0"),
        "model-1",
        &[Bytes::from(bincode::serialize(&first).unwrap())],
    );
    let initial_reqs = drain_repair_publishes(&mesh);
    assert_eq!(initial_reqs.len(), 1);
    let initial_req: TreeRepairRequest = bincode::deserialize(&initial_reqs[0].2).unwrap();
    assert_eq!(initial_req.target_peer_id, "router-0");

    // While that session is in flight, router-2 emits two new hashes.
    let mid = vec![delta(20, "http://p1"), delta(21, "http://p1")];
    adapter.handle_incoming_batch_from(
        Some("router-2"),
        "model-1",
        &[Bytes::from(bincode::serialize(&mid).unwrap())],
    );
    assert!(
        drain_repair_publishes(&mesh).is_empty(),
        "mid-repair hashes are queued until the active session finishes"
    );

    // Complete the initial full sync; queued hashes must flush to router-2 as a targeted batch.
    let done = make_page(
        initial_req.session_id,
        "model-1",
        TreeKind::String,
        0,
        vec![string_entry("turn-1", &[("http://p0", 1)])],
        None,
        true,
    );
    adapter.handle_incoming_repair_page(&[page_bytes(&done)]);

    let followup = drain_repair_publishes(&mesh);
    assert_eq!(followup.len(), 1);
    assert_eq!(followup[0].0, "router-2");
    let followup_req: TreeRepairRequest = bincode::deserialize(&followup[0].2).unwrap();
    assert!(matches!(
        parse_cursor(followup_req.cursor.as_deref()),
        ParsedCursor::V2 {
            offset: 0,
            mode: RepairStreamMode::Targeted(ref hashes)
        } if hashes == &[20, 21]
    ));
}

#[tokio::test]
async fn retry_exhaustion_dispatches_next_queued_producer_instead_of_dropping_it() {
    let mesh = MeshKV::new("router-1".into());
    let tree = empty_handle();
    tree.mark_tree_seeded("model-1", TreeKind::String, 1);
    let adapter = adapter_over(&mesh, tree, MockPeerList::with(&["router-0", "router-2"]));

    let mut progress = RepairProgress::new(
        Uuid::now_v7(),
        "router-0".into(),
        Instant::now() - Duration::from_secs(60),
    );
    progress.retry_count = 3; // at max retries
    progress.pending.push(&[55, 66], false, Some("router-2"));
    adapter
        .outstanding_repairs
        .insert(("model-1".into(), TreeKind::String), progress);

    adapter.scan_for_retries(Instant::now(), Duration::from_secs(5), 3);

    let publishes = drain_repair_publishes(&mesh);
    assert_eq!(
        publishes.len(),
        1,
        "queued healthy producer must be dispatched when the active session exhausts retries"
    );
    assert_eq!(publishes[0].0, "router-2");
    let req: TreeRepairRequest = bincode::deserialize(&publishes[0].2).unwrap();
    assert!(matches!(
        parse_cursor(req.cursor.as_deref()),
        ParsedCursor::V2 {
            offset: 0,
            mode: RepairStreamMode::Targeted(ref hashes)
        } if hashes == &[55, 66]
    ));
    let active = adapter
        .outstanding_repairs
        .get(&("model-1".into(), TreeKind::String))
        .expect("follow-up session active");
    assert_eq!(
        active.retry_count, 0,
        "follow-up session gets a fresh retry budget"
    );
}

#[tokio::test]
async fn pending_queue_overflow_preserves_each_contributing_producer() {
    let mut pending = PendingRepair::default();
    let batch_a: Vec<u64> = (1..=300).collect();
    let batch_b: Vec<u64> = vec![901, 902];
    pending.push(&batch_a, false, Some("router-0"));
    pending.push(&batch_b, false, Some("router-2"));

    let alive = vec!["router-0".to_string(), "router-2".to_string()];
    let mut drained = Vec::new();
    while let Some(item) = pending.pop_next(&alive, Some(1)) {
        drained.push(item);
    }
    assert_eq!(
        drained.len(),
        2,
        "both contributing producers must be retained"
    );
    assert!(drained.contains(&(Some("router-0".into()), PendingPeerWork::FullSync)));
    assert!(drained.contains(&(
        Some("router-2".into()),
        PendingPeerWork::Hashes(vec![901, 902])
    )));
}

#[tokio::test]
async fn pending_queue_peer_cap_sweeps_65th_producer_after_drain() {
    let mut pending = PendingRepair::default();
    let mut alive = Vec::new();
    for i in 0..=MAX_PENDING_REPAIR_PEERS {
        let peer = format!("router-{i}");
        alive.push(peer.clone());
        pending.push(&[i as u64 + 1], false, Some(&peer));
    }
    assert_eq!(pending.by_peer.len(), MAX_PENDING_REPAIR_PEERS);
    assert!(pending.peer_overflow_full_sync);

    let mut full_synced_peers = HashSet::new();
    while let Some((peer, work)) = pending.pop_next(&alive, Some(1)) {
        if work == PendingPeerWork::FullSync {
            if let Some(p) = peer {
                full_synced_peers.insert(p);
            }
        }
    }
    let peer_65 = format!("router-{MAX_PENDING_REPAIR_PEERS}");
    assert!(
        full_synced_peers.contains(&peer_65),
        "65th producer must be swept for FullSync after the bounded queue drains"
    );
}

#[tokio::test]
async fn expired_parked_walk_restarts_v2_full_sync_at_offset_zero() {
    let mesh = MeshKV::new("router-0".into());
    let tree = empty_handle();
    let entries: Vec<RepairEntry> = (0..6)
        .map(|i| {
            string_entry(
                &format!("p{i}-{}", "x".repeat(900_000)),
                &[("http://p0", 1)],
            )
        })
        .collect();
    tree.set_repair_stream("model-1", TreeKind::String, entries.clone());

    let td = td_namespace(&mesh);
    let req = req_namespace(&mesh);
    let pages = mesh.configure_stream_prefix(
        REPAIR_PAGE_PREFIX,
        StreamConfig {
            max_buffer_bytes: 4 * 1024 * 1024,
            routing: StreamRouting::Targeted,
        },
    );
    let adapter = TreeSyncAdapter::new(
        td,
        req,
        pages,
        tree.clone(),
        MockPeerList::with(&["router-1"]),
        "router-0".into(),
    );

    // Window 1 emits entries 0..k and parks the walk.
    let w1_req = TreeRepairRequest {
        session_id: Uuid::now_v7(),
        requester_peer_id: "router-1".into(),
        target_peer_id: "router-0".into(),
        model_id: "model-1".into(),
        tree_kind: TreeKind::String,
        cursor: Some(encode_v2_cursor(0, &RepairStreamMode::Full)),
        reason: RepairReason::UnknownHash(0),
    };
    adapter.respond_to_repair_request(w1_req, || true);
    let w1_pages = drain_page_publishes(&mesh);
    let next_cursor = w1_pages
        .last()
        .and_then(|(_, _, bytes)| bincode::deserialize::<TreeRepairPage>(bytes).ok())
        .and_then(|p| p.next_cursor)
        .expect("window 1 emits continuation cursor");
    let skipped_count = decode_cursor(Some(&next_cursor)) as usize;
    assert!(skipped_count > 0 && skipped_count < entries.len());

    // Simulate parked walk expiry AND eviction of entry 0 from the tree.
    adapter.paused_walks.lock().clear();
    let mut after_eviction = entries.clone();
    after_eviction.remove(0);
    tree.set_repair_stream("model-1", TreeKind::String, after_eviction);

    // Continuation request arrives after expiry: must restart at offset 0 so
    // the first unsent entry (`entries[skipped_count]`) is not skipped.
    let w2_req = TreeRepairRequest {
        session_id: Uuid::now_v7(),
        requester_peer_id: "router-1".into(),
        target_peer_id: "router-0".into(),
        model_id: "model-1".into(),
        tree_kind: TreeKind::String,
        cursor: Some(next_cursor),
        reason: RepairReason::UnknownHash(0),
    };
    adapter.respond_to_repair_request(w2_req, || true);
    let w2_pages = drain_page_publishes(&mesh);
    let first_w2_entry = w2_pages
        .first()
        .and_then(|(_, _, bytes)| bincode::deserialize::<TreeRepairPage>(bytes).ok())
        .and_then(|p| p.entries.into_iter().next())
        .expect("restarted window 2 emits entries from start");
    assert_eq!(
        first_w2_entry, entries[1],
        "expired parked walk must restart from offset 0 rather than skipping by stale count"
    );
}

#[tokio::test]
async fn targeted_continuation_cursor_stays_under_wire_ceiling() {
    let hashes: Vec<u64> = (1..=MAX_TARGETED_REPAIR_HASHES as u64).collect();
    let mode = RepairStreamMode::Targeted(hashes);
    let overhead = page_envelope_overhead(
        "model-with-256-targeted-hashes",
        CursorOverheadSample::V2(&mode),
    );
    assert!(
        overhead > 2000,
        "envelope overhead must include the 256-hash cursor ({overhead} bytes)"
    );

    // Build an entry that fits right under the adjusted wire ceiling, followed
    // by a second entry that forces `next_cursor` onto page 0.
    let ceiling = TREE_REPAIR_PAGE_HARD_CEILING - overhead;
    let payload_len = ceiling.saturating_sub(128);
    let entries = vec![
        string_entry(&"a".repeat(payload_len), &[("http://p0", 1)]),
        string_entry("second-entry", &[("http://p0", 1)]),
    ];
    let pager = PagingIter::new(
        Box::new(entries.into_iter()),
        Uuid::now_v7(),
        "model-with-256-targeted-hashes".into(),
        TreeKind::String,
        TREE_REPAIR_PAGE_BYTE_CAP,
        0,
        &|| true,
    )
    .with_window(
        TREE_REPAIR_WINDOW_MAX_PAGES,
        TREE_REPAIR_WINDOW_MAX_BYTES,
        mode,
    );

    let pages: Vec<TreeRepairPage> = pager.collect();
    assert!(!pages.is_empty());
    for page in &pages {
        let encoded_len = bincode::serialized_size(page).unwrap() as usize;
        assert!(
            encoded_len <= MAX_STREAM_CHUNK_BYTES,
            "serialized page ({encoded_len}) must stay within MAX_STREAM_CHUNK_BYTES ({MAX_STREAM_CHUNK_BYTES})"
        );
    }
}

#[tokio::test]
async fn oversized_v2_cursor_is_rejected_without_acknowledgment() {
    let mesh = MeshKV::new("router-0".into());
    let tree = empty_handle();
    tree.set_repair_stream(
        "model-1",
        TreeKind::String,
        vec![string_entry("p0", &[("http://p0", 1)])],
    );
    let adapter = adapter_over(&mesh, tree, MockPeerList::with(&["router-1"]));

    // Craft a v2 cursor claiming 300 hashes (> MAX_TARGETED_REPAIR_HASHES = 256).
    let mut bad_cursor = Vec::new();
    bad_cursor.extend_from_slice(&0u64.to_le_bytes());
    bad_cursor.extend_from_slice(REPAIR_CURSOR_V2_MAGIC);
    bad_cursor.push(REPAIR_CURSOR_V2_MODE_TARGETED);
    bad_cursor.extend_from_slice(&300u16.to_le_bytes());
    for i in 0u64..300 {
        bad_cursor.extend_from_slice(&i.to_le_bytes());
    }
    assert_eq!(parse_cursor(Some(&bad_cursor)), ParsedCursor::Invalid);

    let req = TreeRepairRequest {
        session_id: Uuid::now_v7(),
        requester_peer_id: "router-1".into(),
        target_peer_id: "router-0".into(),
        model_id: "model-1".into(),
        tree_kind: TreeKind::String,
        cursor: Some(bad_cursor),
        reason: RepairReason::UnknownHash(1),
    };
    adapter.respond_to_repair_request(req, || true);
    let published = drain_page_publishes(&mesh);
    assert!(
        published.is_empty(),
        "oversized v2 cursor must be rejected without sending an empty ACK page"
    );
}

#[tokio::test]
async fn legacy_responder_failover_preserves_v2_windowed_cursor() {
    let mesh = MeshKV::new("router-1".into());
    let adapter = adapter_over(
        &mesh,
        empty_handle(),
        MockPeerList::with(&["router-0", "router-2"]),
    );

    // Active session received page 0 with a legacy plain 8-byte cursor from router-0.
    let legacy_cursor = bincode::serialize(&5u64).unwrap();
    let session_id = Uuid::now_v7();
    let mut progress = RepairProgress::with_request(
        session_id,
        "router-0".into(),
        Instant::now() - Duration::from_secs(10),
        Some(encode_v2_cursor(0, &RepairStreamMode::Full)),
        0,
        true,
        PendingRepair::default(),
    );
    progress.applied.insert(0, Some(legacy_cursor));
    progress.retry_count = 1; // force switch to router-2 on timeout
    adapter
        .outstanding_repairs
        .insert(("model-1".into(), TreeKind::String), progress);

    adapter.scan_for_retries(Instant::now(), Duration::from_secs(5), 3);
    let publishes = drain_repair_publishes(&mesh);
    assert_eq!(publishes.len(), 1);
    assert_eq!(publishes[0].0, "router-2");
    let req: TreeRepairRequest = bincode::deserialize(&publishes[0].2).unwrap();
    assert_eq!(
        parse_cursor(req.cursor.as_deref()),
        ParsedCursor::V2 {
            offset: 0,
            mode: RepairStreamMode::Full,
        },
        "failover from legacy responder must send a v2 Full cursor at offset 0"
    );
}

#[tokio::test]
async fn temporary_membership_gap_preserves_pending_queue_until_peers_return() {
    let mesh = MeshKV::new("router-1".into());
    let tree = empty_handle();
    let peers = MockPeerList::with(&["router-0", "router-2"]);
    let adapter = adapter_over(&mesh, tree, peers.clone());

    let session_id = Uuid::now_v7();
    let mut progress = RepairProgress::with_request(
        session_id,
        "router-0".into(),
        Instant::now(),
        Some(encode_v2_cursor(0, &RepairStreamMode::Full)),
        10,
        true,
        PendingRepair::default(),
    );
    progress.pending.push(&[77, 88], false, Some("router-2"));
    adapter
        .outstanding_repairs
        .insert(("model-1".into(), TreeKind::String), progress);

    // Membership drops to empty right before the active session completes.
    peers.set_peers(&[]);
    let done = make_page(
        session_id,
        "model-1",
        TreeKind::String,
        0,
        vec![string_entry("turn-1", &[("http://p0", 1)])],
        None,
        true,
    );
    adapter.handle_incoming_repair_page(&[page_bytes(&done)]);
    assert!(drain_repair_publishes(&mesh).is_empty());

    {
        let parked = adapter
            .outstanding_repairs
            .get(&("model-1".into(), TreeKind::String))
            .expect("pending queue must stay parked across temporary membership gap");
        assert!(parked.waiting_for_peer);
        assert!(!parked.pending.is_empty());
    }

    // Peers return: next retry scan dispatches the preserved pending batch.
    peers.set_peers(&["router-2"]);
    adapter.scan_for_retries(Instant::now(), Duration::from_secs(5), 3);
    let publishes = drain_repair_publishes(&mesh);
    assert_eq!(publishes.len(), 1);
    assert_eq!(publishes[0].0, "router-2");
    let req: TreeRepairRequest = bincode::deserialize(&publishes[0].2).unwrap();
    assert_eq!(
        parse_cursor(req.cursor.as_deref()),
        ParsedCursor::V2 {
            offset: 0,
            mode: RepairStreamMode::Targeted(vec![77, 88]),
        }
    );
}

#[tokio::test]
async fn concurrent_park_paused_walk_never_exceeds_capacity() {
    let mesh = MeshKV::new("router-0".into());
    let adapter = adapter_over(&mesh, empty_handle(), MockPeerList::with(&["router-1"]));

    std::thread::scope(|scope| {
        for t in 0..4usize {
            let adapter = Arc::clone(&adapter);
            scope.spawn(move || {
                for i in 0..30usize {
                    let pager = PagingIter::new(
                        Box::new(std::iter::empty()),
                        Uuid::now_v7(),
                        format!("m-{t}-{i}"),
                        TreeKind::String,
                        TREE_REPAIR_PAGE_BYTE_CAP,
                        0,
                        &|| true,
                    );
                    adapter.park_paused_walk(
                        (format!("peer-{t}"), format!("m-{t}-{i}"), TreeKind::String),
                        vec![1, 2, 3],
                        pager,
                        &|| true,
                    );
                }
            });
        }
    });

    assert!(
        adapter.paused_walks.lock().len() <= MAX_PAUSED_REPAIR_WALKS,
        "parked walk count must never exceed MAX_PAUSED_REPAIR_WALKS"
    );
}

#[tokio::test]
async fn targeted_timeout_retries_producer_before_switching_peers() {
    let mesh = MeshKV::new("router-1".into());
    let adapter = adapter_over(
        &mesh,
        empty_handle(),
        MockPeerList::with(&["router-0", "router-2"]),
    );

    let cursor = encode_v2_cursor(0, &RepairStreamMode::Targeted(vec![42]));
    let progress = RepairProgress::with_request(
        Uuid::now_v7(),
        "router-0".into(),
        Instant::now() - Duration::from_secs(10),
        Some(cursor.clone()),
        42,
        false,
        PendingRepair::default(),
    );
    adapter
        .outstanding_repairs
        .insert(("model-1".into(), TreeKind::String), progress);

    // Retry 1 on a targeted timeout stays with the delta producer (router-0).
    adapter.scan_for_retries(Instant::now(), Duration::from_secs(5), 3);
    let first = drain_repair_publishes(&mesh);
    assert_eq!(first.len(), 1);
    assert_eq!(first[0].0, "router-0");

    // Retry 2 moves to another peer (router-2).
    adapter.scan_for_retries(
        Instant::now() + Duration::from_secs(10),
        Duration::from_secs(5),
        3,
    );
    let second = drain_repair_publishes(&mesh);
    assert_eq!(second.len(), 1);
    assert_eq!(second[0].0, "router-2");
}

#[tokio::test]
async fn no_policy_skips_mesh_repair_requests() {
    let mesh = MeshKV::new("router-1".into());
    let tree = empty_handle();
    tree.no_policy.store(true, Ordering::Relaxed);
    let adapter = adapter_over(&mesh, tree, MockPeerList::with(&["router-0"]));

    let batch = bincode::serialize(&vec![delta(999, "http://p0")]).unwrap();
    adapter.handle_incoming_batch_from(Some("router-0"), "model-random", &[Bytes::from(batch)]);

    assert!(
        drain_repair_publishes(&mesh).is_empty(),
        "gateway without a cache-aware policy must skip repair requests"
    );
    assert!(adapter.outstanding_repairs.is_empty());
}

#[tokio::test]
async fn policy_replacement_mid_full_sync_does_not_mark_new_policy_seeded() {
    let mesh = MeshKV::new("router-1".into());
    let tree = empty_handle();
    let adapter = adapter_over(&mesh, tree.clone(), MockPeerList::with(&["router-0"]));

    let session_id = Uuid::now_v7();
    let progress = RepairProgress::with_request(
        session_id,
        "router-0".into(),
        Instant::now(),
        Some(encode_v2_cursor(0, &RepairStreamMode::Full)),
        0,
        true,
        PendingRepair::default(),
    );
    adapter
        .outstanding_repairs
        .insert(("model-1".into(), TreeKind::String), progress);

    // Page 0 applies to policy generation 1.
    let p0 = TreeRepairPage {
        session_id,
        model_id: "model-1".into(),
        tree_kind: TreeKind::String,
        page_index: 0,
        entries: vec![string_entry("turn-1", &[("http://p0", 1)])],
        next_cursor: Some(encode_v2_cursor(1, &RepairStreamMode::Full)),
        is_last: false,
    };
    adapter.handle_incoming_repair_page(&[page_bytes(&p0)]);

    // Simulate policy replacement before page 1 arrives.
    tree.generation.store(2, Ordering::Relaxed);

    let p1 = make_page(
        session_id,
        "model-1",
        TreeKind::String,
        1,
        vec![string_entry("turn-2", &[("http://p0", 1)])],
        None,
        true,
    );
    adapter.handle_incoming_repair_page(&[page_bytes(&p1)]);

    assert_eq!(
        tree.tree_seed_state("model-1", TreeKind::String),
        TreeSeedState::Unseeded(2),
        "replacement policy that missed page 0 must remain Unseeded"
    );
}

#[tokio::test]
async fn cyclic_pager_eviction_retires_session_via_high_water_mark() {
    let mesh = MeshKV::new("router-1".into());
    let adapter = adapter_over(
        &mesh,
        empty_handle(),
        MockPeerList::with(&["router-0", "router-2"]),
    );

    let mut session_id = Uuid::now_v7();
    let mut progress = RepairProgress::with_request(
        session_id,
        "router-0".into(),
        Instant::now(),
        Some(encode_v2_cursor(0, &RepairStreamMode::Full)),
        0,
        true,
        PendingRepair::default(),
    );
    progress.pending.push(&[42], false, Some("router-2"));
    adapter
        .outstanding_repairs
        .insert(("model-1".into(), TreeKind::String), progress);

    // Reach offset 8, then offset 16 (high-water mark = 16).
    for offset in [8u64, 16u64] {
        let page = TreeRepairPage {
            session_id,
            model_id: "model-1".into(),
            tree_kind: TreeKind::String,
            page_index: 0,
            entries: vec![string_entry("e", &[("http://p0", 1)])],
            next_cursor: Some(encode_v2_cursor(offset, &RepairStreamMode::Full)),
            is_last: true,
        };
        adapter.handle_incoming_repair_page(&[page_bytes(&page)]);
        let pubs = drain_repair_publishes(&mesh);
        assert_eq!(pubs.len(), 1);
        let req: TreeRepairRequest = bincode::deserialize(&pubs[0].2).unwrap();
        session_id = req.session_id;
    }

    // Cycle through 8 -> 16 repeatedly as if pager evicts before every third window.
    let mut retired_to_router2 = false;
    for _ in 0..8 {
        for offset in [8u64, 16u64] {
            let page = TreeRepairPage {
                session_id,
                model_id: "model-1".into(),
                tree_kind: TreeKind::String,
                page_index: 0,
                entries: vec![string_entry("e", &[("http://p0", 1)])],
                next_cursor: Some(encode_v2_cursor(offset, &RepairStreamMode::Full)),
                is_last: true,
            };
            adapter.handle_incoming_repair_page(&[page_bytes(&page)]);
            let pubs = drain_repair_publishes(&mesh);
            assert_eq!(pubs.len(), 1);
            if pubs[0].0 == "router-2" {
                retired_to_router2 = true;
                break;
            }
            let req: TreeRepairRequest = bincode::deserialize(&pubs[0].2).unwrap();
            session_id = req.session_id;
        }
        if retired_to_router2 {
            break;
        }
    }
    assert!(
        retired_to_router2,
        "cyclic 8 -> 16 -> 8 -> 16 replays must retire the session and dispatch queued router-2"
    );
}

#[tokio::test]
async fn repeated_overflow_bursts_dedup_sweep_and_resweep_resubmitted_peer() {
    let mut pending = PendingRepair::default();
    let alive: Vec<String> = (0..=MAX_PENDING_REPAIR_PEERS)
        .map(|i| format!("router-{i}"))
        .collect();

    // Fill 64 slots with FullSync, then overflow with router-64.
    for peer in &alive {
        pending.push(&[], true, Some(peer));
    }
    // Pop the oldest peer (router-0) and record its completed full sync in
    // `overflow_synced_peers`.
    let first = pending.pop_next(&alive, Some(1)).expect("first peer");
    let popped_peer = first.0.clone().expect("named peer");
    assert_eq!(popped_peer, "router-0");
    pending.record_full_sync_completed(&popped_peer, 1);

    // Refill to 64 slots and overflow again with `popped_peer` so its fresh
    // work invalidates its earlier synced marker.
    pending.push(&[1], false, Some("router-64"));
    assert_eq!(pending.by_peer.len(), MAX_PENDING_REPAIR_PEERS);
    pending.push(&[2], false, Some(&popped_peer));

    // Drain `by_peer` and start the sweep, then simulate a second overflow burst
    // while `overflow_sweep` still has entries.
    let mut swept = Vec::new();
    let mut triggered_second_burst = false;
    while let Some((peer, work)) = pending.pop_next(&alive, Some(1)) {
        if work == PendingPeerWork::FullSync {
            if let Some(p) = peer {
                swept.push(p);
            }
        }
        if !triggered_second_burst
            && pending.by_peer.is_empty()
            && !pending.overflow_sweep.is_empty()
        {
            triggered_second_burst = true;
            let len_before = pending.overflow_sweep.len();
            for peer in &alive {
                pending.push(&[99], false, Some(peer));
            }
            // Drain the new by_peer back to sweep and verify overflow_sweep
            // stays bounded by alive.len() without duplicating pending entries.
            while !pending.by_peer.is_empty() {
                let _ = pending.pop_next(&alive, Some(1));
            }
            let _ = pending.pop_next(&alive, Some(1));
            let unique_sweep: HashSet<&String> = pending.overflow_sweep.iter().collect();
            assert_eq!(
                unique_sweep.len(),
                pending.overflow_sweep.len(),
                "overflow_sweep must not contain duplicate peers across bursts"
            );
            assert!(
                pending.overflow_sweep.len() <= alive.len(),
                "overflow_sweep ({}) must stay bounded by alive peer count ({}), was {len_before}",
                pending.overflow_sweep.len(),
                alive.len()
            );
        }
    }
    assert!(
        swept.contains(&popped_peer),
        "producer whose fresh hash overflowed after earlier FullSync must be re-swept"
    );
}

#[tokio::test]
async fn borderline_sole_terminal_targeted_entry_ships_without_dropping() {
    let hashes: Vec<u64> = (1..=MAX_TARGETED_REPAIR_HASHES as u64).collect();
    let mode = RepairStreamMode::Targeted(hashes);
    let cont_overhead = page_envelope_overhead("m", CursorOverheadSample::V2(&mode))
        .max(TREE_REPAIR_PAGE_HEADER_OVERHEAD);
    let term_overhead = page_envelope_overhead("m", CursorOverheadSample::None);
    assert!(
        cont_overhead > term_overhead + 1500,
        "256-hash continuation cursor overhead ({cont_overhead}) must exceed terminal overhead ({term_overhead})"
    );

    // Choose an entry size strictly between the continuation ceiling and the
    // terminal ceiling: it cannot fit with a 256-hash cursor, but fits cleanly
    // as the sole terminal entry (`next_cursor = None`).
    let cont_ceiling = TREE_REPAIR_PAGE_HARD_CEILING - cont_overhead;
    let term_ceiling = TREE_REPAIR_PAGE_HARD_CEILING - term_overhead;
    let target_entry_size = cont_ceiling + (term_ceiling - cont_ceiling) / 2;
    let probe = string_entry("", &[("http://p0", 1)]);
    let base_entry_bytes = repair_entry_size(&probe);
    let payload_len = target_entry_size - base_entry_bytes;
    let borderline = string_entry(&"z".repeat(payload_len), &[("http://p0", 1)]);
    let actual_entry_size = repair_entry_size(&borderline);
    assert!(actual_entry_size > cont_ceiling && actual_entry_size <= term_ceiling);

    let pager = PagingIter::new(
        Box::new(std::iter::once(borderline)),
        Uuid::now_v7(),
        "m".into(),
        TreeKind::String,
        TREE_REPAIR_PAGE_BYTE_CAP,
        0,
        &|| true,
    )
    .with_window(
        TREE_REPAIR_WINDOW_MAX_PAGES,
        TREE_REPAIR_WINDOW_MAX_BYTES,
        mode,
    );

    let pages: Vec<TreeRepairPage> = pager.collect();
    assert_eq!(pages.len(), 1);
    assert_eq!(
        pages[0].entries.len(),
        1,
        "borderline sole terminal entry must ship instead of being dropped"
    );
    assert!(pages[0].is_last);
    assert!(pages[0].next_cursor.is_none());
    let encoded_len = bincode::serialized_size(&pages[0]).unwrap() as usize;
    assert!(encoded_len <= MAX_STREAM_CHUNK_BYTES);
}

#[tokio::test]
async fn targeted_retry_after_dropped_final_page_resumes_at_hash_index() {
    // Responder holds 6 large hashed entries (1 page each). Pages 0..=4 arrive
    // at the requester, page 5 (the terminal page) is dropped, and earlier
    // hashes 0..=4 are evicted before the retry. Resuming by index in the
    // original hash list must deliver hash 5 immediately without replaying
    // pages 0..=4 or shifting past hash 5.
    #[derive(Debug)]
    struct MapLookupHandle {
        entries: Mutex<HashMap<u64, RepairEntry>>,
    }
    impl TreeHandle for MapLookupHandle {
        fn apply_known_remote_insert(&self, _: &str, _: TreeKind, _: u64, _: &str) -> bool {
            false
        }
        fn lookup_repair_entry(&self, _: &str, _: TreeKind, node_hash: u64) -> Option<RepairEntry> {
            self.entries.lock().get(&node_hash).cloned()
        }
        fn open_repair_stream(
            &self,
            _: &str,
            _: TreeKind,
        ) -> Option<Box<dyn Iterator<Item = RepairEntry> + Send>> {
            panic!("targeted retry must never fall back to open_repair_stream")
        }
        fn apply_repair_page(&self, _: &TreeRepairPage) -> usize {
            0
        }
    }

    let hashes: Vec<u64> = (100..106).collect();
    let payload_len = TREE_REPAIR_PAGE_BYTE_CAP / 2 + 1024;
    let mut map = HashMap::new();
    for (idx, &h) in hashes.iter().enumerate() {
        map.insert(
            h,
            string_entry(
                &format!("h{idx}-{}", "x".repeat(payload_len)),
                &[("http://p0", 1)],
            ),
        );
    }
    let resp_handle = Arc::new(MapLookupHandle {
        entries: Mutex::new(map),
    });
    let resp_mesh = MeshKV::new("router-0".into());
    let resp_td = td_namespace(&resp_mesh);
    let resp_req = req_namespace(&resp_mesh);
    let resp_pages = resp_mesh.configure_stream_prefix(
        REPAIR_PAGE_PREFIX,
        StreamConfig {
            max_buffer_bytes: 32 * 1024 * 1024,
            routing: StreamRouting::Targeted,
        },
    );
    let responder = TreeSyncAdapter::new(
        resp_td,
        resp_req,
        resp_pages,
        resp_handle.clone(),
        MockPeerList::with(&["router-1"]),
        "router-0".into(),
    );

    let req_mesh = MeshKV::new("router-1".into());
    let req_tree = empty_handle();
    req_tree.mark_tree_seeded("model-1", TreeKind::String, 1);
    let requester = adapter_over(
        &req_mesh,
        req_tree.clone(),
        MockPeerList::with(&["router-0"]),
    );

    // Kick off a 6-hash targeted repair session on the requester.
    let session_id = Uuid::now_v7();
    let init_cursor = encode_v2_cursor(0, &RepairStreamMode::Targeted(hashes.clone()));
    requester.outstanding_repairs.insert(
        ("model-1".into(), TreeKind::String),
        RepairProgress::with_request(
            session_id,
            "router-0".into(),
            Instant::now() - Duration::from_secs(10),
            Some(init_cursor.clone()),
            hashes[0],
            false,
            PendingRepair::default(),
        ),
    );

    // Responder sends all 6 pages in one window (terminal page => no parked walk).
    let req_msg = TreeRepairRequest {
        session_id,
        requester_peer_id: "router-1".into(),
        target_peer_id: "router-0".into(),
        model_id: "model-1".into(),
        tree_kind: TreeKind::String,
        cursor: Some(init_cursor),
        reason: RepairReason::UnknownHash(hashes[0]),
    };
    responder.respond_to_repair_request(req_msg, || true);
    let first_wave = drain_page_publishes(&resp_mesh);
    assert_eq!(first_wave.len(), 6, "6 entries of >1 MiB emit 6 pages");
    assert!(
        responder.paused_walks.lock().is_empty(),
        "terminal window does not park a walk"
    );

    // Deliver only pages 0..=4 to requester, dropping the final page (page 5).
    for (_, _, payload) in &first_wave[..5] {
        requester.handle_incoming_repair_page(slice::from_ref(payload));
    }

    // Evict earlier hashes 0..=4 on the responder before retry.
    for &h in &hashes[..5] {
        resp_handle.entries.lock().remove(&h);
    }

    // Trigger retry timeout on requester; must resume at hash index 5.
    requester.scan_for_retries(
        Instant::now() + Duration::from_secs(10),
        Duration::from_secs(5),
        3,
    );
    let retries = drain_repair_publishes(&req_mesh);
    assert_eq!(retries.len(), 1);
    assert_eq!(retries[0].0, "router-0");
    let retry_req: TreeRepairRequest = bincode::deserialize(&retries[0].2).unwrap();
    assert_eq!(
        parse_cursor(retry_req.cursor.as_deref()),
        ParsedCursor::V2 {
            offset: 5,
            mode: RepairStreamMode::Targeted(hashes.clone()),
        },
        "retry cursor must carry exact next index (5) in the original hash list"
    );

    // Responder serves the retry in 1 terminal page carrying hash 5.
    responder.respond_to_repair_request(retry_req, || true);
    let second_wave = drain_page_publishes(&resp_mesh);
    assert_eq!(
        second_wave.len(),
        1,
        "retry must deliver only the missing final page without replaying pages 0..=4"
    );
    let final_page: TreeRepairPage = bincode::deserialize(&second_wave[0].2).unwrap();
    assert!(final_page.is_last);
    assert!(final_page.next_cursor.is_none());
    assert_eq!(final_page.entries.len(), 1);
    match &final_page.entries[0] {
        RepairEntry::String { path, .. } => assert!(path.starts_with("h5-")),
        other @ RepairEntry::Token { .. } => panic!("expected String entry, got {other:?}"),
    }

    // Applying the final page completes and clears the session.
    requester.handle_incoming_repair_page(slice::from_ref(&second_wave[0].2));
    assert!(requester.outstanding_repairs.is_empty());
}

#[tokio::test]
async fn retry_inside_continuation_window_preserves_base_cursor_and_resets_on_peer_switch() {
    let mesh = MeshKV::new("router-1".into());
    let adapter = adapter_over(
        &mesh,
        empty_handle(),
        MockPeerList::with(&["router-0", "router-2"]),
    );

    let cursor_10 = encode_v2_cursor(10, &RepairStreamMode::Full);
    let progress = RepairProgress::with_request(
        Uuid::now_v7(),
        "router-0".into(),
        Instant::now() - Duration::from_secs(10),
        Some(cursor_10.clone()),
        0,
        true,
        PendingRepair::default(),
    );
    adapter
        .outstanding_repairs
        .insert(("model-1".into(), TreeKind::String), progress);

    // First timeout with progress on router-0 retries router-0 at cursor 10.
    adapter.scan_for_retries(Instant::now(), Duration::from_secs(5), 3);
    let publishes = drain_repair_publishes(&mesh);
    assert_eq!(publishes.len(), 1);
    assert_eq!(publishes[0].0, "router-0");
    let first_retry: TreeRepairRequest = bincode::deserialize(&publishes[0].2).unwrap();
    assert_eq!(first_retry.cursor, Some(cursor_10));

    // Second timeout switches to replacement peer router-2 and restarts at offset 0.
    adapter.scan_for_retries(
        Instant::now() + Duration::from_secs(10),
        Duration::from_secs(5),
        3,
    );
    let publishes2 = drain_repair_publishes(&mesh);
    assert_eq!(publishes2.len(), 1);
    assert_eq!(publishes2[0].0, "router-2");
    let second_retry: TreeRepairRequest = bincode::deserialize(&publishes2[0].2).unwrap();
    assert_eq!(
        decode_cursor(second_retry.cursor.as_deref()),
        0,
        "switching to a different peer must restart at offset 0"
    );
}

#[tokio::test]
async fn pending_repair_dispatches_older_origins_fifo_without_starvation() {
    let mut pending = PendingRepair::default();
    let alive = vec!["peer-b".into(), "peer-c".into()];

    // While peer-b is active, peer-c queues first, then peer-b queues new misses.
    pending.push(&[101], false, Some("peer-c"));
    pending.push(&[201], false, Some("peer-b"));
    // Coalescing another hash for peer-c keeps peer-c at the front.
    pending.push(&[102], false, Some("peer-c"));

    let first = pending
        .pop_next(&alive, Some(1))
        .expect("first queued origin");
    assert_eq!(
        first,
        (
            Some("peer-c".into()),
            PendingPeerWork::Hashes(vec![101, 102])
        ),
        "older queued origin peer-c must dispatch before newly queued peer-b"
    );

    let second = pending
        .pop_next(&alive, Some(1))
        .expect("second queued origin");
    assert_eq!(
        second,
        (Some("peer-b".into()), PendingPeerWork::Hashes(vec![201]))
    );
}

#[tokio::test]
async fn overflow_sweep_excludes_only_peers_that_actually_completed_full_sync() {
    let mesh = MeshKV::new("router-1".into());
    let tree = empty_handle();
    let adapter = adapter_over(
        &mesh,
        tree,
        MockPeerList::with(&["peer-a", "peer-b", "peer-c"]),
    );

    let pending = PendingRepair {
        peer_overflow_full_sync: true,
        ..Default::default()
    };
    // Start a full sync targeted at peer-a that times out and fails over to peer-b.
    let session_a = Uuid::now_v7();
    adapter.outstanding_repairs.insert(
        ("model-1".into(), TreeKind::String),
        RepairProgress::with_request(
            session_a,
            "peer-a".into(),
            Instant::now() - Duration::from_secs(10),
            Some(encode_v2_cursor(0, &RepairStreamMode::Full)),
            0,
            true,
            pending,
        ),
    );

    // Timeout switches away from peer-a (no progress yet) to another alive peer.
    adapter.scan_for_retries(Instant::now(), Duration::from_secs(5), 3);
    let retries = drain_repair_publishes(&mesh);
    assert_eq!(retries.len(), 1);
    let failover_target = retries[0].0.clone();
    assert_ne!(failover_target, "peer-a");
    let failover_req: TreeRepairRequest = bincode::deserialize(&retries[0].2).unwrap();

    // Failover peer completes its full sync cleanly.
    let done_page = TreeRepairPage {
        session_id: failover_req.session_id,
        model_id: "model-1".into(),
        tree_kind: TreeKind::String,
        page_index: 0,
        entries: vec![string_entry("hello", &[("http://w1", 1)])],
        next_cursor: None,
        is_last: true,
    };
    let done_bytes = Bytes::from(bincode::serialize(&done_page).unwrap());
    adapter.handle_incoming_repair_page(&[done_bytes]);

    // After failover_target completes, overflow sweep must still include peer-a
    // and must exclude failover_target.
    let mut swept_targets = Vec::new();
    for _ in 0..4 {
        let reqs = drain_repair_publishes(&mesh);
        if reqs.is_empty() {
            break;
        }
        let target = reqs[0].0.clone();
        let req: TreeRepairRequest = bincode::deserialize(&reqs[0].2).unwrap();
        swept_targets.push(target);
        let page = TreeRepairPage {
            session_id: req.session_id,
            model_id: "model-1".into(),
            tree_kind: TreeKind::String,
            page_index: 0,
            entries: vec![],
            next_cursor: None,
            is_last: true,
        };
        let bytes = Bytes::from(bincode::serialize(&page).unwrap());
        adapter.handle_incoming_repair_page(&[bytes]);
    }
    assert!(
        swept_targets.contains(&"peer-a".to_string()),
        "original peer-a that timed out must not be excluded from overflow sweep: {swept_targets:?}"
    );
    assert!(
        !swept_targets.contains(&failover_target),
        "peer {failover_target} that completed the full sync should be excluded from overflow sweep: {swept_targets:?}"
    );
}

#[tokio::test]
async fn superseded_responder_cannot_overwrite_newer_parked_walk() {
    let mesh = MeshKV::new("router-0".into());
    let adapter = adapter_over(&mesh, empty_handle(), empty_peers());
    let walk_key = (
        "router-1".to_string(),
        "model-1".to_string(),
        TreeKind::String,
    );

    let newer_cursor = encode_v2_cursor(16, &RepairStreamMode::Full);
    let newer_pager = PagingIter::new(
        Box::new(std::iter::empty()),
        Uuid::now_v7(),
        "model-1".into(),
        TreeKind::String,
        TREE_REPAIR_PAGE_BYTE_CAP,
        0,
        &|| true,
    );
    adapter.park_paused_walk(walk_key.clone(), newer_cursor.clone(), newer_pager, &|| {
        true
    });

    // An older responder task that lost ownership attempts to park its stale pager.
    let stale_cursor = encode_v2_cursor(8, &RepairStreamMode::Full);
    let stale_pager = PagingIter::new(
        Box::new(std::iter::empty()),
        Uuid::now_v7(),
        "model-1".into(),
        TreeKind::String,
        TREE_REPAIR_PAGE_BYTE_CAP,
        0,
        &|| true,
    );
    adapter.park_paused_walk(walk_key.clone(), stale_cursor, stale_pager, &|| false);

    // A superseded responder attempting to take the parked walk must leave it intact.
    assert!(
        adapter
            .take_paused_walk(&walk_key, Some(&newer_cursor), &|| false)
            .is_none(),
        "superseded responder must not remove newer task's parked walk"
    );

    // Newer parked walk must remain intact and match its cursor.
    assert!(
        adapter
            .take_paused_walk(&walk_key, Some(&newer_cursor), &|| true)
            .is_some(),
        "superseded responder must not overwrite newer task's parked walk"
    );
}

#[tokio::test]
async fn partial_targeted_lookup_falls_back_to_full_walk_for_unhashed_split_node() {
    // Peer routed "abcd" and "abxy": "ab" exists as a tenant-bearing split node
    // without an indexed hash, while "abcd" and "abxy" are indexed.
    let policy = Arc::new(crate::policies::CacheAwarePolicy::new());
    policy.set_mesh_attached_for_test(true);
    let h_abcd = kv_index::hash_node_path("abcd");
    let h_abxy = kv_index::hash_node_path("abxy");
    let h_ab = kv_index::hash_node_path("ab");
    policy.apply_repair_page(&TreeRepairPage {
        session_id: Uuid::now_v7(),
        model_id: "model-1".into(),
        tree_kind: TreeKind::String,
        page_index: 0,
        entries: vec![
            string_entry("abcd", &[("http://w1", 1)]),
            string_entry("abxy", &[("http://w2", 2)]),
        ],
        next_cursor: None,
        is_last: true,
    });

    assert!(
        policy
            .lookup_repair_entry("model-1", TreeKind::String, h_ab)
            .is_none(),
        "split node 'ab' is not hash-indexed"
    );
    assert!(
        policy
            .lookup_repair_entry("model-1", TreeKind::String, h_abcd)
            .is_some(),
        "'abcd' is hash-indexed"
    );

    let mesh = MeshKV::new("router-0".into());
    let adapter = adapter_over(&mesh, policy.clone(), empty_peers());

    // 1. All-hit targeted request stays purely targeted (does NOT return split node "ab").
    let all_hit_req = TreeRepairRequest {
        session_id: Uuid::now_v7(),
        requester_peer_id: "router-1".into(),
        target_peer_id: "router-0".into(),
        model_id: "model-1".into(),
        tree_kind: TreeKind::String,
        cursor: Some(encode_v2_cursor(
            0,
            &RepairStreamMode::Targeted(vec![h_abcd, h_abxy]),
        )),
        reason: RepairReason::UnknownHash(h_abcd),
    };
    adapter.respond_to_repair_request(all_hit_req, || true);
    let all_hit_pages: Vec<TreeRepairPage> = drain_page_publishes(&mesh)
        .into_iter()
        .map(|(_, _, b)| bincode::deserialize(&b).unwrap())
        .collect();
    let all_hit_paths: Vec<String> = all_hit_pages
        .into_iter()
        .flat_map(|p| p.entries)
        .filter_map(|e| match e {
            RepairEntry::String { path, .. } => Some(path),
            RepairEntry::Token { .. } => None,
        })
        .collect();
    assert_eq!(all_hit_paths, vec!["abcd", "abxy"]);

    // 2. Partial targeted request [h_abcd (hit), h_ab (miss)] must fall back to
    // the full walk so the unhashed split node "ab" is delivered.
    let partial_req = TreeRepairRequest {
        session_id: Uuid::now_v7(),
        requester_peer_id: "router-1".into(),
        target_peer_id: "router-0".into(),
        model_id: "model-1".into(),
        tree_kind: TreeKind::String,
        cursor: Some(encode_v2_cursor(
            0,
            &RepairStreamMode::Targeted(vec![h_abcd, h_ab]),
        )),
        reason: RepairReason::UnknownHash(h_abcd),
    };
    adapter.respond_to_repair_request(partial_req, || true);
    let partial_pages: Vec<TreeRepairPage> = drain_page_publishes(&mesh)
        .into_iter()
        .map(|(_, _, b)| bincode::deserialize(&b).unwrap())
        .collect();
    let partial_paths: Vec<String> = partial_pages
        .into_iter()
        .flat_map(|p| p.entries)
        .filter_map(|e| match e {
            RepairEntry::String { path, .. } => Some(path),
            RepairEntry::Token { .. } => None,
        })
        .collect();
    assert!(
        partial_paths.iter().any(|p| p == "ab"),
        "partial targeted lookup must fall back to full walk and deliver unhashed split node 'ab': {partial_paths:?}"
    );
    assert!(partial_paths.iter().any(|p| p == "abcd"));
}

#[tokio::test]
async fn continuation_and_retry_stop_when_no_cache_aware_policy_remains() {
    #[derive(Debug)]
    struct RemovablePolicyTree {
        has_policy: AtomicBool,
    }
    impl TreeHandle for RemovablePolicyTree {
        fn apply_known_remote_insert(&self, _: &str, _: TreeKind, _: u64, _: &str) -> bool {
            false
        }
        fn tree_seed_state(&self, _: &str, _: TreeKind) -> TreeSeedState {
            if self.has_policy.load(Ordering::SeqCst) {
                TreeSeedState::Unseeded(1)
            } else {
                TreeSeedState::NoPolicy
            }
        }
        fn open_repair_stream(
            &self,
            _: &str,
            _: TreeKind,
        ) -> Option<Box<dyn Iterator<Item = RepairEntry> + Send>> {
            None
        }
        fn apply_repair_page(&self, _: &TreeRepairPage) -> usize {
            0
        }
    }

    let mesh = MeshKV::new("router-1".into());
    let tree = Arc::new(RemovablePolicyTree {
        has_policy: AtomicBool::new(true),
    });
    let adapter = adapter_over(&mesh, tree.clone(), MockPeerList::with(&["router-0"]));

    // 1. Continuation stops when policy disappears before window closes.
    let session_id = Uuid::now_v7();
    adapter.outstanding_repairs.insert(
        ("model-1".into(), TreeKind::String),
        RepairProgress::with_request(
            session_id,
            "router-0".into(),
            Instant::now(),
            Some(encode_v2_cursor(0, &RepairStreamMode::Full)),
            0,
            true,
            PendingRepair::default(),
        ),
    );
    tree.has_policy.store(false, Ordering::SeqCst);

    let window_page = TreeRepairPage {
        session_id,
        model_id: "model-1".into(),
        tree_kind: TreeKind::String,
        page_index: 0,
        entries: vec![string_entry("hello", &[("http://w1", 1)])],
        next_cursor: Some(encode_v2_cursor(8, &RepairStreamMode::Full)),
        is_last: true,
    };
    let bytes = Bytes::from(bincode::serialize(&window_page).unwrap());
    adapter.handle_incoming_repair_page(&[bytes]);
    assert!(
        drain_repair_publishes(&mesh).is_empty(),
        "must not request another window when no cache-aware policy remains"
    );
    assert!(
        adapter.outstanding_repairs.is_empty(),
        "session must be retired when NoPolicy is observed"
    );

    // 2. Retry scan also retires a stalled session once NoPolicy is observed.
    adapter.outstanding_repairs.insert(
        ("model-1".into(), TreeKind::String),
        RepairProgress::with_request(
            Uuid::now_v7(),
            "router-0".into(),
            Instant::now() - Duration::from_secs(10),
            Some(encode_v2_cursor(0, &RepairStreamMode::Full)),
            0,
            true,
            PendingRepair::default(),
        ),
    );
    adapter.scan_for_retries(Instant::now(), Duration::from_secs(5), 3);
    assert!(drain_repair_publishes(&mesh).is_empty());
    assert!(adapter.outstanding_repairs.is_empty());
}

#[tokio::test]
async fn peer_switch_prefix_replay_terminates_and_dispatches_queued_origin() {
    let mesh = MeshKV::new("router-1".into());
    let tree = empty_handle();
    let adapter = adapter_over(&mesh, tree, MockPeerList::with(&["peer-a", "peer-b"]));

    // Start on peer-a with peer-c queued behind it.
    let mut pending = PendingRepair::default();
    pending.push(&[999], false, Some("peer-c"));
    let init_session = Uuid::now_v7();
    let mut now = Instant::now();
    adapter.outstanding_repairs.insert(
        ("model-1".into(), TreeKind::String),
        RepairProgress::with_request(
            init_session,
            "peer-a".into(),
            now,
            Some(encode_v2_cursor(0, &RepairStreamMode::Full)),
            0,
            true,
            pending,
        ),
    );

    // Simulate peer-a and peer-b both delivering window 1 (offset 8) and
    // repeatedly losing window 2. The repair must NOT ping-pong forever; it
    // must hit the bounded retry/failover limit and dispatch queued peer-c.
    let mut current_session = init_session;
    let mut dispatched_peer_c = false;
    for _ in 0..20 {
        // Current responder delivers window 1 reaching offset 8.
        let win1 = TreeRepairPage {
            session_id: current_session,
            model_id: "model-1".into(),
            tree_kind: TreeKind::String,
            page_index: 0,
            entries: vec![string_entry("prefix", &[("http://w1", 1)])],
            next_cursor: Some(encode_v2_cursor(8, &RepairStreamMode::Full)),
            is_last: true,
        };
        let bytes = Bytes::from(bincode::serialize(&win1).unwrap());
        adapter.handle_incoming_repair_page(&[bytes]);
        // Window 2 request goes out and is lost (never answered).
        let win2_reqs = drain_repair_publishes(&mesh);
        assert_eq!(win2_reqs.len(), 1);

        // Advance time until a timeout either retries same peer, switches peer,
        // or retires and dispatches queued peer-c.
        loop {
            now += Duration::from_secs(10);
            adapter.scan_for_retries(now, Duration::from_secs(5), TREE_REPAIR_MAX_RETRIES);
            let out = drain_repair_publishes(&mesh);
            if out.is_empty() {
                break;
            }
            let req: TreeRepairRequest = bincode::deserialize(&out[0].2).unwrap();
            if req.reason == RepairReason::UnknownHash(999) {
                dispatched_peer_c = true;
                break;
            }
            current_session = req.session_id;
            // If cursor restarted at offset 0 (peer switch), break inner loop
            // to deliver the replacement peer's window 1.
            if decode_cursor(req.cursor.as_deref()) == 0 {
                break;
            }
        }
        if dispatched_peer_c {
            break;
        }
    }

    assert!(
        dispatched_peer_c,
        "peer-a <-> peer-b window-2 loss must hit bounded retry/failover limit and dispatch queued peer-c"
    );
}

#[tokio::test]
async fn out_of_range_targeted_cursor_offset_is_rejected_without_acknowledgment() {
    let bad_cursor = encode_v2_cursor(5, &RepairStreamMode::Targeted(vec![11, 22]));
    assert_eq!(parse_cursor(Some(&bad_cursor)), ParsedCursor::Invalid);

    let mesh = MeshKV::new("router-0".into());
    let adapter = adapter_over(&mesh, empty_handle(), empty_peers());
    let req = TreeRepairRequest {
        session_id: Uuid::now_v7(),
        requester_peer_id: "router-1".into(),
        target_peer_id: "router-0".into(),
        model_id: "model-1".into(),
        tree_kind: TreeKind::String,
        cursor: Some(bad_cursor),
        reason: RepairReason::UnknownHash(11),
    };
    adapter.respond_to_repair_request(req, || true);
    assert!(
        drain_page_publishes(&mesh).is_empty(),
        "out-of-range targeted offset must be rejected without sending a page"
    );
}

#[tokio::test]
async fn targeted_fallback_recomputes_full_cursor_ceiling_for_borderline_entry() {
    // Entry sized between the 256-hash Targeted non-terminal ceiling and the
    // smaller Full non-terminal ceiling must NOT be dropped when a targeted
    // miss switches the pager to Full mode.
    let hashes: Vec<u64> = (1..=MAX_TARGETED_REPAIR_HASHES as u64).collect();
    let targeted_mode = RepairStreamMode::Targeted(hashes.clone());
    let targeted_overhead =
        page_envelope_overhead("model-1", CursorOverheadSample::V2(&targeted_mode))
            .max(TREE_REPAIR_PAGE_HEADER_OVERHEAD);
    let full_overhead =
        page_envelope_overhead("model-1", CursorOverheadSample::V2(&RepairStreamMode::Full))
            .max(TREE_REPAIR_PAGE_HEADER_OVERHEAD);
    assert!(targeted_overhead > full_overhead + 1024);

    let targeted_ceiling = TREE_REPAIR_PAGE_HARD_CEILING - targeted_overhead;
    let full_ceiling = TREE_REPAIR_PAGE_HARD_CEILING - full_overhead;
    let target_entry_size = targeted_ceiling + 512;
    assert!(target_entry_size < full_ceiling);

    let probe = string_entry("", &[("http://p0", 1)]);
    let base_size = repair_entry_size(&probe);
    let borderline = string_entry(
        &"a".repeat(target_entry_size - base_size),
        &[("http://p0", 1)],
    );
    let actual_size = repair_entry_size(&borderline);
    assert!(actual_size > targeted_ceiling && actual_size <= full_ceiling);

    let tree = empty_handle();
    tree.streams.insert(
        ("model-1".into(), TreeKind::String),
        vec![
            borderline.clone(),
            string_entry("tail-entry", &[("http://p0", 1)]),
        ],
    );
    let mesh = MeshKV::new("router-0".into());
    let adapter = adapter_over(&mesh, tree, empty_peers());

    let req = TreeRepairRequest {
        session_id: Uuid::now_v7(),
        requester_peer_id: "router-1".into(),
        target_peer_id: "router-0".into(),
        model_id: "model-1".into(),
        tree_kind: TreeKind::String,
        cursor: Some(encode_v2_cursor(0, &targeted_mode)),
        reason: RepairReason::UnknownHash(1),
    };
    let pager = adapter
        .open_pager_for_request(&req, TREE_REPAIR_WINDOW_MAX_BYTES, &|| true)
        .expect("valid targeted request opens pager");
    let pages: Vec<TreeRepairPage> = pager.collect();
    assert_eq!(
        pages.len(),
        2,
        "borderline fallback entry and tail must ship as 2 pages"
    );
    assert_eq!(pages[0].entries.len(), 1);
    assert_eq!(pages[0].entries[0], borderline);
    assert_eq!(
        parse_cursor(pages[0].next_cursor.as_deref()),
        ParsedCursor::V2 {
            offset: 1,
            mode: RepairStreamMode::Full,
        },
        "continuation cursor must switch to Full mode"
    );
    assert!(
        bincode::serialized_size(&pages[0]).unwrap() as usize <= TREE_REPAIR_PAGE_HARD_CEILING,
        "serialized page with Full cursor must stay under wire ceiling"
    );
    assert_eq!(pages[1].entries.len(), 1);
    assert!(pages[1].is_last);
    assert!(pages[1].next_cursor.is_none());
}

#[tokio::test]
async fn overflow_sweep_respects_policy_generation_and_interleaves_under_steady_arrivals() {
    let mut pending = PendingRepair::default();
    let alive: Vec<String> = (0..=MAX_PENDING_REPAIR_PEERS)
        .map(|i| format!("router-{i}"))
        .collect();
    for peer in &alive {
        pending.push(&[1], false, Some(peer));
    }
    // Peer router-0 completed a valid full sync for generation 1.
    pending.record_full_sync_completed("router-0", 1);

    // Steady arrivals keep `by_peer` non-empty on every dispatch; overflow
    // sweep must still run within MAX_PENDING_REPAIR_PEERS dispatches, and
    // because policy generation changed to 2, router-0 must NOT be skipped.
    let mut swept_router_0 = false;
    let mut saw_sweep_before_drain = false;
    for step in 0..=(MAX_PENDING_REPAIR_PEERS * 2) {
        let (peer, work) = pending
            .pop_next(&alive, Some(2))
            .expect("work remains under steady arrivals");
        if work == PendingPeerWork::FullSync {
            if !pending.by_peer.is_empty() {
                saw_sweep_before_drain = true;
            }
            if peer.as_deref() == Some("router-0") {
                swept_router_0 = true;
            }
        }
        // Re-enqueue a fresh miss so `by_peer` never drains.
        let origin = format!("router-{}", step % MAX_PENDING_REPAIR_PEERS);
        pending.push(&[(step as u64) + 100], false, Some(&origin));
    }
    assert!(
        saw_sweep_before_drain,
        "overflow sweep must interleave after bounded ordinary dispatches even if by_peer never drains"
    );
    assert!(
        swept_router_0,
        "coverage recorded for generation 1 must not exclude router-0 under generation 2"
    );
}

#[tokio::test]
async fn overflow_sweep_reconciles_membership_churn_and_rescans_returning_producer_on_drain() {
    let mut pending = PendingRepair::default();
    let initial_alive: Vec<String> = (0..=MAX_PENDING_REPAIR_PEERS)
        .map(|i| format!("router-{i}"))
        .collect();
    for peer in &initial_alive {
        pending.push(&[1], false, Some(peer));
    }

    // Suppose router-64 (the 65th producer) is temporarily absent when the
    // first forced sweep fires, and two other peers are replaced by new peers.
    let mut churned_alive: Vec<String> = (0..MAX_PENDING_REPAIR_PEERS)
        .map(|i| format!("router-{i}"))
        .collect();
    churned_alive[0] = "router-new-a".into();
    churned_alive[1] = "router-new-b".into();

    // Drive MAX_PENDING_REPAIR_PEERS ordinary dispatches while keeping `by_peer`
    // non-empty so an early forced sweep fires against `churned_alive`.
    for step in 0..=MAX_PENDING_REPAIR_PEERS {
        let _ = pending.pop_next(&churned_alive, Some(1));
        if step < MAX_PENDING_REPAIR_PEERS {
            let origin = format!("router-{}", (step % (MAX_PENDING_REPAIR_PEERS - 2)) + 2);
            pending.push(&[(step as u64) + 10], false, Some(&origin));
        }
    }
    assert!(
        pending.overflow_sweep.len() <= churned_alive.len(),
        "overflow_sweep must stay bounded by current alive peer count"
    );
    assert!(
        !pending
            .overflow_sweep
            .iter()
            .any(|p| p == "router-0" || p == "router-1"),
        "departed peer IDs must be pruned from overflow_sweep"
    );
    assert!(
        pending.overflow_rescan_on_drain,
        "early forced sweep while by_peer is non-empty must schedule a drain rescan"
    );

    // Now router-64 returns before `by_peer` drains; draining the queue must
    // rescan membership and sweep router-64.
    let mut recovered_alive = churned_alive;
    recovered_alive.push("router-64".into());
    let mut swept_64 = false;
    while let Some((peer, work)) = pending.pop_next(&recovered_alive, Some(1)) {
        if work == PendingPeerWork::FullSync && peer.as_deref() == Some("router-64") {
            swept_64 = true;
        }
    }
    assert!(
        swept_64,
        "65th producer returning after early forced sweep must still be swept on drain"
    );
}
