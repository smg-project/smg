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

#[derive(Debug, Default)]
struct MockTreeHandle {
    known: DashMap<(String, TreeKind, u64), ()>,
    applied: parking_lot::Mutex<Vec<(String, TreeKind, u64, String)>>,
    cleared: parking_lot::Mutex<Vec<(Option<String>, String, std::thread::ThreadId)>>,
    streams: DashMap<(String, TreeKind), Vec<RepairEntry>>,
    applied_pages: parking_lot::Mutex<Vec<TreeRepairPage>>,
}

impl MockTreeHandle {
    fn mark_known(&self, model_id: &str, tree_kind: TreeKind, node_hash: u64) {
        self.known
            .insert((model_id.to_string(), tree_kind, node_hash), ());
    }

    fn applied_calls(&self) -> Vec<(String, TreeKind, u64, String)> {
        self.applied.lock().clone()
    }

    fn cleared_calls(&self) -> Vec<(Option<String>, String, std::thread::ThreadId)> {
        self.cleared.lock().clone()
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

    fn clear_worker(&self, model_id: Option<&str>, worker_url: &str) {
        self.cleared.lock().push((
            model_id.map(str::to_string),
            worker_url.to_string(),
            std::thread::current().id(),
        ));
    }
}

fn empty_handle() -> Arc<MockTreeHandle> {
    Arc::new(MockTreeHandle::default())
}

#[derive(Debug, Default)]
struct MockPeerList {
    peers: parking_lot::Mutex<Vec<String>>,
}

impl MockPeerList {
    fn with(peers: &[&str]) -> Arc<Self> {
        Arc::new(Self {
            peers: parking_lot::Mutex::new(peers.iter().map(|s| (*s).into()).collect()),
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

    let mut by_key: std::collections::HashMap<String, Vec<TreeDelta>> =
        std::collections::HashMap::new();
    for (key, bytes) in entries {
        let batch: Vec<TreeDelta> = bincode::deserialize(&bytes).unwrap();
        by_key.insert(key, batch);
    }
    assert_eq!(by_key.get("td:model-1").unwrap().len(), 2);
    assert_eq!(by_key.get("td:model-2").unwrap().len(), 1);

    assert!(adapter.pending_deltas.is_empty());
}

#[tokio::test]
async fn drain_skips_empty_model_buffers() {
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
    let mesh = MeshKV::new("node-a".into());
    let adapter = adapter_with_empty_handle(&mesh);
    adapter.start();

    adapter.on_local_insert("model-1", delta(10, "http://w1"));
    adapter.on_local_insert("model-2", delta(20, "http://w2"));

    let round = mesh.collect_round_batch();
    let keys: std::collections::HashSet<String> =
        round.drain_entries.iter().map(|(k, _)| k.clone()).collect();
    assert!(keys.contains("td:model-1"));
    assert!(keys.contains("td:model-2"));
}

#[tokio::test]
async fn drain_closure_uses_weak_reference() {
    let mesh = MeshKV::new("node-a".into());
    let adapter = adapter_with_empty_handle(&mesh);
    adapter.start();

    let weak = Arc::downgrade(&adapter);
    drop(adapter);
    assert!(
        weak.upgrade().is_none(),
        "drain closure must not strongly hold the adapter",
    );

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

    // The tree gets the address whole, as the key its tenants are held under; only logs mask it.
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
    let mesh = MeshKV::new("node-a".into());
    let adapter = adapter_with_empty_handle(&mesh);

    adapter.handle_incoming_batch("model-1", &[Bytes::from_static(b"not-bincode")]);
}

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

    assert!(adapter
        .outstanding_repairs
        .contains_key(&("model-1".to_string(), TreeKind::String)),);
}

#[tokio::test]
async fn coalesces_duplicate_repair_for_same_model_kind() {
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
    // An entry above REPAIR_ENTRY_HARD_CEILING is dropped, because the mesh chunking layer would
    // split the page across wire frames and `tree:page:*` must not take that path.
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
    let surviving: Vec<RepairEntry> = pages.iter().flat_map(|p| p.entries.clone()).collect();
    assert_eq!(surviving, vec![small], "huge entry dropped, small survives");
    assert!(pages.last().unwrap().is_last);
}

#[tokio::test]
async fn paging_pages_never_exceed_wire_ceiling() {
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
    let big_path: String = "a".repeat(1024);
    let entries: Vec<RepairEntry> = (0..12)
        .map(|i| RepairEntry::String {
            path: format!("{big_path}-{i}"),
            tenants: vec![(Arc::from("worker-1"), i as u64)],
        })
        .collect();
    let total = entries.len();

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

    let total_entries: usize = pages.iter().map(|p| p.entries.len()).sum();
    assert_eq!(total_entries, total);
    for (i, p) in pages.iter().enumerate() {
        let is_last = i == pages.len() - 1;
        assert_eq!(p.is_last, is_last, "page {i} is_last");
        assert_eq!(p.next_cursor.is_none(), is_last, "page {i} cursor parity");
        assert_eq!(p.page_index, i as u32, "page index sequential");
        if !is_last {
            assert!(!p.entries.is_empty(), "non-last page must be non-empty");
        }
    }

    for p in &pages {
        let size = bincode::serialized_size(p).unwrap() as usize;
        assert!(
            size <= 4 * 1024 + TREE_REPAIR_PAGE_HEADER_OVERHEAD,
            "page size {size} exceeds cap + header budget",
        );
    }
}

#[tokio::test]
async fn paging_oversized_single_entry_still_emits_one_per_page() {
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

    let mut all_entries: Vec<RepairEntry> = Vec::new();
    for (_, _, payload) in &publishes {
        let page: TreeRepairPage = bincode::deserialize(payload).unwrap();
        all_entries.extend(page.entries);
    }
    assert_eq!(all_entries.len(), 2);
}

#[tokio::test]
async fn responder_emits_empty_ack_for_unknown_model() {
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
    // Gives a responder spawned by mistake a chance to publish before the empty drain below.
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

    let calls = applied_pages(&tree);
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].session_id, session);
    assert_eq!(calls[0].page_index, 0);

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

    adapter.scan_for_retries(Instant::now(), Duration::from_secs(5), 3);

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

    let calls = applied_pages(&tree);
    assert_eq!(calls.len(), 1);
}

#[derive(Debug, Default)]
struct WalkGate {
    started: AtomicUsize,
    waiting: AtomicUsize,
    ended: AtomicUsize,
    let_go: parking_lot::Mutex<usize>,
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

    fn let_go_next(&self) {
        *self.let_go.lock() += 1;
        self.wake.notify_all();
    }

    fn let_go_all(&self) {
        *self.let_go.lock() = usize::MAX;
        self.wake.notify_all();
    }
}

struct LetGoOnDrop(Arc<WalkGate>);

impl Drop for LetGoOnDrop {
    fn drop(&mut self) {
        self.0.let_go_all();
    }
}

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

    let reads = AtomicUsize::new(0);
    let first_read_only = || reads.fetch_add(1, Ordering::SeqCst) == 0;
    adapter.respond_to_repair_request(resume(), first_read_only);
    assert!(
        pulled.load(Ordering::SeqCst) <= 2,
        "a walk replaced inside its skip pulls at most a page budget of entries"
    );
    assert!(drain_page_publishes(&mesh).is_empty());
}

fn clear_namespace(mesh: &MeshKV) -> Arc<CrdtNamespace> {
    mesh.configure_crdt_prefix(TREE_CLEAR_PREFIX, MergeStrategy::EpochMaxWins)
}

fn adapter_with_clears(
    mesh: &MeshKV,
    name: &str,
    tree: Arc<dyn TreeHandle>,
) -> (Arc<TreeSyncAdapter>, Arc<CrdtNamespace>) {
    let clear_ns = clear_namespace(mesh);
    let adapter = TreeSyncAdapter::new(
        td_namespace(mesh),
        req_namespace(mesh),
        page_namespace(mesh),
        tree,
        empty_peers(),
        name.into(),
    )
    .with_clear_namespace(clear_ns.clone());
    (adapter, clear_ns)
}

fn origin_key(node_name: &str, model: Option<&str>, worker: &str) -> String {
    let origin = kv_index::hash_node_path(node_name);
    match model {
        None => format!("{TREE_CLEAR_PREFIX}w:{origin:016x}:{worker}"),
        Some(m) => format!("{TREE_CLEAR_PREFIX}m:{origin:016x}:{m}{POOL_MODEL_SEPARATOR}{worker}"),
    }
}

#[tokio::test]
async fn remote_clear_runs_on_spawn_blocking_supports_pool_models_and_skips_local_echo() {
    let runtime_tid = std::thread::current().id();
    let mesh = MeshKV::new("node-a".into());
    let tree = Arc::new(MockTreeHandle::default());
    let (adapter, clear_ns) = adapter_with_clears(&mesh, "node-a", tree.clone());
    adapter.start();
    adapter.note_tree_update();

    let local_epoch = adapter.on_local_clear(None, "http://w1");
    assert!(local_epoch > 0);
    tokio::time::sleep(Duration::from_millis(30)).await;
    assert!(
        tree.cleared_calls().is_empty(),
        "local put echo must not re-purge"
    );

    let higher = local_epoch + (1 << 16);
    clear_ns.put(
        &origin_key("node-b", None, "http://w1"),
        encode_epoch_count(higher, 0).to_vec(),
    );
    clear_ns.put(
        &origin_key("node-b", Some("pool-a\x1fllama-3"), "http://w2"),
        encode_epoch_count(higher, 0).to_vec(),
    );
    assert_eq!(count_within(|| tree.cleared_calls().len(), 2).await, 2);

    let calls = tree.cleared_calls();
    for (_, _, tid) in &calls {
        assert_ne!(
            *tid, runtime_tid,
            "remote clear purge must run on spawn_blocking, not the Tokio worker"
        );
    }
    assert!(calls
        .iter()
        .any(|(m, w, _)| m.is_none() && w == "http://w1"));
    assert!(calls
        .iter()
        .any(|(m, w, _)| { m.as_deref() == Some("pool-a\x1fllama-3") && w == "http://w2" }));

    clear_ns.put(
        &origin_key("node-c", None, "http://w1"),
        encode_epoch_count(local_epoch, 0).to_vec(),
    );
    clear_ns.put(
        &format!("{TREE_CLEAR_PREFIX}bad-key"),
        encode_epoch_count(higher + (1 << 16), 0).to_vec(),
    );
    tokio::time::sleep(Duration::from_millis(30)).await;
    assert_eq!(tree.cleared_calls().len(), 2);
}

#[tokio::test]
async fn simultaneous_cross_gateway_hlc_clears_converge_and_purge_loser() {
    let mesh_a = MeshKV::new("node-a".into());
    let mesh_b = MeshKV::new("node-b".into());
    let tree_a = Arc::new(MockTreeHandle::default());
    let tree_b = Arc::new(MockTreeHandle::default());
    let (adapter_a, _ns_a) = adapter_with_clears(&mesh_a, "node-a", tree_a.clone());
    let (adapter_b, _ns_b) = adapter_with_clears(&mesh_b, "node-b", tree_b.clone());
    adapter_a.start();
    adapter_b.start();
    adapter_a.note_tree_update();
    adapter_b.note_tree_update();

    let ep_a = adapter_a.on_local_clear(None, "http://w1");
    let ep_b = adapter_b.on_local_clear(None, "http://w1");
    assert_ne!(
        ep_a, ep_b,
        "distinct gateways must emit distinct HLC epochs"
    );

    let ops_a = mesh_a.collect_round_batch().crdt_ops;
    let ops_b = mesh_b.collect_round_batch().crdt_ops;
    mesh_a.merge_crdt_log(&ops_b);
    mesh_b.merge_crdt_log(&ops_a);

    let winner = ep_a.max(ep_b);
    let loser_tree = if ep_a < ep_b { &tree_a } else { &tree_b };
    let winner_tree = if ep_a < ep_b { &tree_b } else { &tree_a };
    assert_eq!(
        count_within(|| loser_tree.cleared_calls().len(), 1).await,
        1
    );
    tokio::time::sleep(Duration::from_millis(30)).await;
    assert!(winner_tree.cleared_calls().is_empty());
    assert_eq!(adapter_a.epochs.lookup(None, "http://w1", false), winner);
    assert_eq!(adapter_b.epochs.lookup(None, "http://w1", false), winner);
}

#[tokio::test]
async fn restarted_adapter_reconciles_existing_clear_watermarks_on_start() {
    let mesh = MeshKV::new("node-restarted".into());
    let tree = Arc::new(MockTreeHandle::default());
    let (adapter, clear_ns) = adapter_with_clears(&mesh, "node-restarted", tree.clone());

    let fresh = ((unix_now_ms() + 1_000) << 16) | 0x0043;
    clear_ns.put(
        &origin_key("node-peer", None, "http://w1"),
        encode_epoch_count(fresh, 0).to_vec(),
    );
    adapter.note_tree_update();
    adapter.start();
    assert_eq!(count_within(|| tree.cleared_calls().len(), 1).await, 1);
    assert_eq!(adapter.epochs.lookup(None, "http://w1", false), fresh);
}

#[tokio::test]
async fn clear_subscription_uses_weak_reference() {
    let mesh = MeshKV::new("node-a".into());
    let (adapter, _ns) = adapter_with_clears(&mesh, "node-a", empty_handle());
    adapter.start();

    let ep = adapter.on_local_clear(None, "http://w1");
    assert_eq!(adapter.epochs.lookup(None, "http://w1", false), ep);

    let weak = Arc::downgrade(&adapter);
    drop(adapter);
    assert!(weak.upgrade().is_none());
}

#[tokio::test]
#[should_panic]
async fn with_clear_namespace_rejects_wrong_merge_strategy() {
    let mesh = MeshKV::new("node-a".into());
    let bad_ns = mesh.configure_crdt_prefix(TREE_CLEAR_PREFIX, MergeStrategy::LastWriterWins);
    let _ = adapter_with_empty_handle(&mesh).with_clear_namespace(bad_ns);
}

#[tokio::test]
async fn historical_watermark_seeds_without_purging_live_entries() {
    let mesh = MeshKV::new("node-restarted".into());
    let tree = Arc::new(MockTreeHandle::default());
    let (adapter, clear_ns) = adapter_with_clears(&mesh, "node-restarted", tree.clone());
    let historical = (1_000_000u64 << 16) | 1;
    clear_ns.put(
        &origin_key("node-peer", None, "http://w1"),
        encode_epoch_count(historical, 0).to_vec(),
    );
    adapter.start();
    assert_eq!(
        count_within(
            || usize::from(adapter.epochs.lookup(None, "http://w1", false) == historical),
            1
        )
        .await,
        1
    );
    assert!(
        tree.cleared_calls().is_empty(),
        "pre-update startup watermark must seed epochs without purging live trees"
    );
}

#[tokio::test]
async fn delayed_delta_and_repair_page_cannot_resurrect_cleared_worker() {
    let mesh = MeshKV::new("node-a".into());
    let tree = Arc::new(MockTreeHandle::default());
    tree.mark_known("model-1", TreeKind::String, 42);
    let (adapter, _ns) = adapter_with_clears(&mesh, "node-a", tree.clone());
    let clear_ep = adapter.on_local_clear(None, "http://w1");
    assert!(clear_ep > 0);

    let stale_delta = vec![TreeDelta {
        tree_kind: TreeKind::String,
        node_hash: 42,
        worker_url: "http://w1".into(),
        epoch: 0,
    }];
    adapter.handle_incoming_batch(
        "model-1",
        &[Bytes::from(bincode::serialize(&stale_delta).unwrap())],
    );
    assert!(
        tree.applied_calls().is_empty(),
        "stale pre-clear delta must be rejected after clear"
    );

    let session = Uuid::now_v7();
    seed_outstanding(&adapter, "model-1", TreeKind::String, session, "node-b");
    let stale_page = make_page(
        session,
        "model-1",
        TreeKind::String,
        0,
        vec![string_entry("purged", &[("http://w1", 42)])],
        None,
        true,
    );
    adapter.handle_incoming_repair_page(&[page_bytes(&stale_page)]);
    assert!(
        applied_pages(&tree).is_empty(),
        "stale pre-clear repair entry must be rejected after clear"
    );

    let fresh_delta = vec![TreeDelta {
        tree_kind: TreeKind::String,
        node_hash: 42,
        worker_url: "http://w1".into(),
        epoch: clear_ep,
    }];
    adapter.handle_incoming_batch(
        "model-1",
        &[Bytes::from(bincode::serialize(&fresh_delta).unwrap())],
    );
    assert_eq!(tree.applied_calls().len(), 1);

    let session2 = Uuid::now_v7();
    seed_outstanding(&adapter, "model-1", TreeKind::String, session2, "node-b");
    let fresh_page = make_page(
        session2,
        "model-1",
        TreeKind::String,
        0,
        vec![string_entry("post-clear", &[("http://w1", clear_ep)])],
        None,
        true,
    );
    adapter.handle_incoming_repair_page(&[page_bytes(&fresh_page)]);
    assert_eq!(applied_pages(&tree).len(), 1);
}

#[tokio::test]
async fn local_clear_advances_above_unapplied_stored_crdt_watermark() {
    let mesh = MeshKV::new("node-a".into());
    let (adapter, clear_ns) = adapter_with_clears(&mesh, "node-a", empty_handle());
    let future = ((unix_now_ms() + 60_000) << 16) | 0x1235;
    clear_ns.put(
        &origin_key("node-fast", None, "http://w1"),
        encode_epoch_count(future, 0).to_vec(),
    );
    let ep_model = adapter.on_local_clear(Some("llama-3"), "http://w1");
    assert!(
        ep_model > future,
        "model-scoped clear {ep_model} must advance above stored worker-wide watermark {future}"
    );
    let ep_worker = adapter.on_local_clear(None, "http://w1");
    assert!(
        ep_worker > ep_model,
        "whole-worker clear {ep_worker} must advance above {ep_model}"
    );
}

#[tokio::test]
async fn simultaneous_clears_after_shared_future_watermark_stay_distinct() {
    let mesh_a = MeshKV::new("node-a".into());
    let mesh_b = MeshKV::new("node-b".into());
    let tree_a = Arc::new(MockTreeHandle::default());
    let tree_b = Arc::new(MockTreeHandle::default());
    let (adapter_a, _ns_a) = adapter_with_clears(&mesh_a, "node-a", tree_a.clone());
    let (adapter_b, _ns_b) = adapter_with_clears(&mesh_b, "node-b", tree_b.clone());
    adapter_a.start();
    adapter_b.start();
    adapter_a.note_tree_update();
    adapter_b.note_tree_update();

    let shared_future = ((unix_now_ms() + 60_000) << 16) | 0x0001;
    adapter_a
        .epochs
        .advance_remote(None, "http://w1", shared_future, None);
    adapter_b
        .epochs
        .advance_remote(None, "http://w1", shared_future, None);

    let ep_a = adapter_a.on_local_clear(None, "http://w1");
    let ep_b = adapter_b.on_local_clear(None, "http://w1");
    assert!(ep_a > shared_future && ep_b > shared_future);
    assert_ne!(
        ep_a, ep_b,
        "logical increments above a shared future watermark must keep distinct node tie-breakers"
    );

    let ops_a = mesh_a.collect_round_batch().crdt_ops;
    let ops_b = mesh_b.collect_round_batch().crdt_ops;
    mesh_a.merge_crdt_log(&ops_b);
    mesh_b.merge_crdt_log(&ops_a);
    let winner = ep_a.max(ep_b);
    let loser_tree = if ep_a < ep_b { &tree_a } else { &tree_b };
    assert_eq!(
        count_within(|| loser_tree.cleared_calls().len(), 1).await,
        1
    );
    assert_eq!(adapter_a.epochs.lookup(None, "http://w1", false), winner);
    assert_eq!(adapter_b.epochs.lookup(None, "http://w1", false), winner);
}

#[tokio::test]
async fn distinct_origins_publish_disjoint_clear_keys_for_three_peer_relay() {
    let mesh_a = MeshKV::new("node-a".into());
    let mesh_b = MeshKV::new("node-b".into());
    let mesh_c = MeshKV::new("node-c".into());
    let tree_c = Arc::new(MockTreeHandle::default());
    let (adapter_a, _ns_a) = adapter_with_clears(&mesh_a, "node-a", empty_handle());
    let (adapter_b, ns_b) = adapter_with_clears(&mesh_b, "node-b", empty_handle());
    let (adapter_c, _ns_c) = adapter_with_clears(&mesh_c, "node-c", tree_c.clone());
    adapter_c.start();
    adapter_c.note_tree_update();

    for i in 0..20 {
        let _ = adapter_a.on_local_clear(None, &format!("http://warmup-{i}"));
    }
    let ep_a = adapter_a.on_local_clear(None, "http://w1");
    let ops_a = mesh_a.collect_round_batch().crdt_ops;
    mesh_c.merge_crdt_log(&ops_a);
    assert_eq!(count_within(|| tree_c.cleared_calls().len(), 21).await, 21);
    let acked_by_c: std::collections::HashMap<String, _> = ops_a
        .operations()
        .iter()
        .map(|op| (op.key().to_string(), (op.timestamp(), op.replica_id())))
        .collect();

    adapter_b
        .epochs
        .advance_remote(None, "http://w1", ep_a, None);
    let ep_b = adapter_b.on_local_clear(None, "http://w1");
    assert!(ep_b > ep_a);
    let key_b = ns_b.keys("")[0].clone();
    mesh_a.merge_crdt_log(&mesh_b.collect_round_batch().crdt_ops);

    let relayed_ops = mesh_a.collect_round_batch().crdt_ops;
    let allowed: Vec<_> = relayed_ops
        .operations()
        .iter()
        .filter(|op| {
            acked_by_c
                .get(op.key())
                .is_none_or(|&acked| (op.timestamp(), op.replica_id()) > acked)
        })
        .cloned()
        .collect();
    assert!(
        allowed.iter().any(|op| op.key() == key_b),
        "A->C watermark for A's key must still relay B's per-origin key"
    );
    let mut log_to_c = smg_mesh::OperationLog::new();
    for op in allowed {
        log_to_c.append(op);
    }
    mesh_c.merge_crdt_log(&log_to_c);
    assert_eq!(count_within(|| tree_c.cleared_calls().len(), 22).await, 22);
    assert_eq!(adapter_c.epochs.lookup(None, "http://w1", false), ep_b);
}

#[tokio::test]
async fn host_local_ipc_worker_clear_is_never_published_or_applied_remotely() {
    let mesh = MeshKV::new("node-a".into());
    let tree = Arc::new(MockTreeHandle::default());
    let (adapter, clear_ns) = adapter_with_clears(&mesh, "node-a", tree.clone());
    adapter.start();
    adapter.note_tree_update();
    let _ = adapter.on_local_clear(None, "ipc:///tmp/engine.sock");
    let _ = adapter.on_local_clear(None, "tcp://127.0.0.1:5555");
    let _ = adapter.on_local_clear(None, "inproc://local");
    assert!(
        clear_ns.keys("").is_empty(),
        "host-local IPC/ZMQ worker clears must not be published to tree:clear:"
    );
    let fresh = ((unix_now_ms() + 1_000) << 16) | 0x0007;
    clear_ns.put(
        &origin_key("node-b", None, "ipc:///tmp/engine.sock"),
        encode_epoch_count(fresh, 0).to_vec(),
    );
    tokio::time::sleep(Duration::from_millis(30)).await;
    assert!(
        tree.cleared_calls().is_empty(),
        "inbound host-local IPC worker clear must be rejected"
    );
}

#[tokio::test]
async fn unpublishable_url_still_runs_local_purge_closure() {
    let mesh = MeshKV::new("node-a".into());
    let (adapter, clear_ns) = adapter_with_clears(&mesh, "node-a", empty_handle());
    let mut purges = 0usize;
    let _ = adapter.clear_local_batch(None, &[""], || purges += 1);
    assert_eq!(purges, 1);
    assert!(clear_ns.keys("").is_empty());

    let mut batch_purges = 0usize;
    let updates = adapter.clear_local_batch(
        Some("llama-3"),
        &["http://w1", "http://w2", "http://w3"],
        || batch_purges += 1,
    );
    assert_eq!(batch_purges, 1, "batch removal must invoke purge once");
    assert_eq!(updates.len(), 3);
}

#[tokio::test]
async fn clock_behind_peer_flush_after_tree_update_still_purges() {
    let mesh = MeshKV::new("node-a".into());
    let tree = Arc::new(MockTreeHandle::default());
    let (adapter, clear_ns) = adapter_with_clears(&mesh, "node-a", tree.clone());
    adapter.start();

    adapter.on_local_insert("model-1", delta(42, "http://w1"));
    let ten_secs_behind = ((unix_now_ms().saturating_sub(10_000)) << 16) | 0x0007;
    clear_ns.put(
        &origin_key("node-behind", None, "http://w1"),
        encode_epoch_count(ten_secs_behind, 0).to_vec(),
    );
    assert_eq!(
        count_within(|| tree.cleared_calls().len(), 1).await,
        1,
        "live flush from a clock-behind peer must purge after tree updates have started"
    );
}

#[tokio::test]
async fn ahead_of_watermark_delta_and_repair_survive_subsequent_clear() {
    let mesh = MeshKV::new("node-a".into());
    let tree = Arc::new(MockTreeHandle::default());
    tree.mark_known("model-1", TreeKind::String, 42);
    let (adapter, clear_ns) = adapter_with_clears(&mesh, "node-a", tree.clone());
    adapter.start();

    adapter.on_local_insert("model-1", delta(42, "http://w1"));
    let clear_ep = ((unix_now_ms() + 1_000) << 16) | 0x0013;
    let fresh_delta = vec![TreeDelta {
        tree_kind: TreeKind::String,
        node_hash: 42,
        worker_url: "http://w1".into(),
        epoch: clear_ep,
    }];
    adapter.handle_incoming_batch(
        "model-1",
        &[Bytes::from(bincode::serialize(&fresh_delta).unwrap())],
    );
    assert_eq!(
        tree.cleared_calls().len(),
        1,
        "ahead-of-watermark delta must trigger the clear before applying the fresh insert"
    );
    assert_eq!(tree.applied_calls().len(), 1);

    clear_ns.put(
        &origin_key("node-peer", None, "http://w1"),
        encode_epoch_count(clear_ep, 0).to_vec(),
    );
    tokio::time::sleep(Duration::from_millis(40)).await;
    assert_eq!(
        tree.cleared_calls().len(),
        1,
        "subsequent CRDT clear at the same epoch must not erase the fresh insert"
    );

    let clear_ep2 = clear_ep + (1 << 16);
    let session = Uuid::now_v7();
    seed_outstanding(&adapter, "model-1", TreeKind::String, session, "node-b");
    let ahead_page = make_page(
        session,
        "model-1",
        TreeKind::String,
        0,
        vec![string_entry("post-clear-2", &[("http://w1", clear_ep2)])],
        None,
        true,
    );
    adapter.handle_incoming_repair_page(&[page_bytes(&ahead_page)]);
    assert_eq!(tree.cleared_calls().len(), 2);
    assert_eq!(applied_pages(&tree).len(), 1);

    clear_ns.put(
        &origin_key("node-peer", None, "http://w1"),
        encode_epoch_count(clear_ep2, 0).to_vec(),
    );
    tokio::time::sleep(Duration::from_millis(40)).await;
    assert_eq!(
        tree.cleared_calls().len(),
        2,
        "subsequent CRDT clear after ahead-of-watermark repair must not erase the fresh page"
    );
}

#[tokio::test]
async fn same_name_restarted_writer_uses_fresh_incarnation_key() {
    let mesh_old = MeshKV::new("node-a".into());
    let mesh_relay = MeshKV::new("node-relay".into());
    let mesh_c = MeshKV::new("node-c".into());
    let tree_c = Arc::new(MockTreeHandle::default());
    let (adapter_old, ns_old) = adapter_with_clears(&mesh_old, "node-a", empty_handle());
    let (_adapter_relay, _ns_relay) =
        adapter_with_clears(&mesh_relay, "node-relay", empty_handle());
    let (adapter_c, _ns_c) = adapter_with_clears(&mesh_c, "node-c", tree_c.clone());
    adapter_c.start();
    adapter_c.note_tree_update();

    for i in 0..20 {
        let _ = adapter_old.on_local_clear(None, &format!("http://warmup-{i}"));
    }
    let ep_old = adapter_old.on_local_clear(None, "http://w1");
    let ops_old = mesh_old.collect_round_batch().crdt_ops;
    mesh_relay.merge_crdt_log(&ops_old);
    let relay_ops_1 = mesh_relay.collect_round_batch().crdt_ops;
    mesh_c.merge_crdt_log(&relay_ops_1);
    assert_eq!(count_within(|| tree_c.cleared_calls().len(), 21).await, 21);
    let acked_by_c: std::collections::HashMap<String, _> = relay_ops_1
        .operations()
        .iter()
        .map(|op| (op.key().to_string(), (op.timestamp(), op.replica_id())))
        .collect();

    let mesh_restarted = MeshKV::new("node-a".into());
    let (adapter_restarted, ns_restarted) =
        adapter_with_clears(&mesh_restarted, "node-a", empty_handle());
    adapter_restarted
        .epochs
        .advance_remote(None, "http://w1", ep_old, None);
    let ep_new = adapter_restarted.on_local_clear(None, "http://w1");
    assert!(ep_new > ep_old);
    let key_new = ns_restarted.keys("")[0].clone();
    assert!(!ns_old.keys("").contains(&key_new));

    mesh_relay.merge_crdt_log(&mesh_restarted.collect_round_batch().crdt_ops);
    let relay_ops_2 = mesh_relay.collect_round_batch().crdt_ops;
    let allowed: Vec<_> = relay_ops_2
        .operations()
        .iter()
        .filter(|op| {
            acked_by_c
                .get(op.key())
                .is_none_or(|&acked| (op.timestamp(), op.replica_id()) > acked)
        })
        .cloned()
        .collect();
    assert!(
        allowed.iter().any(|op| op.key() == key_new),
        "restarted writer's incarnation key must pass relay send watermark at low Lamport clock"
    );
    let mut log_to_c = smg_mesh::OperationLog::new();
    for op in allowed {
        log_to_c.append(op);
    }
    mesh_c.merge_crdt_log(&log_to_c);
    assert_eq!(count_within(|| tree_c.cleared_calls().len(), 22).await, 22);
    assert_eq!(adapter_c.epochs.lookup(None, "http://w1", false), ep_new);
}

#[tokio::test]
async fn host_local_ipc_tenants_are_excluded_from_deltas_and_repairs() {
    let mesh = MeshKV::new("node-a".into());
    let tree = Arc::new(MockTreeHandle::default());
    tree.mark_known("model-1", TreeKind::String, 42);
    tree.set_repair_stream(
        "model-1",
        TreeKind::String,
        vec![
            string_entry("local-only", &[("ipc:///tmp/engine.sock", 1)]),
            string_entry("mixed", &[("ipc:///tmp/engine.sock", 1), ("http://w1", 1)]),
        ],
    );
    let (adapter, _ns) = adapter_with_clears(&mesh, "node-a", tree.clone());

    adapter.on_local_insert("model-1", delta(42, "ipc:///tmp/engine.sock"));
    assert_eq!(
        adapter.pending_delta_count_for_test("model-1"),
        0,
        "host-local IPC delta must not be buffered for mesh broadcast"
    );

    let inbound = vec![delta(42, "ipc:///tmp/engine.sock")];
    adapter.handle_incoming_batch(
        "model-1",
        &[Bytes::from(bincode::serialize(&inbound).unwrap())],
    );
    assert!(
        tree.applied_calls().is_empty(),
        "inbound host-local IPC delta must be rejected even with no watermarks"
    );

    let session = Uuid::now_v7();
    seed_outstanding(&adapter, "model-1", TreeKind::String, session, "node-b");
    let page = make_page(
        session,
        "model-1",
        TreeKind::String,
        0,
        vec![string_entry("local", &[("ipc:///tmp/engine.sock", 1)])],
        None,
        true,
    );
    adapter.handle_incoming_repair_page(&[page_bytes(&page)]);
    assert!(
        applied_pages(&tree).is_empty(),
        "inbound host-local IPC repair entry must be stripped even with no watermarks"
    );

    let req = TreeRepairRequest {
        session_id: Uuid::now_v7(),
        model_id: "model-1".into(),
        tree_kind: TreeKind::String,
        requester_peer_id: "node-b".into(),
        target_peer_id: "node-a".into(),
        reason: RepairReason::UnknownHash(42),
        cursor: None,
    };
    adapter.respond_to_repair_request(req, || true);
    let sent = drain_page_publishes(&mesh);
    assert_eq!(sent.len(), 1);
    let out_page: TreeRepairPage = bincode::deserialize(&sent[0].2).unwrap();
    assert_eq!(
        out_page.entries,
        vec![string_entry("mixed", &[("http://w1", 1)])],
        "outgoing repair stream must strip host-local IPC tenants even with no watermarks"
    );
}
