use std::{
    collections::BTreeSet,
    sync::atomic::{AtomicUsize, Ordering},
};

use smg_mesh::{MeshKV, StreamConfig, StreamRouting};

use super::*;
use crate::policies::{CacheAwareConfig, CacheAwarePolicy};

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
    miss_once: parking_lot::Mutex<Option<String>>,
    applied: parking_lot::Mutex<Vec<(String, TreeKind, u64, String)>>,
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
            || self
                .miss_once
                .lock()
                .take_if(|w| w.as_str() == worker_url)
                .is_some()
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
}

fn empty_handle() -> Arc<MockTreeHandle> {
    Arc::new(MockTreeHandle::default())
}

fn real_tree() -> Arc<CacheAwarePolicy> {
    Arc::new(CacheAwarePolicy::with_config(CacheAwareConfig {
        eviction_interval_secs: 0,
        ..Default::default()
    }))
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
    adapter.respond_to_repair_request(request, vec![], || true);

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
    adapter.respond_to_repair_request(request, vec![], || true);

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
        vec![],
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
        vec![],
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
        vec![],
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

// A delivered snapshot isn't evidence that the peer knew the missing paths.
fn advertise(adapter: &TreeSyncAdapter, batch: &[TreeDelta]) {
    adapter.handle_incoming_batch(
        "model-1",
        &[Bytes::from(bincode::serialize(batch).unwrap())],
    );
}

fn only_request(mesh: &MeshKV) -> TreeRepairRequest {
    let sent = drain_repair_publishes(mesh);
    assert_eq!(sent.len(), 1, "expected exactly one repair request");
    let request: TreeRepairRequest = bincode::deserialize(&sent[0].2).unwrap();
    assert_eq!(sent[0].0, request.target_peer_id);
    request
}

fn reply(adapter: &TreeSyncAdapter, request: &TreeRepairRequest, entries: Vec<RepairEntry>) {
    let page = make_page(
        request.session_id,
        &request.model_id,
        request.tree_kind,
        0,
        entries,
        None,
        true,
    );
    adapter.handle_incoming_repair_page(&[page_bytes(&page)]);
}

#[tokio::test]
async fn repair_miss_empty_peer_needs_another_donor_without_a_new_delta() {
    let mesh = MeshKV::new("node-a".into());
    let tree = empty_handle();
    let peers = MockPeerList::with(&["empty"]);
    let adapter = adapter_over(&mesh, tree.clone(), peers.clone());
    advertise(&adapter, &[delta(41, "original")]);
    let first = only_request(&mesh);
    peers.peers.lock().push("producer".into());
    reply(&adapter, &first, vec![]);
    let second = only_request(&mesh);
    assert_ne!(first.session_id, second.session_id);
    assert_eq!(second.target_peer_id, "producer");
    assert_eq!(second.reason, RepairReason::UnknownHash(41));
    assert!(second.cursor.is_none());
    reply(&adapter, &first, vec![]); // stale response cannot finish this attempt
    assert_eq!(applied_pages(&tree).len(), 1);
    tree.mark_known("model-1", TreeKind::String, 41);
    reply(
        &adapter,
        &second,
        vec![string_entry("path", &[("original", 1)])],
    );
    assert_eq!(tree.applied_calls().len(), 1);
    assert!(adapter.outstanding_repairs.is_empty());
    assert!(drain_repair_publishes(&mesh).is_empty());
}

#[tokio::test]
async fn repair_miss_replays_original_workers_on_real_token_tree() {
    let mesh = MeshKV::new("node-a".into());
    let tree = real_tree();
    let adapter = adapter_over(&mesh, tree.clone(), MockPeerList::with(&["node-b"]));
    let tokens = vec![17; 32_768];
    let hash = kv_index::hash_token_path(&tokens);
    let claim = |worker| TreeDelta {
        tree_kind: TreeKind::Token,
        ..delta(hash, worker)
    };
    advertise(&adapter, &[claim("a"), claim("a"), claim("c")]);
    let request = only_request(&mesh);
    reply(&adapter, &request, vec![token_entry(&tokens, &[("b", 1)])]);
    // Inspect the tree without dispatching a request (which would insert).
    let mut stream = tree.open_repair_stream("model-1", TreeKind::Token).unwrap();
    let tenants = stream
        .find_map(|entry| match entry {
            RepairEntry::Token {
                tokens: path,
                tenants,
            } if path == tokens => Some(tenants),
            _ => None,
        })
        .unwrap();
    let mut holders: Vec<_> = tenants.iter().map(|(worker, _)| worker.as_ref()).collect();
    holders.sort_unstable();
    assert_eq!(holders, ["a", "b", "c"]);
    assert!(adapter.outstanding_repairs.is_empty());
    assert!(drain_repair_publishes(&mesh).is_empty());
}

fn holders(tree: &CacheAwarePolicy, kind: TreeKind, hash: u64) -> Vec<String> {
    let tenants = match tree.repair_entry_by_hash("model-1", kind, hash).unwrap() {
        RepairEntry::String { tenants, .. } | RepairEntry::Token { tenants, .. } => tenants,
    };
    let mut workers: Vec<_> = tenants
        .into_iter()
        .map(|(url, _)| url.to_string())
        .collect();
    workers.sort_unstable();
    workers
}

#[tokio::test]
async fn clear_between_miss_and_initial_recheck_cancels_the_insert() {
    #[derive(Debug)]
    struct ClearOnLookup(Arc<CacheAwarePolicy>);
    impl PeerList for ClearOnLookup {
        fn alive_peers(&self) -> Vec<String> {
            self.0.clear_worker_cache("a");
            self.0.apply_repair_page(&make_page(
                Uuid::now_v7(),
                "model-1",
                TreeKind::String,
                0,
                vec![string_entry("path", &[("b", 1)])],
                None,
                true,
            ));
            vec!["node-b".into()]
        }
    }

    let mesh = MeshKV::new("node-a".into());
    let tree = real_tree();
    let adapter = adapter_over(&mesh, tree.clone(), Arc::new(ClearOnLookup(tree.clone())));
    tree.set_mesh_tree_sync(Some(adapter.clone()));
    let hash = kv_index::hash_node_path("path");
    advertise(&adapter, &[delta(hash, "a")]);
    tree.set_mesh_tree_sync(None);
    assert_eq!(holders(&tree, TreeKind::String, hash), ["b"]);
    assert!(drain_repair_publishes(&mesh).is_empty());
}

#[tokio::test]
async fn completion_and_timeout_replay_only_current_worker_claims() {
    let tokens = [17; 256];
    for (kind, hash, entry) in [
        (
            TreeKind::String,
            kv_index::hash_node_path("path"),
            string_entry("path", &[("b", 1)]),
        ),
        (
            TreeKind::Token,
            kv_index::hash_token_path(&tokens),
            token_entry(&tokens, &[("b", 1)]),
        ),
    ] {
        for timeout in [false, true] {
            let mesh = MeshKV::new("node-a".into());
            let tree = real_tree();
            let adapter = adapter_over(&mesh, tree.clone(), MockPeerList::with(&["node-b"]));
            tree.set_mesh_tree_sync(Some(adapter.clone()));
            let claim = |url| TreeDelta {
                tree_kind: kind,
                ..delta(hash, url)
            };
            advertise(&adapter, &["clear", "remove", "live", "fresh"].map(claim));
            reply(&adapter, &only_request(&mesh), vec![]);
            let targeted = expect_targeted(&mesh, &[hash]);
            tree.clear_worker_cache("clear");
            tree.remove_workers_from_model("model-1", &["remove".into()].into());
            tree.remove_workers_from_model("model-2", &["live".into()].into());
            tree.clear_worker_cache("fresh");
            advertise(&adapter, &[claim("fresh")]);

            let page = make_page(
                targeted.session_id,
                "model-1",
                kind,
                0,
                vec![entry.clone()],
                timeout.then_some(1),
                !timeout,
            );
            adapter.handle_incoming_repair_page(&[page_bytes(&page)]);
            if timeout {
                adapter.scan_for_retries(
                    Instant::now() + Duration::from_secs(10),
                    TREE_REPAIR_RETRY_TIMEOUT,
                    3,
                );
            }
            tree.set_mesh_tree_sync(None);
            assert_eq!(
                holders(&tree, kind, hash),
                ["b", "fresh", "live"],
                "{kind:?}, timeout={timeout}"
            );
        }
    }
}

#[tokio::test]
async fn repair_miss_coalesced_hash_waits_for_gap_and_survives_partial_success() {
    let mesh = MeshKV::new("node-a".into());
    let tree = empty_handle();
    let peers = MockPeerList::with(&["node-b"]);
    let adapter = adapter_over(&mesh, tree.clone(), peers.clone());
    advertise(&adapter, &[delta(1, "a"), delta(1, "a"), delta(2, "b")]);
    let first = only_request(&mesh);
    peers.peers.lock().push("node-c".into());
    tree.mark_known("model-1", TreeKind::String, 1);
    let last = make_page(
        first.session_id,
        "model-1",
        TreeKind::String,
        1,
        vec![],
        None,
        true,
    );
    adapter.handle_incoming_repair_page(&[page_bytes(&last)]);
    assert!(tree.applied_calls().is_empty());
    assert!(drain_repair_publishes(&mesh).is_empty());
    let gap = make_page(
        first.session_id,
        "model-1",
        TreeKind::String,
        0,
        vec![string_entry("other", &[("a", 1)])],
        Some(1),
        false,
    );
    adapter.handle_incoming_repair_page(&[page_bytes(&gap)]);
    let second = only_request(&mesh);
    assert_eq!(second.reason, RepairReason::UnknownHash(2));
    tree.mark_known("model-1", TreeKind::String, 2);
    reply(&adapter, &second, vec![]);
    assert_eq!(
        tree.applied_calls().iter().map(|c| c.2).collect::<Vec<_>>(),
        [1, 2]
    );
    assert!(adapter.outstanding_repairs.is_empty());
}

#[tokio::test]
async fn repair_miss_timeout_changes_donor_not_the_goal_or_offset() {
    let mesh = MeshKV::new("node-a".into());
    let tree = empty_handle();
    let peers = MockPeerList::with(&["node-b"]);
    let adapter = adapter_over(&mesh, tree.clone(), peers.clone());
    advertise(&adapter, &[delta(42, "a")]);
    let first = only_request(&mesh);
    let page = make_page(
        first.session_id,
        "model-1",
        TreeKind::String,
        0,
        vec![],
        Some(5),
        false,
    );
    adapter.handle_incoming_repair_page(&[page_bytes(&page)]);
    peers.peers.lock().push("node-c".into());
    adapter.scan_for_retries(
        Instant::now() + Duration::from_secs(10),
        TREE_REPAIR_RETRY_TIMEOUT,
        3,
    );
    let retry = only_request(&mesh);
    assert_eq!(retry.target_peer_id, "node-c");
    assert_eq!(retry.cursor, None, "offsets belong to the previous peer");
    assert_eq!(retry.reason, first.reason);
    tree.mark_known("model-1", TreeKind::String, 42);
    reply(&adapter, &retry, vec![]);
    assert_eq!(tree.applied_calls()[0].3, "a");
    assert!(adapter.outstanding_repairs.is_empty());
}

#[test]
fn targeted_request_preserves_legacy_prefix_and_bounds_the_extension() {
    let ask = make_request(Uuid::now_v7(), "b", "a", "model-1", TreeKind::String, None);
    let legacy = Bytes::from(bincode::serialize(&ask).unwrap());
    assert_eq!(encode_repair_request(&ask, &[]).unwrap(), legacy);
    assert_eq!(
        decode_repair_request(&[legacy]),
        Some((ask.clone(), vec![]))
    );
    let bytes = encode_repair_request(&ask, &[11, 12]).unwrap();
    // The deployed peer uses exactly this deserializer and sends a full tree.
    assert_eq!(
        bincode::deserialize::<TreeRepairRequest>(&bytes).unwrap(),
        ask
    );
    let split = bytes.len() - 3;
    assert_eq!(
        decode_repair_request(&[bytes.slice(..split), bytes.slice(split..)]),
        Some((ask.clone(), vec![11, 12]))
    );
    assert!(decode_repair_request(&[bytes.slice(..split)]).is_none());
    let hashes: Vec<_> = (1..=MAX_PENDING_DELTAS as u64).collect();
    let full = encode_repair_request(&ask, &hashes).unwrap();
    assert_eq!(decode_repair_request(&[full]), Some((ask.clone(), hashes)));
    let over: Vec<_> = (1..=MAX_PENDING_DELTAS as u64 + 1).collect();
    for invalid in [&over[..], &[1, 1], &[2, 1]] {
        let encoded = encode_repair_request(&ask, invalid).unwrap();
        assert!(decode_repair_request(&[encoded]).is_none());
    }
    let mut resumed = ask;
    resumed.cursor = Some(vec![1]);
    let filtered = encode_repair_request(&resumed, &[1]).unwrap();
    assert!(decode_repair_request(&[filtered]).is_none());
}

#[tokio::test]
async fn targeted_reply_sends_only_the_named_long_path() {
    let mesh = MeshKV::new("node-a".into());
    let tree = real_tree();
    let adapter = adapter_over(&mesh, tree.clone(), empty_peers());
    let model = "model-1";
    let kind = TreeKind::Token;
    let entries = (1..=8)
        .map(|i| token_entry(&vec![i; 32_768], &[("w1", 1)]))
        .collect();
    tree.apply_repair_page(&make_page(
        Uuid::now_v7(),
        model,
        kind,
        0,
        entries,
        None,
        true,
    ));
    let ask = || make_request(Uuid::now_v7(), "node-a", "node-b", model, kind, None);
    adapter.respond_to_repair_request(ask(), vec![], || true);
    let full: usize = drain_page_publishes(&mesh).iter().map(|p| p.2.len()).sum();
    let tokens = vec![6; 32_768];
    let hash = kv_index::hash_token_path(&tokens);
    adapter.respond_to_repair_request(ask(), vec![hash], || true);
    let sent = drain_page_publishes(&mesh);
    assert_eq!(sent.len(), 1);
    assert!(sent[0].2.len() * 7 < full);
    let page: TreeRepairPage = bincode::deserialize(&sent[0].2).unwrap();
    assert!(page.is_last);
    assert!(
        matches!(&page.entries[..], [RepairEntry::Token { tokens: path, .. }] if path == &tokens)
    );
}

#[tokio::test]
async fn targeted_retry_keeps_late_hashes_and_never_asks_twice_for_a_miss() {
    let mesh = MeshKV::new("node-a".into());
    let tree = empty_handle();
    let peers = MockPeerList::with(&["node-b"]);
    let adapter = adapter_over(&mesh, tree.clone(), peers.clone());
    advertise(&adapter, &[delta(1, "a"), delta(1, "b")]);
    let first = only_request(&mesh);
    peers.peers.lock().push("node-c".into());
    reply(&adapter, &first, vec![]);
    let sent = drain_repair_publishes(&mesh);
    assert_eq!(sent.len(), 1);
    let (retry, hashes) = decode_repair_request(&[sent[0].2.clone()]).unwrap();
    assert_eq!(hashes, [1]); // two workers but only one path on the wire
    advertise(&adapter, &[delta(2, "b")]);
    // The late delta was not requested of either peer. Only it can be retried.
    reply(&adapter, &retry, vec![]);
    let late = only_request(&mesh);
    assert_eq!(late.reason, RepairReason::UnknownHash(2));
    assert_eq!(late.target_peer_id, "node-b");
    reply(&adapter, &late, vec![]);
    let last = only_request(&mesh);
    assert_eq!(last.target_peer_id, "node-c");
    assert_eq!(last.reason, RepairReason::UnknownHash(2));
    reply(&adapter, &last, vec![]);
    assert!(adapter.outstanding_repairs.is_empty());
    assert!(drain_repair_publishes(&mesh).is_empty());
    assert!(tree.applied_calls().is_empty());
}

#[tokio::test]
async fn replay_is_unlocked_and_checks_deltas_arriving_during_the_last_page() {
    #[derive(Debug, Default)]
    struct DuringReplay {
        adapter: OnceLock<std::sync::Weak<TreeSyncAdapter>>,
        seen: parking_lot::Mutex<Vec<u64>>,
    }
    impl TreeHandle for DuringReplay {
        fn apply_known_remote_insert(&self, _: &str, _: TreeKind, _: u64, _: &str) -> bool {
            false
        }

        fn replay_remote_insert(&self, model: &str, kind: TreeKind, hash: u64, _: &str) -> bool {
            let Some(adapter) = self.adapter.get().and_then(std::sync::Weak::upgrade) else {
                return false;
            };
            self.seen.lock().push(hash);
            if hash == 1 {
                // Avoid a deadlock on regression: check before re-entering the adapter.
                assert!(adapter
                    .outstanding_repairs
                    .try_get_mut(&(model.into(), kind))
                    .is_present());
                adapter.scan_for_retries(
                    Instant::now() + Duration::from_secs(30),
                    TREE_REPAIR_RETRY_TIMEOUT,
                    3,
                );
                // A fresh miss of the same pair (e.g. concurrent eviction)
                // must invalidate the result of the check in progress.
                let count = self.seen.lock().len();
                match count {
                    1 => advertise(&adapter, &[delta(1, "a"), delta(2, "b")]),
                    2 => return false,
                    _ => {}
                }
            }
            true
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
    for first in ["node-b", "empty"] {
        let mesh = MeshKV::new("node-a".into());
        let tree = Arc::new(DuringReplay::default());
        let peers = MockPeerList::with(&[first]);
        let adapter = adapter_over(&mesh, tree.clone(), peers.clone());
        advertise(&adapter, &[delta(1, "a")]);
        reply(&adapter, &only_request(&mesh), vec![]);
        if first == "empty" {
            let miss = only_request(&mesh);
            assert_eq!(miss.target_peer_id, "empty");
            *peers.peers.lock() = vec!["node-b".into()];
            reply(&adapter, &miss, vec![]);
            peers.peers.lock().push("empty".into());
        }
        let targeted = expect_targeted(&mesh, &[1]);
        tree.adapter.set(Arc::downgrade(&adapter)).unwrap();
        reply(&adapter, &targeted, vec![]);
        assert_eq!(&*tree.seen.lock(), &[1, 1, 2]);
        let retry = expect_targeted(&mesh, &[1]);
        reply(&adapter, &retry, vec![]);
        assert_eq!(&*tree.seen.lock(), &[1, 1, 2, 1]);
        assert!(adapter.outstanding_repairs.is_empty());
        assert!(drain_repair_publishes(&mesh).is_empty());
    }
}

#[tokio::test]
async fn a_full_snapshot_does_not_exhaust_its_donor_for_a_later_delta() {
    let mesh = MeshKV::new("node-a".into());
    let tree = empty_handle();
    let adapter = adapter_over(&mesh, tree.clone(), MockPeerList::with(&["node-b"]));
    advertise(&adapter, &[delta(1, "a")]);
    let first = only_request(&mesh);
    advertise(&adapter, &[delta(2, "b")]);
    tree.mark_known("model-1", TreeKind::String, 1);
    reply(&adapter, &first, vec![]);
    let late = only_request(&mesh);
    assert_eq!(late.reason, RepairReason::UnknownHash(2));
    assert_eq!(late.target_peer_id, "node-b");
    reply(&adapter, &late, vec![]);
    assert!(drain_repair_publishes(&mesh).is_empty());
    assert!(adapter.outstanding_repairs.is_empty());
}

fn expect_targeted(mesh: &MeshKV, hashes: &[u64]) -> TreeRepairRequest {
    let sent = drain_repair_publishes(mesh);
    assert_eq!(sent.len(), 1, "missing targeted follow-up for {hashes:?}");
    let (request, filter) = decode_repair_request(&[sent[0].2.clone()]).unwrap();
    assert_eq!(filter, hashes);
    assert_eq!(request.target_peer_id, "node-b");
    assert!(request.cursor.is_none());
    request
}

#[tokio::test]
async fn repair_followup_resume_cannot_cover_a_late_hash_before_the_cursor() {
    let mesh = MeshKV::new("node-a".into());
    let tree = empty_handle();
    let adapter = adapter_over(&mesh, tree.clone(), MockPeerList::with(&["node-b"]));
    advertise(&adapter, &[delta(1, "a")]);
    let first = only_request(&mesh);
    let page = make_page(
        first.session_id,
        "model-1",
        TreeKind::String,
        0,
        vec![string_entry("b", &[("a", 1)])],
        Some(1),
        false,
    );
    tree.mark_known("model-1", TreeKind::String, 1);
    adapter.handle_incoming_repair_page(&[page_bytes(&page)]);
    // The donor inserts a new prefix before the resume offset.
    advertise(&adapter, &[delta(2, "b")]);
    adapter.scan_for_retries(
        Instant::now() + Duration::from_secs(10),
        TREE_REPAIR_RETRY_TIMEOUT,
        3,
    );
    let resumed = only_request(&mesh);
    assert_eq!(decode_cursor(resumed.cursor.as_deref()), 1);
    reply(&adapter, &resumed, vec![]);
    let lookup = expect_targeted(&mesh, &[2]);
    tree.mark_known("model-1", TreeKind::String, 2);
    reply(&adapter, &lookup, vec![]);
    assert_eq!(tree.applied_calls().last().unwrap().2, 2);
    assert!(adapter.outstanding_repairs.is_empty());
}

#[tokio::test]
async fn repair_followup_eviction_starts_a_new_miss_within_the_same_budget() {
    let mesh = MeshKV::new("node-a".into());
    let tree = empty_handle();
    let adapter = adapter_over(&mesh, tree.clone(), MockPeerList::with(&["node-b"]));
    advertise(&adapter, &[delta(1, "a"), delta(2, "b")]);
    let first = only_request(&mesh);
    tree.mark_known("model-1", TreeKind::String, 1);
    reply(&adapter, &first, vec![]);
    let second = expect_targeted(&mesh, &[2]);
    advertise(&adapter, &[delta(3, "c")]);
    tree.mark_known("model-1", TreeKind::String, 2);
    reply(&adapter, &second, vec![]);
    let third = expect_targeted(&mesh, &[3]);
    tree.known
        .remove(&("model-1".into(), TreeKind::String, 2))
        .unwrap();
    advertise(&adapter, &[delta(2, "b")]);
    tree.mark_known("model-1", TreeKind::String, 3);
    reply(&adapter, &third, vec![]);
    let last = expect_targeted(&mesh, &[2]);
    // Still the last retry, not a new session with a fresh budget.
    advertise(&adapter, &[delta(4, "d")]);
    tree.mark_known("model-1", TreeKind::String, 2);
    reply(&adapter, &last, vec![]);
    assert_eq!(tree.applied_calls().iter().filter(|c| c.2 == 2).count(), 2);
    assert!(drain_repair_publishes(&mesh).is_empty());
    assert!(adapter.outstanding_repairs.is_empty());
}

#[tokio::test]
async fn repair_followup_one_donor_gets_at_most_one_exact_lookup_after_a_full_walk() {
    let mesh = MeshKV::new("node-a".into());
    let adapter = adapter_over(&mesh, empty_handle(), MockPeerList::with(&["node-b"]));
    advertise(&adapter, &[delta(42, "a")]);
    let first = only_request(&mesh);
    reply(
        &adapter,
        &first,
        vec![string_entry("unrelated", &[("b", 1)])],
    );
    let exact = expect_targeted(&mesh, &[42]);
    assert_ne!(first.session_id, exact.session_id);
    reply(&adapter, &exact, vec![]);
    assert!(adapter.outstanding_repairs.is_empty());
    assert!(drain_repair_publishes(&mesh).is_empty());
}

#[tokio::test]
async fn partial_targeted_timeout_omits_paths_already_installed() {
    #[derive(Debug, Default)]
    struct MissOnRetry {
        tree: Arc<MockTreeHandle>,
        adapter: OnceLock<std::sync::Weak<TreeSyncAdapter>>,
    }
    impl PeerList for MissOnRetry {
        fn alive_peers(&self) -> Vec<String> {
            let Some(adapter) = self.adapter.get().and_then(std::sync::Weak::upgrade) else {
                return vec!["node-b".into()];
            };
            if self
                .tree
                .known
                .remove(&("model-1".into(), TreeKind::String, 2))
                .is_some()
            {
                advertise(&adapter, &[delta(2, "other")]);
            }
            vec!["node-c".into()]
        }
    }

    let mesh = MeshKV::new("node-a".into());
    let peers = Arc::new(MissOnRetry::default());
    let tree = peers.tree.clone();
    let adapter = adapter_over(&mesh, tree.clone(), peers.clone());
    advertise(
        &adapter,
        &[
            delta(1, "a"),
            delta(2, "b"),
            delta(3, "before"),
            delta(3, "evicted"),
            delta(3, "after"),
            delta(4, "installed"),
        ],
    );
    let first = only_request(&mesh);
    peers.adapter.set(Arc::downgrade(&adapter)).unwrap();
    reply(&adapter, &first, vec![]);
    let targeted = only_request(&mesh);
    tree.mark_known("model-1", TreeKind::String, 2);
    tree.mark_known("model-1", TreeKind::String, 3);
    tree.mark_known("model-1", TreeKind::String, 4);
    *tree.miss_once.lock() = Some("evicted".into());
    let tail = make_page(
        targeted.session_id,
        "model-1",
        TreeKind::String,
        1,
        vec![],
        None,
        true,
    );
    adapter.handle_incoming_repair_page(&[page_bytes(&tail)]);
    adapter.scan_for_retries(
        Instant::now() + Duration::from_secs(10),
        TREE_REPAIR_RETRY_TIMEOUT,
        3,
    );
    let sent = drain_repair_publishes(&mesh);
    assert_eq!(sent.len(), 1);
    let (retry, hashes) = decode_repair_request(&[sent[0].2.clone()]).unwrap();
    assert_eq!(hashes, [1, 2, 3]);
    assert!(tree.applied_calls().iter().any(|call| call.3 == "after"));
    assert!(retry.cursor.is_none());
    tree.mark_known("model-1", TreeKind::String, 1);
    tree.mark_known("model-1", TreeKind::String, 2);
    reply(&adapter, &retry, vec![]);
    assert!(tree.applied_calls().iter().any(|call| call.3 == "other"));
    assert!(adapter.outstanding_repairs.is_empty());
}

#[tokio::test]
async fn lost_membership_does_not_pin_pending_workers_forever() {
    let mesh = MeshKV::new("node-a".into());
    let peers = MockPeerList::with(&["node-b"]);
    let adapter = adapter_over(&mesh, empty_handle(), peers.clone());
    advertise(&adapter, &[delta(1, "a")]);
    only_request(&mesh);
    peers.peers.lock().clear();
    let now = Instant::now();
    adapter.scan_for_retries(now + Duration::from_secs(6), TREE_REPAIR_RETRY_TIMEOUT, 3);
    assert_eq!(adapter.outstanding_repairs.len(), 1);
    adapter.scan_for_retries(now + Duration::from_secs(21), TREE_REPAIR_RETRY_TIMEOUT, 3);
    assert!(adapter.outstanding_repairs.is_empty());
    assert!(drain_repair_publishes(&mesh).is_empty());
}

#[test]
fn pending_deltas_are_bounded_by_count_and_bytes() {
    let pending = || RepairProgress::new(Uuid::now_v7(), "b".into(), Instant::now());
    let claim = |url: &str| WorkerClaim::new("model-1", url);
    let mut p = pending();
    for hash in 0..=MAX_PENDING_DELTAS {
        p.remember(hash as u64, claim("a"));
    }
    p.remember(0, claim("a"));
    assert_eq!((p.pending.len(), p.skipped), (MAX_PENDING_DELTAS, 1));
    let mut p = pending();
    p.remember(0, claim(&"x".repeat(MAX_PENDING_WORKER_BYTES)));
    p.remember(1, claim("a"));
    assert_eq!((p.pending.len(), p.skipped), (1, 1));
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
    let adapter = adapter_over(&mesh, tree.clone(), MockPeerList::with(&["node-b"]));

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

    adapter.respond_to_repair_request(resume(), vec![], || false);
    assert_eq!(
        pulled.load(Ordering::SeqCst),
        0,
        "a walk replaced before it starts pulls no entry"
    );

    let reads = AtomicUsize::new(0);
    let first_read_only = || reads.fetch_add(1, Ordering::SeqCst) == 0;
    adapter.respond_to_repair_request(resume(), vec![], first_read_only);
    assert!(
        pulled.load(Ordering::SeqCst) <= 2,
        "a walk replaced inside its skip pulls at most a page budget of entries"
    );
    assert!(drain_page_publishes(&mesh).is_empty());
}
