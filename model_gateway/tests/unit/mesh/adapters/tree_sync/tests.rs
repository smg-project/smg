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
    ) -> Option<Box<dyn Iterator<Item = AgedRepairEntry> + Send>> {
        let entries = self.streams.get(&(model_id.to_string(), tree_kind))?;
        Some(Box::new(entries.value().clone().into_iter().map(unaged)))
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

fn unaged(entry: RepairEntry) -> AgedRepairEntry {
    let (RepairEntry::String { tenants, .. } | RepairEntry::Token { tenants, .. }) = &entry;
    let idle = vec![0; tenants.len()];
    (entry, idle)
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
        idle_secs: Vec::new(),
        sample_offset_secs: 0,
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
        idle_secs: Vec::new(),
        sample_offset_secs: 0,
    };
    let bytes = bincode::serialize(&tk_page).unwrap();
    let decoded: TreeRepairPage = bincode::deserialize(&bytes).unwrap();
    assert_eq!(decoded, tk_page);
}

#[test]
fn a_page_reads_across_gateways_of_which_one_predates_the_idle_seconds() {
    #[derive(Debug, PartialEq, Serialize, Deserialize)]
    struct V118Page {
        session_id: Uuid,
        model_id: String,
        tree_kind: TreeKind,
        page_index: u32,
        entries: Vec<RepairEntry>,
        next_cursor: Option<Vec<u8>>,
        is_last: bool,
    }
    #[derive(Debug, PartialEq, Serialize, Deserialize)]
    struct IdleOnlyPage {
        session_id: Uuid,
        model_id: String,
        tree_kind: TreeKind,
        page_index: u32,
        entries: Vec<RepairEntry>,
        next_cursor: Option<Vec<u8>>,
        is_last: bool,
        idle_secs: Vec<Vec<u32>>,
    }
    let entries = || vec![string_entry("hello", &[("w1", 7), ("w2", 8)])];
    let mut page = make_page(
        Uuid::now_v7(),
        "m",
        TreeKind::String,
        0,
        entries(),
        None,
        true,
    );
    page.idle_secs = vec![vec![5, 86_000]];
    page.sample_offset_secs = 17;
    let v118 = V118Page {
        session_id: page.session_id,
        model_id: "m".into(),
        tree_kind: TreeKind::String,
        page_index: 0,
        entries: entries(),
        next_cursor: None,
        is_last: true,
    };
    let idle_only = IdleOnlyPage {
        session_id: page.session_id,
        model_id: "m".into(),
        tree_kind: TreeKind::String,
        page_index: 0,
        entries: entries(),
        next_cursor: None,
        is_last: true,
        idle_secs: page.idle_secs.clone(),
    };

    let sent = page_bytes(&page);
    assert_eq!(bincode::deserialize::<TreeRepairPage>(&sent).unwrap(), page);
    assert_eq!(bincode::deserialize::<V118Page>(&sent).unwrap(), v118);
    assert_eq!(
        bincode::deserialize::<IdleOnlyPage>(&sent).unwrap(),
        idle_only
    );

    let sent_idle = bincode::serialize(&idle_only).unwrap();
    let mut expect_idle = page.clone();
    expect_idle.sample_offset_secs = 0;
    assert_eq!(
        bincode::deserialize::<TreeRepairPage>(&sent_idle).unwrap(),
        expect_idle
    );

    let sent_v118 = bincode::serialize(&v118).unwrap();
    expect_idle.idle_secs.clear();
    assert_eq!(
        bincode::deserialize::<TreeRepairPage>(&sent_v118).unwrap(),
        expect_idle
    );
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
        Box::new(entries.into_iter().map(unaged)),
        Uuid::now_v7(),
        "m".into(),
        TreeKind::String,
        TREE_REPAIR_PAGE_BYTE_CAP,
        0,
        Instant::now(),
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
    let aged: Vec<AgedRepairEntry> = entries
        .into_iter()
        .zip((10..).map(|age| vec![age]))
        .collect();
    let mut kept = aged.clone();
    kept.remove(3);

    let pager = PagingIter::new(
        Box::new(aged.into_iter()),
        Uuid::now_v7(),
        "m".into(),
        TreeKind::String,
        TREE_REPAIR_PAGE_BYTE_CAP,
        0,
        Instant::now(),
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
        assert_eq!(p.entries.len(), p.idle_secs.len());
    }
    assert!(pages.len() > 1, "an entry was held back for the next page");
    let sent = pages
        .into_iter()
        .flat_map(|p| p.entries.into_iter().zip(p.idle_secs));
    assert_eq!(sent.collect::<Vec<_>>(), kept);
}

#[tokio::test]
async fn paging_empty_stream_emits_one_is_last_page() {
    let stream: Box<dyn Iterator<Item = AgedRepairEntry> + Send> = Box::new(std::iter::empty());
    let pager = PagingIter::new(
        stream,
        Uuid::now_v7(),
        "m".into(),
        TreeKind::String,
        TREE_REPAIR_PAGE_BYTE_CAP,
        0,
        Instant::now(),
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
        Box::new(entries.clone().into_iter().map(unaged)),
        Uuid::now_v7(),
        "m".into(),
        TreeKind::String,
        4 * 1024,
        0,
        Instant::now(),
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
        Box::new(vec![huge].into_iter().map(unaged)),
        Uuid::now_v7(),
        "m".into(),
        TreeKind::String,
        1024, // cap < entry size
        0,
        Instant::now(),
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
        Box::new(entries.clone().into_iter().map(unaged)),
        Uuid::now_v7(),
        "m".into(),
        TreeKind::String,
        4 * 1024,
        0,
        Instant::now(),
        &|| true,
    )
    .flat_map(|p| p.entries)
    .collect();
    assert_eq!(full.len(), entries.len());
    assert_eq!(full, entries);

    let resumed: Vec<RepairEntry> = PagingIter::new(
        Box::new(entries.clone().into_iter().map(unaged)),
        Uuid::now_v7(),
        "m".into(),
        TreeKind::String,
        4 * 1024,
        5,
        Instant::now(),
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
        Box::new(entries.into_iter().map(unaged)),
        Uuid::now_v7(),
        "m".into(),
        TreeKind::String,
        4 * 1024,
        0,
        Instant::now(),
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
    adapter.respond_to_repair_request(request, Instant::now(), || true);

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
    adapter.respond_to_repair_request(request, Instant::now(), || true);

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
        Instant::now(),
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
        Instant::now(),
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
        Instant::now(),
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
        idle_secs: Vec::new(),
        sample_offset_secs: 0,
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
    type Item = AgedRepairEntry;

    fn next(&mut self) -> Option<AgedRepairEntry> {
        self.gate.waiting.fetch_add(1, Ordering::SeqCst);
        let mut let_go = self.gate.let_go.lock();
        while *let_go <= self.walk {
            self.gate.wake.wait(&mut let_go);
        }
        drop(let_go);
        self.entries.next().map(unaged)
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
    ) -> Option<Box<dyn Iterator<Item = AgedRepairEntry> + Send>> {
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
    ) -> Option<Box<dyn Iterator<Item = AgedRepairEntry> + Send>> {
        let pulled = Arc::clone(&self.pulled);
        let half_page = TREE_REPAIR_PAGE_BYTE_CAP / 2 + 1;
        Some(Box::new((0..self.entries).map(move |_| {
            pulled.fetch_add(1, Ordering::SeqCst);
            unaged(string_entry(&"a".repeat(half_page), &[("w1", 1)]))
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

    adapter.respond_to_repair_request(resume(), Instant::now(), || false);
    assert_eq!(
        pulled.load(Ordering::SeqCst),
        0,
        "a walk replaced before it starts pulls no entry"
    );

    let reads = AtomicUsize::new(0);
    let first_read_only = || reads.fetch_add(1, Ordering::SeqCst) == 0;
    adapter.respond_to_repair_request(resume(), Instant::now(), first_read_only);
    assert!(
        pulled.load(Ordering::SeqCst) <= 2,
        "a walk replaced inside its skip pulls at most a page budget of entries"
    );
    assert!(drain_page_publishes(&mesh).is_empty());
}

#[test]
fn receiver_adds_post_sample_delay_without_double_counting_peer_walk_offset() {
    let mesh = MeshKV::new("node-a".into());
    let tree = Arc::new(MockTreeHandle::default());
    let adapter = adapter_over(&mesh, tree.clone(), empty_peers());
    let seed_at = |model: &str, session: Uuid, ago_secs: u64| {
        let started_at = Instant::now()
            .checked_sub(Duration::from_secs(ago_secs))
            .expect("monotonic clock has at least 40s uptime");
        adapter.outstanding_repairs.insert(
            (model.to_string(), TreeKind::String),
            RepairProgress::new(session, "node-b".into(), started_at),
        );
    };

    // Walk took 25s out of 40s total elapsed time: only 15s post-sample transit delay is added.
    let s1 = Uuid::now_v7();
    seed_at("m-offset", s1, 40);
    let mut p1 = make_page(
        s1,
        "m-offset",
        TreeKind::String,
        0,
        vec![string_entry("p1", &[("w1", 1)])],
        None,
        true,
    );
    p1.idle_secs = vec![vec![15]];
    p1.sample_offset_secs = 25;
    adapter.handle_incoming_repair_page(&[page_bytes(&p1)]);

    // Legacy page without sample_offset_secs (0) conservatively adds the full 40s elapsed time.
    let s2 = Uuid::now_v7();
    seed_at("m-legacy", s2, 40);
    let mut p2 = make_page(
        s2,
        "m-legacy",
        TreeKind::String,
        0,
        vec![string_entry("p2", &[("w1", 1)])],
        None,
        true,
    );
    p2.idle_secs = vec![vec![15]];
    p2.sample_offset_secs = 0;
    adapter.handle_incoming_repair_page(&[page_bytes(&p2)]);

    // Offset larger than elapsed saturates post-sample delay to 0 without underflow.
    let s3 = Uuid::now_v7();
    seed_at("m-underflow", s3, 10);
    let mut p3 = make_page(
        s3,
        "m-underflow",
        TreeKind::String,
        0,
        vec![string_entry("p3", &[("w1", 1)])],
        None,
        true,
    );
    p3.idle_secs = vec![vec![15]];
    p3.sample_offset_secs = 25;
    adapter.handle_incoming_repair_page(&[page_bytes(&p3)]);

    // Age plus delay saturates at u32::MAX rather than wrapping to a fresh age.
    let s4 = Uuid::now_v7();
    seed_at("m-saturate", s4, 40);
    let mut p4 = make_page(
        s4,
        "m-saturate",
        TreeKind::String,
        0,
        vec![string_entry("p4", &[("w1", 1)])],
        None,
        true,
    );
    p4.idle_secs = vec![vec![u32::MAX - 5]];
    p4.sample_offset_secs = 0;
    adapter.handle_incoming_repair_page(&[page_bytes(&p4)]);

    let calls = applied_pages(&tree);
    assert_eq!(calls.len(), 4);
    assert!(
        (30..=32).contains(&calls[0].idle_secs[0][0]),
        "walk offset subtracted: got {:?}",
        calls[0].idle_secs
    );
    assert!(
        (55..=57).contains(&calls[1].idle_secs[0][0]),
        "zero offset adds full elapsed: got {:?}",
        calls[1].idle_secs
    );
    assert_eq!(calls[2].idle_secs, vec![vec![15]]);
    assert_eq!(calls[3].idle_secs, vec![vec![u32::MAX]]);
}

#[test]
fn pager_records_sample_offset_and_preserves_deferred_entry_offset() {
    let huge = RepairEntry::String {
        path: "h".repeat(REPAIR_ENTRY_HARD_CEILING + 1024),
        tenants: vec![(Arc::from("w1"), 0)],
    };
    let e0 = RepairEntry::String {
        path: "a".repeat(2048),
        tenants: vec![(Arc::from("w1"), 1)],
    };
    let e1 = RepairEntry::String {
        path: "b".repeat(2048),
        tenants: vec![(Arc::from("w1"), 2)],
    };
    let req_received = Instant::now()
        .checked_sub(Duration::from_secs(20))
        .expect("monotonic clock has at least 20s uptime");
    let mut pager = PagingIter::new(
        Box::new(vec![huge, e0, e1].into_iter().map(unaged)),
        Uuid::now_v7(),
        "m".into(),
        TreeKind::String,
        3 * 1024,
        0,
        req_received,
        &|| true,
    );

    let page0 = pager.next().expect("first page");
    assert!(!page0.is_last);
    assert_eq!(page0.entries.len(), 1);
    assert!(
        page0.sample_offset_secs >= 20,
        "got {}",
        page0.sample_offset_secs
    );
    let deferred = pager.deferred.as_mut().expect("second entry deferred");
    assert!(deferred.1 >= 20);
    // Replace deferred offset and move req_received back so recomputing offset_now() would differ.
    deferred.1 = 7;
    pager.req_received = Instant::now()
        .checked_sub(Duration::from_secs(50))
        .expect("monotonic clock has at least 50s uptime");

    let page1 = pager.next().expect("second page");
    assert!(page1.is_last);
    assert_eq!(page1.entries.len(), 1);
    assert_eq!(
        page1.sample_offset_secs, 7,
        "deferred entry must keep the offset captured when it was sampled"
    );

    let empty_req = Instant::now()
        .checked_sub(Duration::from_secs(12))
        .expect("monotonic clock has at least 12s uptime");
    let mut empty = PagingIter::new(
        Box::new(std::iter::empty()),
        Uuid::now_v7(),
        "m".into(),
        TreeKind::String,
        TREE_REPAIR_PAGE_BYTE_CAP,
        0,
        empty_req,
        &|| true,
    );
    let ack = empty.next().expect("empty ack");
    assert!(ack.is_last);
    assert!(ack.sample_offset_secs >= 12);
}

#[test]
fn delayed_repair_page_expires_stale_holder_while_slow_peer_walk_keeps_valid_holder() {
    use crate::policies::{CacheAwareConfig, CacheAwarePolicy};

    #[derive(Serialize)]
    struct ReleasedIdleOnlyPage {
        session_id: Uuid,
        model_id: String,
        tree_kind: TreeKind,
        page_index: u32,
        entries: Vec<RepairEntry>,
        next_cursor: Option<Vec<u8>>,
        is_last: bool,
        idle_secs: Vec<Vec<u32>>,
    }

    let policy = Arc::new(CacheAwarePolicy::with_config(CacheAwareConfig {
        eviction_interval_secs: 0,
        cache_ttl_secs: Some(60),
        block_size: 16,
        ..Default::default()
    }));
    let mesh = MeshKV::new("node-a".into());
    let adapter = adapter_over(&mesh, policy.clone(), empty_peers());
    let seed = |model: &str, session: Uuid, ago_secs: u64| {
        let started_at = Instant::now()
            .checked_sub(Duration::from_secs(ago_secs))
            .expect("monotonic clock has at least 40s uptime");
        adapter.outstanding_repairs.insert(
            (model.to_string(), TreeKind::String),
            RepairProgress::new(session, "node-b".into(), started_at),
        );
    };

    // Slow peer walk (20s) + short transit (5s): age 45 + 5 = 50s < 60s -> accepted.
    let s_walk = Uuid::now_v7();
    seed("m-walk", s_walk, 25);
    let mut p_walk = make_page(
        s_walk,
        "m-walk",
        TreeKind::String,
        0,
        vec![string_entry("live prefix", &[("http://live", 1)])],
        None,
        true,
    );
    p_walk.idle_secs = vec![vec![45]];
    p_walk.sample_offset_secs = 20;
    adapter.handle_incoming_repair_page(&[page_bytes(&p_walk)]);
    let kept: Vec<String> = policy
        .open_repair_stream("m-walk", TreeKind::String)
        .expect("valid holder creates tree")
        .filter_map(|(e, _)| match e {
            RepairEntry::String { path, tenants } if !path.is_empty() => Some(tenants),
            _ => None,
        })
        .flatten()
        .map(|(w, _)| w.to_string())
        .collect();
    assert_eq!(kept, vec!["http://live"]);

    // Slow peer walk (20s) + delayed transit (20s): age 45 + 20 = 65s >= 60s -> skipped, no tree.
    let s_delayed = Uuid::now_v7();
    seed("m-delayed", s_delayed, 40);
    let mut p_delayed = make_page(
        s_delayed,
        "m-delayed",
        TreeKind::String,
        0,
        vec![string_entry("stale prefix", &[("http://stale", 1)])],
        None,
        true,
    );
    p_delayed.idle_secs = vec![vec![45]];
    p_delayed.sample_offset_secs = 20;
    adapter.handle_incoming_repair_page(&[page_bytes(&p_delayed)]);
    assert!(policy
        .open_repair_stream("m-delayed", TreeKind::String)
        .is_none());

    // Released 8-field page without sample_offset_secs decodes offset=0: age 45 + 20 = 65s -> skipped.
    let s_legacy = Uuid::now_v7();
    seed("m-legacy", s_legacy, 20);
    let legacy = ReleasedIdleOnlyPage {
        session_id: s_legacy,
        model_id: "m-legacy".into(),
        tree_kind: TreeKind::String,
        page_index: 0,
        entries: vec![string_entry("legacy stale", &[("http://legacy", 1)])],
        next_cursor: None,
        is_last: true,
        idle_secs: vec![vec![45]],
    };
    let raw = Bytes::from(bincode::serialize(&legacy).unwrap());
    adapter.handle_incoming_repair_page(&[raw]);
    assert!(policy
        .open_repair_stream("m-legacy", TreeKind::String)
        .is_none());
}
