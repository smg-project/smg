//! A separate executable, so it can declare the counting allocator.

#![expect(
    unsafe_code,
    reason = "a counting global allocator is the only way to see what an insert allocated"
)]
#![expect(
    clippy::print_stderr,
    reason = "the counts a pin reads are printed for the Numbers table"
)]

use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
    sync::Arc,
};

use smg::{
    mesh::{
        adapters::tree_sync::{PeerList, RepairEntry, TreeRepairPage},
        TreeDelta, TreeSyncAdapter,
    },
    policies::{TreeHandle, TreeKind},
};
use smg_mesh::{MeshKV, StreamConfig, StreamRouting};

thread_local! {
    static CALLS: Cell<usize> = const { Cell::new(0) };
}

struct Counting;

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        CALLS.with(|calls| calls.set(calls.get() + 1));
        // SAFETY: the same layout contract as the caller's, forwarded to the system allocator.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: `ptr` came from `alloc` with this layout.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        CALLS.with(|calls| calls.set(calls.get() + 1));
        // SAFETY: `ptr` came from `alloc` with this layout; the caller upholds `new_size`.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

fn allocations_during<T>(work: impl FnOnce() -> T) -> (T, usize) {
    let before = CALLS.with(Cell::get);
    let out = work();
    (out, CALLS.with(Cell::get) - before)
}

#[derive(Debug)]
struct NoTree;

impl TreeHandle for NoTree {
    fn apply_known_remote_insert(
        &self,
        _model_id: &str,
        _tree_kind: TreeKind,
        _node_hash: u64,
        _worker_url: &str,
    ) -> bool {
        false
    }

    fn open_repair_stream(
        &self,
        _model_id: &str,
        _tree_kind: TreeKind,
    ) -> Option<Box<dyn Iterator<Item = RepairEntry> + Send>> {
        None
    }

    fn apply_repair_page(&self, _page: &TreeRepairPage) -> usize {
        0
    }
}

#[derive(Debug)]
struct NoPeers;

impl PeerList for NoPeers {
    fn alive_peers(&self) -> Vec<String> {
        Vec::new()
    }
}

fn adapter() -> Arc<TreeSyncAdapter> {
    let mesh = MeshKV::new("node-a".to_string());
    let stream = |prefix: &str, routing: StreamRouting| {
        mesh.configure_stream_prefix(
            prefix,
            StreamConfig {
                max_buffer_bytes: 64 * 1024,
                routing,
            },
        )
    };
    TreeSyncAdapter::new(
        stream("td:", StreamRouting::Broadcast),
        stream("tree:req:", StreamRouting::Targeted),
        stream("tree:page:", StreamRouting::Targeted),
        Arc::new(NoTree),
        Arc::new(NoPeers),
        "node-a".to_string(),
    )
}

fn delta(node_hash: u64) -> TreeDelta {
    TreeDelta {
        tree_kind: TreeKind::String,
        node_hash,
        worker_url: "http://w1".to_string(),
        epoch: 1,
    }
}

/// Confirming a delta covered by a snapshot must not rebuild a long prefix
/// or insert the same worker again. Measure the policy, not the test fixture.
#[test]
fn replay_of_an_already_covered_token_path_allocates_nothing() {
    use smg::policies::{CacheAwareConfig, CacheAwarePolicy};

    let policy = CacheAwarePolicy::with_config(CacheAwareConfig {
        block_size: 16,
        eviction_interval_secs: 0,
        ..Default::default()
    });
    let tokens = vec![17; 212_576];
    let hash = kv_index::hash_token_path(&tokens);
    let page = TreeRepairPage {
        session_id: uuid::Uuid::nil(),
        model_id: "model-1".into(),
        tree_kind: TreeKind::Token,
        page_index: 0,
        entries: vec![RepairEntry::Token {
            tokens,
            tenants: vec![(Arc::from("w1"), 1)],
        }],
        next_cursor: None,
        is_last: true,
    };
    assert_eq!(policy.apply_repair_page(&page), 1);
    let (applied, allocations) = allocations_during(|| {
        policy.replay_remote_insert(&page.model_id, page.tree_kind, hash, "w1")
    });
    assert!(applied);
    eprintln!("allocation calls for an already covered 212576-token path: {allocations}");
    assert_eq!(allocations, 0);
}

#[test]
fn an_insert_into_an_existing_buffer_allocates_nothing() {
    let adapter = adapter();
    let first = delta(1);
    let ((), cold) = allocations_during(|| adapter.on_local_insert("model-1", first));
    let second = delta(2);
    let ((), warm) = allocations_during(|| adapter.on_local_insert("model-1", second));
    eprintln!(
        "allocation calls per local tree insert: the model's first {cold}, an insert into its existing buffer {warm}"
    );
    assert_eq!(
        warm, 0,
        "an insert into an existing buffer borrows the model id: the owned key is built only for the model's first insert"
    );
}
