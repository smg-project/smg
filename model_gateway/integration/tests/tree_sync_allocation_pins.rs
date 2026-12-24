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

#[test]
fn an_insert_into_an_existing_buffer_after_a_clear_allocates_nothing() {
    let adapter = adapter();
    let clear_ep = adapter.on_local_clear(None, "http://w1");
    let post_clear = |node_hash: u64| TreeDelta {
        tree_kind: TreeKind::String,
        node_hash,
        worker_url: "http://w1".to_string(),
        epoch: clear_ep,
    };
    let first = post_clear(1);
    let ((), cold) = allocations_during(|| adapter.on_local_insert("model-1", first));
    let second = post_clear(2);
    let ((), warm) = allocations_during(|| adapter.on_local_insert("model-1", second));
    eprintln!(
        "allocation calls per post-clear local tree insert: the model's first {cold}, an insert into its existing buffer {warm}"
    );
    assert_eq!(warm, 0);
}
