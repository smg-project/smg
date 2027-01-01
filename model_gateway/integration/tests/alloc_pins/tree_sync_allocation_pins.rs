#![expect(
    clippy::print_stderr,
    reason = "the counts a pin reads are printed for the Numbers table"
)]

use std::sync::Arc;

use smg::{
    mesh::{
        adapters::tree_sync::{AgedRepairEntry, PeerList, TreeRepairPage},
        TreeDelta, TreeSyncAdapter,
    },
    policies::{TreeHandle, TreeKind},
};
use smg_mesh::{MeshKV, StreamConfig, StreamRouting};

use crate::allocations_during;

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
    ) -> Option<Box<dyn Iterator<Item = AgedRepairEntry> + Send>> {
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
