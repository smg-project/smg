//! CRDT- and stream-namespace adapters that bridge `MeshKV` to gateway-local state.

pub mod cache_gen;
pub mod pool_scope;
pub mod tree_sync;
pub mod worker_sync;

pub use cache_gen::{CacheGen, WorkerCacheGen};
pub use pool_scope::{
    parse_scoped_tree_model_key, scoped_tree_model_key, ParsedTreeModelKey, ScopedTreeModelKey,
    POOL_MODEL_SEPARATOR,
};
pub use tree_sync::{PeerList, RepairReason, TreeDelta, TreeRepairRequest, TreeSyncAdapter};
pub use worker_sync::WorkerSyncAdapter;
