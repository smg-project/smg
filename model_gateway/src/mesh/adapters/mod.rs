//! CRDT- and stream-namespace adapters that bridge `MeshKV` to
//! gateway-local state. Each adapter owns one prefix, serialises
//! domain types into the shared merge format, and routes remote
//! updates into the corresponding registry or cache.

pub mod pool_scope;
pub mod tree_sync;
pub mod worker_sync;

pub use pool_scope::{
    parse_scoped_tree_model_key, scoped_tree_model_key, ParsedTreeModelKey, ScopedTreeModelKey,
    POOL_MODEL_SEPARATOR,
};
pub use tree_sync::{PeerList, RepairReason, TreeDelta, TreeRepairRequest, TreeSyncAdapter};
pub use worker_sync::WorkerSyncAdapter;
