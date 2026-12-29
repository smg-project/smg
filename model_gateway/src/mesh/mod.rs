//! Gateway-side glue for the mesh: adapters that bridge the typed `MeshKV` namespaces to local
//! registries, their wiring, and router-peer discovery.

pub mod adapters;
pub mod discovery;
mod lent_trees;
pub mod wiring;

pub use adapters::{TreeDelta, TreeSyncAdapter, WorkerSyncAdapter};
pub use wiring::MeshAdapters;
