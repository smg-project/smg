//! Gateway-side glue that bridges the typed `MeshKV` namespaces to local registries.

pub mod adapters;
pub mod discovery;
pub mod wiring;

pub use adapters::{TreeDelta, TreeSyncAdapter, WorkerSyncAdapter};
pub use wiring::MeshAdapters;
