//! Finds SMG router peers for the mesh cluster, not inference workers, independently of any worker
//! discovery provider.

mod kubernetes;

#[cfg(feature = "test-util")]
pub use kubernetes::start_mesh_discovery_on;
pub use kubernetes::{start_mesh_discovery, MeshDiscoveryConfig};
