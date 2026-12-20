//! Engine-neutral multimodal pixel RDMA (NIXL) transport for the SMG gateway.

use std::time::Duration;

/// Must agree with the worker-side parser (`grpc_servicer/smg_grpc_servicer/mm_rdma.py`).
pub const DESCRIPTOR_MAGIC: &[u8; 8] = b"SMGRDMA1";
/// Width of the per-lease generation stamp. A slot is framed `[gen u64 LE][payload][gen u64 LE]`
/// and the descriptor carries the same `gen`, so the worker can reject a recycled or torn slot.
pub const GEN_BYTES: usize = 8;
/// Bytes a slot spends on the two generation stamps around its payload.
pub const FRAME_OVERHEAD: usize = 2 * GEN_BYTES;

/// Whether this build stages pixels over RDMA: `true` under the `nixl` feature, `false` for the
/// no-op [`RdmaExporter`], which constructs but exports nothing (callers ship bytes inline).
pub const STAGES_OVER_RDMA: bool = cfg!(feature = "nixl");

/// Everything the exporter needs; the gateway parses env and flags and fills it in.
#[derive(Debug, Clone)]
pub struct RdmaConfig {
    pub listen_ip: String,
    pub listen_port: u16,
    /// Fixed agent name the worker passes to `fetch_remote_metadata`.
    pub agent_name: String,
    pub pool_slots: usize,
    pub slot_bytes: usize,
    pub slot_ttl: Duration,
}

#[cfg(any(feature = "nixl", test))]
mod slot_pool;

#[cfg(feature = "nixl")]
mod nixl;
#[cfg(feature = "nixl")]
pub use nixl::{RdmaError, RdmaExporter};

#[cfg(not(feature = "nixl"))]
mod stub;
#[cfg(not(feature = "nixl"))]
pub use stub::{RdmaError, RdmaExporter};
