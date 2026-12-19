//! Engine-neutral multimodal pixel RDMA (NIXL) transport for the SMG gateway.
//!
//! The gateway stages each image's serialized pixel buffer in a pre-registered host-DRAM arena
//! and sends the worker a small wire descriptor. The worker pulls the pixels with a one-sided
//! RDMA READ instead of receiving them inline in the gRPC frame.
//!
//! This crate owns only the NIXL mechanics and the wire format. All policy stays in the gateway:
//! it decides whether RDMA is on, builds a [`RdmaConfig`], then constructs a [`RdmaExporter`].
//! The crate reads no env vars or router globals.
//!
//! Without the `nixl` feature the crate compiles a no-op [`RdmaExporter`], so ordinary builds
//! need no NIXL headers, clang, bindgen or libnixl.

use std::time::Duration;

/// Descriptor prefix (version tag) of the wire format. Must agree with the worker-side parser
/// (`grpc_servicer/smg_grpc_servicer/mm_rdma.py`).
pub const DESCRIPTOR_MAGIC: &[u8; 8] = b"SMGRDMA1";
/// Width of the per-lease generation stamp. A slot is framed `[gen u64 LE][payload][gen u64 LE]`
/// and the descriptor carries the same `gen`, so the worker can reject a recycled or torn slot.
pub const GEN_BYTES: usize = 8;
/// Header + trailer generation stamps bracketing the payload.
pub const FRAME_OVERHEAD: usize = 2 * GEN_BYTES;

/// Whether this build stages pixels over RDMA: `true` under the `nixl` feature, `false` for the
/// no-op [`RdmaExporter`], which constructs but exports nothing (callers ship bytes inline).
/// A caller that plans around the lane checks it before asking for an exporter.
pub const STAGES_OVER_RDMA: bool = cfg!(feature = "nixl");

/// Everything the exporter needs; the gateway parses env and flags and fills it in.
#[derive(Debug, Clone)]
pub struct RdmaConfig {
    /// The gateway's RDMA listener IP (its RoCE address), which the worker dials for the NIXL
    /// metadata exchange. Empty => the exporter is unavailable (caller stays on the inline path).
    pub listen_ip: String,
    /// The gateway's NIXL listener port.
    pub listen_port: u16,
    /// Fixed agent name the worker passes to `fetch_remote_metadata`.
    pub agent_name: String,
    /// Number of slots in the pre-registered arena.
    pub pool_slots: usize,
    /// Per-slot byte capacity (must hold one framed image).
    pub slot_bytes: usize,
    /// How long a leased slot may live without a free-notif before the reaper force-reclaims it.
    /// MUST exceed the worker's max hold (the gateway derives it so); correctness does not
    /// depend on the value, because of the per-lease gen framing.
    pub slot_ttl: Duration,
}

// Slot bookkeeping; needs no NIXL agent or hardware. Compiled under `nixl` and for tests.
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
