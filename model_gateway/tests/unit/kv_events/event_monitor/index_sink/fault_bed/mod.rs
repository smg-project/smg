//! The mock engine's KV events through the real relay, a gRPC connection and the real collectors,
//! in one process on a paused clock.

mod engine_faults;
pub(super) mod harness;
mod scenarios;
mod transport_faults;
