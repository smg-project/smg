//! KV cache event wire types shared without the worker runtime.

/// Wire-byte lag assumed by the pushed-load receipt clock (`STREAM_WINDOW` 256 KiB plus one
/// default 16 KiB HTTP/2 DATA frame that tonic can read past a decoded message).
pub const FLOW_CONTROL_LAG: u64 = (256 + 16) * 1024;

pub mod port;
