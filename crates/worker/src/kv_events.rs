//! The KV cache events a worker's engine pushes, on their way to a host's sink.

/// Wire-byte lag assumed by the pushed-load receipt clock (`STREAM_WINDOW` 256 KiB plus one
/// default 16 KiB HTTP/2 DATA frame that tonic can read past a decoded message).
pub const FLOW_CONTROL_LAG: u64 = (256 + 16) * 1024;

#[cfg(feature = "runtime")]
pub mod apply;
#[cfg(feature = "runtime")]
mod collector;
pub mod port;
#[cfg(feature = "runtime")]
mod roster;
#[cfg(feature = "runtime")]
mod slots;
#[cfg(feature = "runtime")]
pub mod stats;
#[cfg(feature = "runtime")]
mod subscription;

#[cfg(feature = "runtime")]
pub use collector::{KvEventCollector, KvEventHost, KvEventOpen, MemberEnroll};
#[cfg(feature = "runtime")]
pub use stats::{
    kv_stream_error_slot, KvBatchDisposition, KvEventTotals, KvGapOutcome, KV_RESYNC_REASONS,
    KV_STREAM_ERRORS,
};
#[cfg(all(feature = "runtime", any(test, feature = "test-util")))]
pub use subscription::{batch_facts, batch_rank};
#[cfg(feature = "runtime")]
pub use subscription::{KvEventFeed, PushedLoadSink, SubscriptionKind};
#[cfg(all(feature = "runtime", any(test, feature = "test-util")))]
pub use subscription::{MAX_CONCURRENT_SINK_REMOVALS, SINK_REMOVAL_PERMITS};
