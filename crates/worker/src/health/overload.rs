//! The predicate runs once per ingested load report, never per request; the verdict is latched into
//! routing state.

#[doc(inline)]
pub use smg_worker_types::health::overload::*;
#[cfg(feature = "runtime")]
use tracing::info;

#[cfg(feature = "runtime")]
use crate::identity::basic::Worker;

/// Every writer of the overload veto calls this to log its edge.
#[cfg(feature = "runtime")]
pub fn log_overload_edge(
    worker: &dyn Worker,
    overloaded: bool,
    reading: &OverloadReading,
    source: &'static str,
) {
    info!(
        target: "smg_worker::load::monitor",
        worker_url = %worker.redacted_url(),
        overloaded,
        waiting_requests = reading.waiting_requests,
        kv_pressure = reading.kv_pressure,
        waiting_threshold = ?reading.thresholds.waiting_requests,
        kv_pressure_threshold = ?reading.thresholds.token_usage,
        source,
        "Worker overload veto {}",
        if overloaded { "set" } else { "cleared" }
    );
}
