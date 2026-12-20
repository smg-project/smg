use std::time::Duration;

use metrics::{counter, describe_counter, describe_gauge, describe_histogram, gauge, histogram};

#[cfg(any(test, feature = "kubernetes"))]
pub(super) const DISCOVERY_KUBERNETES: &str = "kubernetes";
#[cfg(any(test, feature = "kubernetes"))]
pub(super) const DISCOVERY_INFERENCE_POOL: &str = "inference_pool";
#[cfg(any(test, feature = "file"))]
pub(super) const DISCOVERY_FILE: &str = "file";
#[cfg(any(test, feature = "slurm"))]
pub(super) const DISCOVERY_SLURM: &str = "slurm";
#[cfg(any(test, feature = "consul"))]
pub(super) const DISCOVERY_CONSUL: &str = "consul";

pub(super) const REGISTRATION_SUCCESS: &str = "success";
pub(super) const REGISTRATION_FAILED: &str = "failed";
pub(super) const DEREGISTRATION_RECONCILED: &str = "reconciled";

#[cfg(any(feature = "consul", feature = "file", feature = "slurm"))]
pub(super) const SNAPSHOT_ERROR_UNREADABLE: &str = "unreadable";
#[cfg(any(feature = "consul", feature = "file", feature = "slurm"))]
pub(super) const SNAPSHOT_ERROR_INVALID: &str = "invalid";

#[cfg(any(feature = "consul", feature = "slurm"))]
pub(super) const DISCOVERY_SKIP_INVALID: &str = "invalid";
#[cfg(any(test, feature = "consul", feature = "kubernetes", feature = "slurm"))]
pub(super) const DISCOVERY_SKIP_CONFLICT: &str = "conflict";

/// A host calls it once, where it describes its own.
pub fn describe_series() {
    describe_counter!(
        "smg_discovery_registrations_total",
        "Worker registration attempts by source and result"
    );
    describe_counter!(
        "smg_discovery_deregistrations_total",
        "Worker deregistration events by source and reason"
    );
    describe_histogram!(
        "smg_discovery_sync_duration_seconds",
        "Discovery sync duration by source"
    );
    describe_gauge!(
        "smg_discovery_workers_discovered",
        "Workers known via discovery by source"
    );
    describe_counter!(
        "smg_discovery_snapshot_errors_total",
        "Discovery source observations rejected, by source and reason"
    );
    describe_counter!(
        "smg_discovery_skipped_total",
        "Discovered workers left out of an otherwise good snapshot, by source and reason"
    );
}

pub(super) fn record_registration(source: &'static str, result: &'static str) {
    counter!(
        "smg_discovery_registrations_total",
        "source" => source,
        "result" => result
    )
    .increment(1);
}

pub(super) fn record_deregistration(source: &'static str, reason: &'static str) {
    counter!(
        "smg_discovery_deregistrations_total",
        "source" => source,
        "reason" => reason
    )
    .increment(1);
}

pub(super) fn record_sync_duration(source: &'static str, duration: Duration) {
    histogram!(
        "smg_discovery_sync_duration_seconds",
        "source" => source
    )
    .record(duration.as_secs_f64());
}

pub(super) fn set_workers_discovered(source: &'static str, count: usize) {
    gauge!(
        "smg_discovery_workers_discovered",
        "source" => source
    )
    .set(count as f64);
}

#[cfg(any(test, feature = "consul", feature = "kubernetes", feature = "slurm"))]
pub(super) fn record_skip(source: &'static str, reason: &'static str) {
    counter!(
        "smg_discovery_skipped_total",
        "source" => source,
        "reason" => reason
    )
    .increment(1);
}

#[cfg(any(feature = "consul", feature = "file", feature = "slurm"))]
pub(super) fn record_snapshot_error(source: &'static str, reason: &'static str) {
    counter!(
        "smg_discovery_snapshot_errors_total",
        "source" => source,
        "reason" => reason
    )
    .increment(1);
}

#[cfg(test)]
#[path = "../tests/unit/series/tests.rs"]
mod tests;
