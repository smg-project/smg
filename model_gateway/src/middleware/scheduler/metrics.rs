//! Scheduler metrics share the gateway's `smg_` prefix. Static class and outcome labels avoid
//! per-request allocation. Admission and queue paths record counters and queue wait in seconds.
//! The sampler refreshes capacity and autoscaling gauges off the admission path.

use std::{sync::Arc, time::Duration};

use metrics::{counter, describe_counter, describe_gauge, describe_histogram, gauge, histogram};

use super::Class;

const ADMIT_TOTAL: &str = "smg_scheduler_admit_total";
const QUEUE_WAIT_SECONDS: &str = "smg_scheduler_queue_wait_seconds";
const PREEMPTION_TOTAL: &str = "smg_scheduler_preemption_total";
const CLAMP_TOTAL: &str = "smg_scheduler_clamp_total";
const UNKNOWN_PRIORITY_TOTAL: &str = "smg_scheduler_unknown_priority_value_total";
const STARVATION_PROMOTION_TOTAL: &str = "smg_scheduler_starvation_promotion_total";

const INFLIGHT: &str = "smg_scheduler_inflight";
const QUEUE_DEPTH: &str = "smg_scheduler_queue_depth";
const UTILIZATION: &str = "smg_scheduler_utilization";
const QUEUE_SIZE_LIMIT: &str = "smg_scheduler_queue_size_limit";
const CLASS_CAPACITY_PRESSURE: &str = "smg_scheduler_class_capacity_pressure";

/// `outcome` label values for [`record_admit`].
pub mod outcome {
    /// Admitted (fast path or after queueing — not distinguished).
    pub const ADMITTED: &str = "admitted";
    pub const REJECTED_QUEUE_FULL: &str = "rejected_queue_full";
    pub const REJECTED_QUEUE_TIMEOUT: &str = "rejected_queue_timeout";
    pub const PREEMPTED: &str = "preempted";
    pub const CLIENT_CANCELLED: &str = "client_cancelled";
}

/// Register descriptions. Called once from `observability::metrics::init_metrics`.
pub fn describe() {
    describe_counter!(
        ADMIT_TOTAL,
        "Priority-scheduler admission outcomes by class and outcome"
    );
    describe_histogram!(
        QUEUE_WAIT_SECONDS,
        "Time a request spent queued before admission, timeout, or cancel"
    );
    describe_counter!(
        PREEMPTION_TOTAL,
        "Successful preemptions by victim class and preempting class"
    );
    describe_counter!(
        CLAMP_TOTAL,
        "Requests whose priority was clamped below the requested class by tenant policy"
    );
    describe_counter!(
        UNKNOWN_PRIORITY_TOTAL,
        "Requests with an unrecognized priority header value (treated as default)"
    );
    describe_counter!(
        STARVATION_PROMOTION_TOTAL,
        "Queued waiters admitted via the starvation override path"
    );
    describe_gauge!(INFLIGHT, "Current in-flight request count per class");
    describe_gauge!(QUEUE_DEPTH, "Current queued waiter count per class");
    describe_gauge!(
        UTILIZATION,
        "Total in-flight requests divided by backend capacity (0.0-1.0+)"
    );
    describe_gauge!(QUEUE_SIZE_LIMIT, "Configured queue limit per class");
    describe_gauge!(
        CLASS_CAPACITY_PRESSURE,
        "Normalized 0.0-1.0 per-class pressure (max of queue and slot pressure)"
    );
}

pub fn record_admit(class: Class, outcome: &'static str) {
    counter!(ADMIT_TOTAL, "class" => class.as_str(), "outcome" => outcome).increment(1);
}

pub fn record_queue_wait(class: Class, wait: Duration) {
    histogram!(QUEUE_WAIT_SECONDS, "class" => class.as_str()).record(wait.as_secs_f64());
}

/// Count a successful preemption even if the preemptor receives no slot.
pub fn record_preemption(victim_class: Class, by_class: Class) {
    counter!(
        PREEMPTION_TOTAL,
        "victim_class" => victim_class.as_str(),
        "by_class" => by_class.as_str()
    )
    .increment(1);
}

/// Count only `effective < requested`. Pass a label interned by `SchedulerState::tenant_labels`.
pub fn record_clamp(requested: Class, effective: Class, tenant: Arc<str>) {
    counter!(
        CLAMP_TOTAL,
        "tenant" => tenant,
        "requested_class" => requested.as_str(),
        "effective_class" => effective.as_str()
    )
    .increment(1);
}

/// Use the bounded tenant label as for [`record_clamp`] to help identify misconfigured clients.
pub fn record_unknown_priority(tenant: Arc<str>) {
    counter!(UNKNOWN_PRIORITY_TOTAL, "tenant" => tenant).increment(1);
}

pub fn record_starvation_promotion(class: Class) {
    counter!(STARVATION_PROMOTION_TOTAL, "class" => class.as_str()).increment(1);
}

pub fn set_inflight(class: Class, count: u16) {
    gauge!(INFLIGHT, "class" => class.as_str()).set(f64::from(count));
}

pub fn set_queue_depth(class: Class, depth: usize) {
    gauge!(QUEUE_DEPTH, "class" => class.as_str()).set(depth as f64);
}

pub fn set_utilization(utilization: f64) {
    gauge!(UTILIZATION).set(utilization);
}

pub fn set_queue_size_limit(class: Class, limit: usize) {
    gauge!(QUEUE_SIZE_LIMIT, "class" => class.as_str()).set(limit as f64);
}

pub fn set_class_capacity_pressure(class: Class, pressure: f64) {
    gauge!(CLASS_CAPACITY_PRESSURE, "class" => class.as_str()).set(pressure);
}

#[cfg(test)]
#[path = "../../../tests/unit/middleware/scheduler/metrics/tests.rs"]
mod tests;
