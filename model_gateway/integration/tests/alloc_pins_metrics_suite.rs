//! Allocation-pin integration tests sharing one counting global allocator and Prometheus recorder.

use std::sync::OnceLock;

use metrics_exporter_prometheus::PrometheusHandle;
use smg::observability::metrics::{start_prometheus, PrometheusConfig};

#[path = "common/counting_allocator.rs"]
mod counting_allocator;

pub(crate) use counting_allocator::allocations_during;

pub(crate) fn install_recorder() {
    static RECORDER: OnceLock<PrometheusHandle> = OnceLock::new();
    RECORDER.get_or_init(|| start_prometheus(PrometheusConfig::default()));
}

#[path = "alloc_pins_metrics/pushed_load_allocation_pins.rs"]
mod pushed_load_allocation_pins;
#[path = "alloc_pins_metrics/routing_key_load_allocation_pins.rs"]
mod routing_key_load_allocation_pins;
