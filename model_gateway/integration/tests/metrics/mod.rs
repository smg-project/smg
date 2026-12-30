use std::sync::OnceLock;

use metrics_exporter_prometheus::PrometheusHandle;
use smg::observability::metrics::{start_prometheus, PrometheusConfig};

/// `start_prometheus` installs the global recorder once and panics on a second install, so every
/// test shares this one.
pub fn recorder() -> PrometheusHandle {
    static HANDLE: OnceLock<PrometheusHandle> = OnceLock::new();
    HANDLE
        .get_or_init(|| {
            start_prometheus(PrometheusConfig {
                port: 0,
                host: "127.0.0.1".to_string(),
                duration_buckets: None,
            })
        })
        .clone()
}

mod dispatch_wait_after_body_test;
mod engine_metrics_test;
mod histogram_families_test;
mod kv_event_lag_histogram_test;
mod metrics_help_text_test;
mod multimodal_series_test;
mod pushed_loads_test;
mod stream_cut_response_test;
mod tenant_token_metrics_test;
mod worker_request_counter_test;
mod worker_retry_backoff_histogram_test;
mod worker_series_retention_test;
