use std::collections::HashMap;

#[doc(inline)]
pub use smg_worker_types::settings::*;

#[cfg(feature = "runtime")]
use crate::health::circuit_breaker::CircuitBreakerConfig;
use crate::{
    health::overload::OverloadThresholds,
    worker::{HealthCheckConfig, OverloadUpdate, WorkerSpec, WorkerType},
};

/// What a host fixes for every worker registration it runs, read once from its own configuration.
#[derive(Debug, Clone, PartialEq)]
pub struct RegistrationSettings {
    pub dp_awareness: RoleDpAwareness,
    pub upstream_http2: bool,
    pub health_check_timeout_secs: u64,
    pub startup_timeout_secs: u64,
    pub startup_delay_secs: u64,
    pub startup_check_interval_secs: u64,
    pub model_path: Option<String>,
    pub model_aliases: HashMap<String, String>,
    pub retry: RetryConfig,
    pub retries_enabled: bool,
    #[cfg(feature = "runtime")]
    pub circuit_breaker: CircuitBreakerConfig,
    pub circuit_breaker_enabled: bool,
    /// `None` where the host's routing policy judges overload: the worker then carries no
    /// threshold, and its own `overload` block is dropped.
    pub overload_defaults: Option<OverloadThresholds>,
    pub health: HealthCheckConfig,
    pub health_endpoint: String,
    pub zmq_startup_timeout_secs: u64,
    /// Request timeout used for the ZMQ link when the worker has none of its own.
    pub request_timeout_secs: u64,
}

impl RegistrationSettings {
    /// The spec's overload update over the host's default thresholds, or empty ones where the
    /// host's routing policy judges overload.
    pub fn overload_for(&self, spec: &WorkerSpec) -> (OverloadUpdate, OverloadThresholds) {
        if let Some(defaults) = self.overload_defaults {
            return (spec.overload, defaults);
        }
        #[cfg(feature = "runtime")]
        if !spec.overload.is_empty() {
            tracing::warn!(
                worker_url = %spec.redacted_url(),
                "ignoring worker overload thresholds under Grand Central. Set load_limits in the policy admission"
            );
        }
        Default::default()
    }

    /// Whether a worker of `role` registers one worker per routable DP rank; always for `Regular`.
    pub fn dp_aware_for(&self, role: WorkerType) -> bool {
        match role {
            WorkerType::Regular => true,
            WorkerType::Prefill => self.dp_awareness.prefill,
            WorkerType::Decode => self.dp_awareness.decode,
            WorkerType::Encode => self.dp_awareness.encode,
        }
    }
}
