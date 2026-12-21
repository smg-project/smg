use std::collections::HashMap;

use serde::{Deserialize, Serialize};

#[cfg(feature = "runtime")]
use crate::health::circuit_breaker::CircuitBreakerConfig;
use crate::{
    health::overload::OverloadThresholds,
    worker::{HealthCheckConfig, OverloadUpdate, WorkerSpec, WorkerType},
};

/// Mesh-imported workers are never removed under any scope: their owner manages them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnhealthyRemovalScope {
    Disabled,
    /// The workers a discovery provider registered, which it registers again
    /// once their engine returns. Static and API-added workers stay.
    DiscoveryOwned,
    /// Includes static and API-added workers, though nothing re-adds those.
    AllLocal,
}

/// How strictly PD placement pairs a prefill with a decode on their KV transfer protocol.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, Default, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum PdPairingMode {
    /// The gRPC wire still keeps two known runtimes apart, since its requests are in the runtime's
    /// own message type.
    Off,
    #[default]
    Lenient,
    Strict,
}

impl PdPairingMode {
    /// Number of modes, for per-mode caches.
    pub const COUNT: usize = 3;

    /// A dense index for per-mode caches.
    pub const fn index(self) -> usize {
        match self {
            Self::Off => 0,
            Self::Lenient => 1,
            Self::Strict => 2,
        }
    }

    /// Parse the CLI spelling (`off` / `lenient` / `strict`).
    pub fn parse(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "off" => Some(Self::Off),
            "lenient" => Some(Self::Lenient),
            "strict" => Some(Self::Strict),
            _ => None,
        }
    }

    /// The CLI spelling.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Lenient => "lenient",
            Self::Strict => "strict",
        }
    }
}

/// The default per-stage silence bound of a ZMQ engine's startup handshake: an hour, since it alone
/// covers the engine's init between HELLO and READY.
pub const DEFAULT_ZMQ_STARTUP_TIMEOUT_SECS: u64 = 3600;

/// Default consecutive request failures before a worker's circuit breaker opens.
pub const DEFAULT_CB_FAILURE_THRESHOLD: u32 = 10;
/// Default consecutive half-open successes needed to close a worker's circuit breaker.
pub const DEFAULT_CB_SUCCESS_THRESHOLD: u32 = 3;
/// Default seconds an open circuit breaker waits before attempting half-open.
pub const DEFAULT_CB_TIMEOUT_DURATION_SECS: u64 = 60;
/// Default seconds after a closed circuit breaker's last failure past which its next failure starts
/// a new streak.
pub const DEFAULT_CB_WINDOW_DURATION_SECS: u64 = 120;

/// Default seconds a single worker health probe may take.
pub const DEFAULT_HEALTH_CHECK_TIMEOUT_SECS: u64 = 5;
/// Default seconds between periodic health probes of a worker.
pub const DEFAULT_HEALTH_CHECK_INTERVAL_SECS: u64 = 60;
/// Default consecutive passing probes before a NotReady or Failed worker returns to Ready.
pub const DEFAULT_HEALTH_SUCCESS_THRESHOLD: u32 = 2;
/// Default consecutive failing probes before a Ready worker leaves rotation.
pub const DEFAULT_HEALTH_FAILURE_THRESHOLD: u32 = 3;
/// Default seconds to keep a Ready worker in Draining before removal.
pub const DEFAULT_DRAIN_SETTLE_SECS: u64 = 5;

/// Retry configuration for request handling.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RetryConfig {
    pub max_retries: u32,
    pub initial_backoff_ms: u64,
    pub max_backoff_ms: u64,
    pub backoff_multiplier: f32,
    /// D' = D * (1 + U[-j, +j]) where j is jitter factor
    #[serde(default = "default_retry_jitter_factor")]
    pub jitter_factor: f32,
}

impl Default for RetryConfig {
    fn default() -> Self {
        Self {
            max_retries: 5,
            initial_backoff_ms: 50,
            max_backoff_ms: 30000,
            backoff_multiplier: 1.5,
            jitter_factor: 0.2,
        }
    }
}

fn default_retry_jitter_factor() -> f32 {
    0.2
}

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

/// Whether a disaggregated role registers a worker for each routable DP rank.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RoleDpAwareness {
    pub prefill: bool,
    pub decode: bool,
    pub encode: bool,
}

impl Default for RoleDpAwareness {
    fn default() -> Self {
        Self {
            prefill: true,
            decode: true,
            encode: true,
        }
    }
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
