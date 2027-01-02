use std::time::Duration;

use smg_worker::{
    connection::http_client::WorkerHttpClientSettings,
    health::{
        circuit_breaker::CircuitBreakerConfig, liveness::Budgets, overload::OverloadThresholds,
    },
    identity::basic::ConnectionMode,
    settings::{RegistrationSettings, RoleDpAwareness},
};

use super::types::{RouterConfig, RoutingMode};

impl RouterConfig {
    /// A follower reads the controller's list; it does not manage the registrations.
    pub(crate) fn manages_regular_http_workers(&self) -> bool {
        self.connection_mode == ConnectionMode::Http
            && matches!(self.mode, RoutingMode::Regular { .. })
            && !self.enable_igw
            && self.grand_central_address.is_none()
    }

    /// Budget the registration step for the policy owner selected by configuration.
    pub(crate) fn worker_url_cleanup_wait(&self) -> Option<Duration> {
        self.worker_url_cleanup_wait_for(!self.engine_decides())
    }

    /// Only classic policies evict URL-keyed state. An injected policy registry
    /// can differ from the configured one.
    pub(crate) fn worker_url_cleanup_wait_for(&self, classic: bool) -> Option<Duration> {
        (self.manages_regular_http_workers() && classic).then_some(Duration::from_secs(300))
    }

    /// `None` where Grand Central places the requests: the policy's load limits judge overload
    /// there, so a worker's own `overload` block is not read.
    pub fn worker_overload_thresholds(&self) -> Option<OverloadThresholds> {
        if self.engine_decides() {
            return None;
        }
        if !self.worker_overload_protection {
            return Some(OverloadThresholds::default());
        }
        Some(OverloadThresholds {
            waiting_requests: self.worker_overload_waiting_requests,
            token_usage: self.worker_overload_token_usage,
        })
    }

    /// The worker liveness budgets of this configuration: the stall, wedge and stale thresholds and
    /// the warm-up settings.
    pub fn worker_liveness_budgets(&self) -> Budgets {
        Budgets {
            stall: Duration::from_secs(self.worker_stall_secs),
            wedge: Duration::from_secs(self.worker_wedge_secs),
            stale: Duration::from_secs(self.worker_stale_secs),
            warmup_secs: Duration::from_secs(self.worker_warmup_secs),
            warmup_share: self.worker_warmup_share,
            warmup_blocks: self.worker_warmup_blocks,
            warmup_thin_ratio: self.worker_warmup_thin_ratio,
            warmup_divert_every: self.worker_warmup_divert_every,
        }
    }

    /// What every worker-directed HTTP client takes from this configuration: the TLS material, the
    /// HTTP/2 tuning switch and the two timeouts a worker's own pool settings may replace.
    pub fn worker_http_client_settings(&self) -> WorkerHttpClientSettings {
        WorkerHttpClientSettings {
            client_identity: self.client_identity.clone(),
            ca_certificates: self.ca_certificates.clone(),
            upstream_http2: self.upstream_http2,
            request_timeout_secs: self.request_timeout_secs,
            pool_idle_timeout_secs: self.upstream_pool_idle_timeout_secs,
        }
    }

    /// The gateway did not write the controller's list, so it presents its client identity to no
    /// worker of it.
    pub fn followed_worker_http_client_settings(&self) -> WorkerHttpClientSettings {
        WorkerHttpClientSettings {
            client_identity: None,
            ..self.worker_http_client_settings()
        }
    }

    /// The settings the worker's detection and creation steps read.
    pub fn registration_settings(&self) -> RegistrationSettings {
        let breaker = self.effective_circuit_breaker_config();
        RegistrationSettings {
            dp_awareness: RoleDpAwareness {
                prefill: self.prefill_dp_aware,
                decode: self.decode_dp_aware,
                encode: self.encode_dp_aware,
            },
            upstream_http2: self.upstream_http2,
            health_check_timeout_secs: self.health_check.timeout_secs,
            startup_timeout_secs: self.worker_startup_timeout_secs,
            startup_delay_secs: self.worker_startup_delay_secs,
            startup_check_interval_secs: self.worker_startup_check_interval_secs,
            model_path: self.model_path.clone(),
            model_aliases: self.model_aliases.clone(),
            retry: self.effective_retry_config(),
            retries_enabled: !self.disable_retries,
            circuit_breaker: CircuitBreakerConfig {
                failure_threshold: breaker.failure_threshold,
                success_threshold: breaker.success_threshold,
                timeout_duration: Duration::from_secs(breaker.timeout_duration_secs),
                window_duration: Duration::from_secs(breaker.window_duration_secs),
            },
            circuit_breaker_enabled: !self.disable_circuit_breaker,
            overload_defaults: self.worker_overload_thresholds(),
            health: self.health_check.to_protocol_config(),
            health_endpoint: self.health_check.endpoint.clone(),
            zmq_startup_timeout_secs: self.zmq_startup_timeout_secs,
            request_timeout_secs: self.request_timeout_secs,
        }
    }
}

#[cfg(test)]
#[path = "../../tests/unit/config/worker_settings/tests.rs"]
mod tests;
