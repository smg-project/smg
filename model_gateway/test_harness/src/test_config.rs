use smg::config::{
    CircuitBreakerConfig, ManualAssignmentMode, PolicyConfig, RetryConfig, RouterConfig,
};

use super::mock_worker::{HealthStatus, MockWorkerConfig, WorkerType};

pub mod defaults {
    pub const HOST: &str = "127.0.0.1";
    pub const MAX_PAYLOAD_SIZE: usize = 256 * 1024 * 1024; // 256MB
    pub const REQUEST_TIMEOUT_SECS: u64 = 600;
    pub const WORKER_STARTUP_TIMEOUT_SECS: u64 = 5;
    pub const WORKER_STARTUP_CHECK_INTERVAL_SECS: u64 = 1;
    pub const MAX_CONCURRENT_REQUESTS: i32 = 64;
    pub const QUEUE_TIMEOUT_SECS: u64 = 60;
}

/// Test mock workers don't expose real health endpoints, so health checks are disabled by default;
/// tests exercising Pending/NotReady/Failed set `disable_health_check = false` afterwards.
fn apply_test_defaults(mut config: RouterConfig) -> RouterConfig {
    config.health_check.disable_health_check = true;
    config
}

pub struct TestRouterConfig;

impl TestRouterConfig {
    pub fn round_robin(port: u16) -> RouterConfig {
        apply_test_defaults(
            RouterConfig::builder()
                .regular_mode(vec![])
                .round_robin_policy()
                .host(defaults::HOST)
                .port(port)
                .max_payload_size(defaults::MAX_PAYLOAD_SIZE)
                .request_timeout_secs(defaults::REQUEST_TIMEOUT_SECS)
                .worker_startup_timeout_secs(defaults::WORKER_STARTUP_TIMEOUT_SECS)
                .worker_startup_check_interval_secs(defaults::WORKER_STARTUP_CHECK_INTERVAL_SECS)
                .max_concurrent_requests(defaults::MAX_CONCURRENT_REQUESTS)
                .queue_timeout_secs(defaults::QUEUE_TIMEOUT_SECS)
                .build_unchecked(),
        )
    }

    pub fn random(port: u16) -> RouterConfig {
        apply_test_defaults(
            RouterConfig::builder()
                .regular_mode(vec![])
                .random_policy()
                .host(defaults::HOST)
                .port(port)
                .max_payload_size(defaults::MAX_PAYLOAD_SIZE)
                .request_timeout_secs(defaults::REQUEST_TIMEOUT_SECS)
                .worker_startup_timeout_secs(defaults::WORKER_STARTUP_TIMEOUT_SECS)
                .worker_startup_check_interval_secs(defaults::WORKER_STARTUP_CHECK_INTERVAL_SECS)
                .max_concurrent_requests(defaults::MAX_CONCURRENT_REQUESTS)
                .queue_timeout_secs(defaults::QUEUE_TIMEOUT_SECS)
                .build_unchecked(),
        )
    }

    pub fn cache_aware(port: u16) -> RouterConfig {
        apply_test_defaults(
            RouterConfig::builder()
                .regular_mode(vec![])
                .cache_aware_policy(
                    0.5,  // cache_threshold
                    32,   // balance_abs_threshold
                    1.5,  // balance_rel_threshold
                    60,   // eviction_interval_secs
                    1000, // max_tree_size
                )
                .host(defaults::HOST)
                .port(port)
                .max_payload_size(defaults::MAX_PAYLOAD_SIZE)
                .request_timeout_secs(defaults::REQUEST_TIMEOUT_SECS)
                .worker_startup_timeout_secs(defaults::WORKER_STARTUP_TIMEOUT_SECS)
                .worker_startup_check_interval_secs(defaults::WORKER_STARTUP_CHECK_INTERVAL_SECS)
                .max_concurrent_requests(defaults::MAX_CONCURRENT_REQUESTS)
                .queue_timeout_secs(defaults::QUEUE_TIMEOUT_SECS)
                .build_unchecked(),
        )
    }

    pub fn power_of_two(port: u16) -> RouterConfig {
        apply_test_defaults(
            RouterConfig::builder()
                .regular_mode(vec![])
                .power_of_two_policy()
                .host(defaults::HOST)
                .port(port)
                .max_payload_size(defaults::MAX_PAYLOAD_SIZE)
                .request_timeout_secs(defaults::REQUEST_TIMEOUT_SECS)
                .worker_startup_timeout_secs(defaults::WORKER_STARTUP_TIMEOUT_SECS)
                .worker_startup_check_interval_secs(defaults::WORKER_STARTUP_CHECK_INTERVAL_SECS)
                .max_concurrent_requests(defaults::MAX_CONCURRENT_REQUESTS)
                .queue_timeout_secs(defaults::QUEUE_TIMEOUT_SECS)
                .build_unchecked(),
        )
    }

    pub fn prefix_hash(port: u16, prefix_token_count: usize) -> RouterConfig {
        apply_test_defaults(
            RouterConfig::builder()
                .regular_mode(vec![])
                .policy(PolicyConfig::PrefixHash {
                    prefix_token_count,
                    load_factor: 1.25,
                    balance_abs_threshold: 10,
                    cache_boundaries: vec![],
                })
                .host(defaults::HOST)
                .port(port)
                .max_payload_size(defaults::MAX_PAYLOAD_SIZE)
                .request_timeout_secs(defaults::REQUEST_TIMEOUT_SECS)
                .worker_startup_timeout_secs(defaults::WORKER_STARTUP_TIMEOUT_SECS)
                .worker_startup_check_interval_secs(defaults::WORKER_STARTUP_CHECK_INTERVAL_SECS)
                .max_concurrent_requests(defaults::MAX_CONCURRENT_REQUESTS)
                .queue_timeout_secs(defaults::QUEUE_TIMEOUT_SECS)
                .build_unchecked(),
        )
    }

    pub fn manual(port: u16) -> RouterConfig {
        Self::manual_with_mode(port, ManualAssignmentMode::Random)
    }

    pub fn manual_min_group(port: u16) -> RouterConfig {
        Self::manual_with_mode(port, ManualAssignmentMode::MinGroup)
    }

    pub fn manual_with_mode(port: u16, assignment_mode: ManualAssignmentMode) -> RouterConfig {
        apply_test_defaults(
            RouterConfig::builder()
                .regular_mode(vec![])
                .policy(PolicyConfig::Manual {
                    eviction_interval_secs: 60,
                    max_idle_secs: 3600,
                    assignment_mode,
                })
                .host(defaults::HOST)
                .port(port)
                .max_payload_size(defaults::MAX_PAYLOAD_SIZE)
                .request_timeout_secs(defaults::REQUEST_TIMEOUT_SECS)
                .worker_startup_timeout_secs(defaults::WORKER_STARTUP_TIMEOUT_SECS)
                .worker_startup_check_interval_secs(defaults::WORKER_STARTUP_CHECK_INTERVAL_SECS)
                .max_concurrent_requests(defaults::MAX_CONCURRENT_REQUESTS)
                .queue_timeout_secs(defaults::QUEUE_TIMEOUT_SECS)
                .build_unchecked(),
        )
    }

    pub fn with_concurrency(port: u16, max_concurrent: i32) -> RouterConfig {
        apply_test_defaults(
            RouterConfig::builder()
                .regular_mode(vec![])
                .round_robin_policy()
                .host(defaults::HOST)
                .port(port)
                .max_payload_size(defaults::MAX_PAYLOAD_SIZE)
                .request_timeout_secs(defaults::REQUEST_TIMEOUT_SECS)
                .worker_startup_timeout_secs(defaults::WORKER_STARTUP_TIMEOUT_SECS)
                .worker_startup_check_interval_secs(defaults::WORKER_STARTUP_CHECK_INTERVAL_SECS)
                .max_concurrent_requests(max_concurrent)
                .queue_timeout_secs(defaults::QUEUE_TIMEOUT_SECS)
                .build_unchecked(),
        )
    }

    pub fn with_payload_limit(port: u16, max_payload_size: usize) -> RouterConfig {
        apply_test_defaults(
            RouterConfig::builder()
                .regular_mode(vec![])
                .round_robin_policy()
                .host(defaults::HOST)
                .port(port)
                .max_payload_size(max_payload_size)
                .request_timeout_secs(defaults::REQUEST_TIMEOUT_SECS)
                .worker_startup_timeout_secs(defaults::WORKER_STARTUP_TIMEOUT_SECS)
                .worker_startup_check_interval_secs(defaults::WORKER_STARTUP_CHECK_INTERVAL_SECS)
                .max_concurrent_requests(defaults::MAX_CONCURRENT_REQUESTS)
                .queue_timeout_secs(defaults::QUEUE_TIMEOUT_SECS)
                .build_unchecked(),
        )
    }

    pub fn with_short_timeouts(port: u16) -> RouterConfig {
        apply_test_defaults(
            RouterConfig::builder()
                .regular_mode(vec![])
                .round_robin_policy()
                .host(defaults::HOST)
                .port(port)
                .max_payload_size(defaults::MAX_PAYLOAD_SIZE)
                .request_timeout_secs(5)
                .worker_startup_timeout_secs(2)
                .worker_startup_check_interval_secs(1)
                .max_concurrent_requests(defaults::MAX_CONCURRENT_REQUESTS)
                .queue_timeout_secs(5)
                .build_unchecked(),
        )
    }

    pub fn round_robin_with_retry(port: u16, retry_config: RetryConfig) -> RouterConfig {
        apply_test_defaults(
            RouterConfig::builder()
                .regular_mode(vec![])
                .round_robin_policy()
                .host(defaults::HOST)
                .port(port)
                .max_payload_size(defaults::MAX_PAYLOAD_SIZE)
                .request_timeout_secs(defaults::REQUEST_TIMEOUT_SECS)
                .worker_startup_timeout_secs(defaults::WORKER_STARTUP_TIMEOUT_SECS)
                .worker_startup_check_interval_secs(defaults::WORKER_STARTUP_CHECK_INTERVAL_SECS)
                .max_concurrent_requests(defaults::MAX_CONCURRENT_REQUESTS)
                .queue_timeout_secs(defaults::QUEUE_TIMEOUT_SECS)
                .retry_config(retry_config)
                .build_unchecked(),
        )
    }

    pub fn round_robin_with_circuit_breaker(
        port: u16,
        circuit_breaker: CircuitBreakerConfig,
    ) -> RouterConfig {
        apply_test_defaults(
            RouterConfig::builder()
                .regular_mode(vec![])
                .round_robin_policy()
                .host(defaults::HOST)
                .port(port)
                .max_payload_size(defaults::MAX_PAYLOAD_SIZE)
                .request_timeout_secs(defaults::REQUEST_TIMEOUT_SECS)
                .worker_startup_timeout_secs(defaults::WORKER_STARTUP_TIMEOUT_SECS)
                .worker_startup_check_interval_secs(defaults::WORKER_STARTUP_CHECK_INTERVAL_SECS)
                .max_concurrent_requests(defaults::MAX_CONCURRENT_REQUESTS)
                .queue_timeout_secs(defaults::QUEUE_TIMEOUT_SECS)
                .circuit_breaker_config(circuit_breaker)
                .build_unchecked(),
        )
    }

    pub fn round_robin_with_reliability(
        port: u16,
        retry_config: RetryConfig,
        circuit_breaker: CircuitBreakerConfig,
    ) -> RouterConfig {
        apply_test_defaults(
            RouterConfig::builder()
                .regular_mode(vec![])
                .round_robin_policy()
                .host(defaults::HOST)
                .port(port)
                .max_payload_size(defaults::MAX_PAYLOAD_SIZE)
                .request_timeout_secs(defaults::REQUEST_TIMEOUT_SECS)
                .worker_startup_timeout_secs(defaults::WORKER_STARTUP_TIMEOUT_SECS)
                .worker_startup_check_interval_secs(defaults::WORKER_STARTUP_CHECK_INTERVAL_SECS)
                .max_concurrent_requests(defaults::MAX_CONCURRENT_REQUESTS)
                .queue_timeout_secs(defaults::QUEUE_TIMEOUT_SECS)
                .retry_config(retry_config)
                .circuit_breaker_config(circuit_breaker)
                .build_unchecked(),
        )
    }
}

pub struct TestWorkerConfig;

impl TestWorkerConfig {
    pub fn healthy(port: u16) -> MockWorkerConfig {
        MockWorkerConfig {
            port,
            worker_type: WorkerType::Regular,
            health_status: HealthStatus::Healthy,
            response_delay_ms: 0,
            fail_rate: 0.0,
        }
    }

    pub fn healthy_workers(start_port: u16, count: u16) -> Vec<MockWorkerConfig> {
        (0..count).map(|i| Self::healthy(start_port + i)).collect()
    }

    pub fn unhealthy(port: u16) -> MockWorkerConfig {
        MockWorkerConfig {
            port,
            worker_type: WorkerType::Regular,
            health_status: HealthStatus::Unhealthy,
            response_delay_ms: 0,
            fail_rate: 0.0,
        }
    }

    pub fn slow(port: u16, delay_ms: u64) -> MockWorkerConfig {
        MockWorkerConfig {
            port,
            worker_type: WorkerType::Regular,
            health_status: HealthStatus::Healthy,
            response_delay_ms: delay_ms,
            fail_rate: 0.0,
        }
    }

    pub fn slow_workers(start_port: u16, count: u16, delay_ms: u64) -> Vec<MockWorkerConfig> {
        (0..count)
            .map(|i| Self::slow(start_port + i, delay_ms))
            .collect()
    }

    pub fn flaky(port: u16, fail_rate: f32) -> MockWorkerConfig {
        MockWorkerConfig {
            port,
            worker_type: WorkerType::Regular,
            health_status: HealthStatus::Healthy,
            response_delay_ms: 0,
            fail_rate,
        }
    }

    pub fn decode(port: u16) -> MockWorkerConfig {
        MockWorkerConfig {
            port,
            worker_type: WorkerType::Decode,
            health_status: HealthStatus::Healthy,
            response_delay_ms: 0,
            fail_rate: 0.0,
        }
    }

    pub fn prefill(port: u16) -> MockWorkerConfig {
        MockWorkerConfig {
            port,
            worker_type: WorkerType::Prefill,
            health_status: HealthStatus::Healthy,
            response_delay_ms: 0,
            fail_rate: 0.0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_round_robin_config() {
        let config = TestRouterConfig::round_robin(3000);
        assert_eq!(config.port, 3000);
    }

    #[test]
    fn test_healthy_workers() {
        let workers = TestWorkerConfig::healthy_workers(8000, 3);
        assert_eq!(workers.len(), 3);
        assert_eq!(workers[0].port, 8000);
        assert_eq!(workers[1].port, 8001);
        assert_eq!(workers[2].port, 8002);
    }
}
