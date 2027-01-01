use std::{collections::HashSet, time::Duration};

use crate::{
    health::circuit_breaker::CircuitBreakerConfig, settings::RetryConfig, worker::ResilienceUpdate,
};

pub const DEFAULT_RETRYABLE_STATUS_CODES: &[u16] = &[408, 429, 500, 502, 503, 504];

/// Retried elsewhere but recorded as neither success nor failure by the circuit breaker; 503 stays
/// a fault by default, indistinguishable from an outage.
pub const DEFAULT_CAPACITY_STATUS_CODES: &[u16] = &[429];

/// Resilience configuration for a worker: `RouterConfig` defaults merged with
/// `WorkerSpec.resilience` overrides.
#[derive(Debug, Clone)]
pub struct ResolvedResilience {
    pub retry: RetryConfig,
    pub retry_enabled: bool,
    pub circuit_breaker_enabled: bool,
    pub retryable_status_codes: HashSet<u16>,
    pub capacity_status_codes: HashSet<u16>,
}

impl Default for ResolvedResilience {
    fn default() -> Self {
        Self {
            retry: RetryConfig::default(),
            retry_enabled: true,
            circuit_breaker_enabled: true,
            retryable_status_codes: DEFAULT_RETRYABLE_STATUS_CODES.iter().copied().collect(),
            capacity_status_codes: DEFAULT_CAPACITY_STATUS_CODES.iter().copied().collect(),
        }
    }
}

impl ResolvedResilience {
    pub(crate) fn is_retryable_status(&self, status: u16) -> bool {
        self.retryable_status_codes.contains(&status)
    }

    pub(crate) fn is_capacity_status(&self, status: u16) -> bool {
        self.capacity_status_codes.contains(&status)
    }
}

/// Bit tables of the codes below 1024; a code from 1024 up has no bit and is asked of its set.
#[derive(Clone, Debug)]
pub(crate) struct StatusTables(Option<Box<Tables>>);

#[derive(Clone, Debug, PartialEq, Eq)]
struct Tables {
    retryable: [u64; 16],
    capacity: [u64; 16],
}

static DEFAULT_TABLES: Tables = Tables {
    retryable: table_of(DEFAULT_RETRYABLE_STATUS_CODES),
    capacity: table_of(DEFAULT_CAPACITY_STATUS_CODES),
};

impl StatusTables {
    pub(crate) fn of(resilience: &ResolvedResilience) -> Self {
        let tables = Tables {
            retryable: set_table(&resilience.retryable_status_codes),
            capacity: set_table(&resilience.capacity_status_codes),
        };
        Self((tables != DEFAULT_TABLES).then(|| Box::new(tables)))
    }

    fn tables(&self) -> &Tables {
        self.0.as_deref().unwrap_or(&DEFAULT_TABLES)
    }

    pub(crate) fn is_retryable(&self, status: u16) -> Option<bool> {
        bit(&self.tables().retryable, status)
    }

    pub(crate) fn is_capacity(&self, status: u16) -> Option<bool> {
        bit(&self.tables().capacity, status)
    }
}

const fn table_of(codes: &[u16]) -> [u64; 16] {
    let mut table = [0; 16];
    let mut i = 0;
    while i < codes.len() {
        table = with_bit(table, codes[i]);
        i += 1;
    }
    table
}

fn set_table(codes: &HashSet<u16>) -> [u64; 16] {
    codes
        .iter()
        .fold([0; 16], |table, &code| with_bit(table, code))
}

const fn with_bit(mut table: [u64; 16], code: u16) -> [u64; 16] {
    let word = (code / 64) as usize;
    if word < table.len() {
        table[word] |= 1 << (code % 64);
    }
    table
}

fn bit(table: &[u64; 16], code: u16) -> Option<bool> {
    table
        .get(usize::from(code / 64))
        .map(|word| (word >> (code % 64)) & 1 == 1)
}

fn sanitize_float(
    #[cfg_attr(not(feature = "runtime"), allow(unused_variables))] field: &'static str,
    override_val: Option<f32>,
    base_val: f32,
    default_val: f32,
    valid: fn(f32) -> bool,
) -> f32 {
    if let Some(value) = override_val {
        if valid(value) {
            return value;
        }
        let fallback = if valid(base_val) {
            base_val
        } else {
            default_val
        };
        #[cfg(feature = "runtime")]
        tracing::warn!(
            field,
            rejected = %value,
            fallback = %fallback,
            "ignoring invalid per-worker retry float override"
        );
        return fallback;
    }
    if valid(base_val) {
        return base_val;
    }
    #[cfg(feature = "runtime")]
    tracing::warn!(
        field,
        rejected = %base_val,
        fallback = %default_val,
        "ignoring invalid base retry float"
    );
    default_val
}

/// Merge the router's retry and circuit-breaker defaults with a worker's overrides into its
/// resilience and circuit-breaker configs.
pub fn resolve_resilience(
    base_retry: &RetryConfig,
    base_cb: &CircuitBreakerConfig,
    base_retry_enabled: bool,
    base_cb_enabled: bool,
    overrides: &ResilienceUpdate,
) -> (ResolvedResilience, CircuitBreakerConfig) {
    let defaults = RetryConfig::default();
    let retry = RetryConfig {
        max_retries: overrides.max_retries.unwrap_or(base_retry.max_retries),
        initial_backoff_ms: overrides
            .initial_backoff_ms
            .unwrap_or(base_retry.initial_backoff_ms),
        max_backoff_ms: overrides
            .max_backoff_ms
            .unwrap_or(base_retry.max_backoff_ms),
        backoff_multiplier: sanitize_float(
            "backoff_multiplier",
            overrides.backoff_multiplier,
            base_retry.backoff_multiplier,
            defaults.backoff_multiplier,
            |v| v.is_finite() && v >= 1.0,
        ),
        jitter_factor: sanitize_float(
            "jitter_factor",
            overrides.jitter_factor,
            base_retry.jitter_factor,
            defaults.jitter_factor,
            |v| (0.0..=1.0).contains(&v),
        ),
    };

    let cb_config = CircuitBreakerConfig {
        // A worker's own `disable_circuit_breaker` works as the router's flag does: by the
        // threshold `u32::MAX`.
        failure_threshold: if overrides.disable_circuit_breaker == Some(true) {
            u32::MAX
        } else {
            overrides
                .cb_failure_threshold
                .unwrap_or(base_cb.failure_threshold)
        },
        success_threshold: overrides
            .cb_success_threshold
            .unwrap_or(base_cb.success_threshold),
        timeout_duration: overrides
            .cb_timeout_secs
            .map(Duration::from_secs)
            .unwrap_or(base_cb.timeout_duration),
        window_duration: overrides
            .cb_window_secs
            .map(Duration::from_secs)
            .unwrap_or(base_cb.window_duration),
    };

    let retry_enabled = overrides
        .disable_retry
        .map(|d| !d)
        .unwrap_or(base_retry_enabled);

    let cb_enabled = overrides
        .disable_circuit_breaker
        .map(|d| !d)
        .unwrap_or(base_cb_enabled);

    // Both sets replace their defaults wholesale; retryability goes through
    // `routers::common::retry::is_retryable_status`, which always covers 429, so
    // `retryable_status_codes` only classifies breaker failures.
    let retryable_status_codes = overrides
        .retryable_status_codes
        .as_ref()
        .map(|codes| codes.iter().copied().collect())
        .unwrap_or_else(|| DEFAULT_RETRYABLE_STATUS_CODES.iter().copied().collect());

    let capacity_status_codes = overrides
        .capacity_status_codes
        .as_ref()
        .map(|codes| codes.iter().copied().collect())
        .unwrap_or_else(|| DEFAULT_CAPACITY_STATUS_CODES.iter().copied().collect());

    let resolved = ResolvedResilience {
        retry,
        retry_enabled,
        circuit_breaker_enabled: cb_enabled,
        retryable_status_codes,
        capacity_status_codes,
    };

    (resolved, cb_config)
}

#[cfg(test)]
mod tests {
    use super::*;

    mod retry_float_sanitization;

    #[test]
    fn status_tables_of_the_default_sets_are_shared() {
        assert!(StatusTables::of(&ResolvedResilience::default()).0.is_none());

        let resilience = ResolvedResilience {
            capacity_status_codes: [429, 503].into_iter().collect(),
            ..Default::default()
        };
        assert!(StatusTables::of(&resilience).0.is_some());
    }

    #[test]
    fn test_default_resilience() {
        let resolved = ResolvedResilience::default();
        assert!(resolved.retry_enabled);
        assert!(resolved.circuit_breaker_enabled);
        assert_eq!(resolved.retryable_status_codes.len(), 6);
        assert!(resolved.retryable_status_codes.contains(&429));
        assert!(resolved.retryable_status_codes.contains(&503));
    }

    #[test]
    fn test_resolve_with_no_overrides() {
        let base_retry = RetryConfig::default();
        let base_cb = CircuitBreakerConfig::default();
        let overrides = ResilienceUpdate::default();

        let (resolved, cb_config) =
            resolve_resilience(&base_retry, &base_cb, true, true, &overrides);

        assert_eq!(resolved.retry.max_retries, base_retry.max_retries);
        assert_eq!(cb_config.failure_threshold, base_cb.failure_threshold);
        assert!(resolved.retry_enabled);
        assert!(resolved.circuit_breaker_enabled);
    }

    #[test]
    fn test_resolve_with_retry_overrides() {
        let base_retry = RetryConfig::default();
        let base_cb = CircuitBreakerConfig::default();
        let overrides = ResilienceUpdate {
            max_retries: Some(10),
            initial_backoff_ms: Some(200),
            ..Default::default()
        };

        let (resolved, _) = resolve_resilience(&base_retry, &base_cb, true, true, &overrides);

        assert_eq!(resolved.retry.max_retries, 10);
        assert_eq!(resolved.retry.initial_backoff_ms, 200);
        assert_eq!(resolved.retry.max_backoff_ms, base_retry.max_backoff_ms);
    }

    #[test]
    fn test_resolve_disable_retry() {
        let base_retry = RetryConfig::default();
        let base_cb = CircuitBreakerConfig::default();
        let overrides = ResilienceUpdate {
            disable_retry: Some(true),
            ..Default::default()
        };

        let (resolved, _) = resolve_resilience(&base_retry, &base_cb, true, true, &overrides);

        assert!(!resolved.retry_enabled);
    }

    #[test]
    fn test_resolve_worker_enables_when_router_disables() {
        let base_retry = RetryConfig::default();
        let base_cb = CircuitBreakerConfig::default();
        let overrides = ResilienceUpdate {
            disable_retry: Some(false),
            ..Default::default()
        };

        let (resolved, _) = resolve_resilience(&base_retry, &base_cb, false, true, &overrides);

        assert!(resolved.retry_enabled);
    }

    #[test]
    fn test_resolve_custom_retryable_codes() {
        let base_retry = RetryConfig::default();
        let base_cb = CircuitBreakerConfig::default();
        let overrides = ResilienceUpdate {
            retryable_status_codes: Some(vec![502, 503]),
            ..Default::default()
        };

        let (resolved, _) = resolve_resilience(&base_retry, &base_cb, true, true, &overrides);

        assert_eq!(resolved.retryable_status_codes.len(), 2);
        assert!(resolved.retryable_status_codes.contains(&502));
        assert!(resolved.retryable_status_codes.contains(&503));
        assert!(!resolved.retryable_status_codes.contains(&429));
    }

    #[test]
    fn test_resolve_cb_overrides() {
        let base_retry = RetryConfig::default();
        let base_cb = CircuitBreakerConfig::default();
        let overrides = ResilienceUpdate {
            cb_failure_threshold: Some(15),
            cb_timeout_secs: Some(90),
            ..Default::default()
        };

        let (_, cb_config) = resolve_resilience(&base_retry, &base_cb, true, true, &overrides);

        assert_eq!(cb_config.failure_threshold, 15);
        assert_eq!(cb_config.timeout_duration, Duration::from_secs(90));
        assert_eq!(cb_config.success_threshold, base_cb.success_threshold);
    }

    #[test]
    fn a_worker_with_its_breaker_disabled_keeps_its_circuit_closed() {
        let overrides = ResilienceUpdate {
            disable_circuit_breaker: Some(true),
            cb_failure_threshold: Some(2),
            ..Default::default()
        };

        let (_, cb_config) = resolve_resilience(
            &RetryConfig::default(),
            &CircuitBreakerConfig::default(),
            true,
            true,
            &overrides,
        );

        assert_eq!(
            cb_config.failure_threshold,
            u32::MAX,
            "a worker with its breaker disabled got a threshold its failures reach"
        );
    }

    #[test]
    fn capacity_codes_default_to_429_only() {
        let resolved = ResolvedResilience::default();
        assert!(resolved.capacity_status_codes.contains(&429));
        assert_eq!(resolved.capacity_status_codes.len(), 1);
        assert!(!resolved.capacity_status_codes.contains(&503));
        assert!(resolved.retryable_status_codes.contains(&503));
    }

    #[test]
    fn capacity_codes_override_replaces_default() {
        // The override omits the default 429 so this pins replacement, not union.
        let overrides = ResilienceUpdate {
            capacity_status_codes: Some(vec![503]),
            ..Default::default()
        };
        let (resolved, _cb) = resolve_resilience(
            &RetryConfig::default(),
            &CircuitBreakerConfig::default(),
            true,
            true,
            &overrides,
        );
        assert!(resolved.capacity_status_codes.contains(&503));
        assert!(!resolved.capacity_status_codes.contains(&429));
        assert_eq!(resolved.capacity_status_codes.len(), 1);
    }
}
