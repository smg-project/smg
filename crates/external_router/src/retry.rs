use std::time::Duration;

use axum::{http::StatusCode, response::Response};
use rand::RngExt;
use tracing::debug;

use crate::{error::gateway_timeout, RetryConfig};

pub fn is_retryable_status(status: StatusCode) -> bool {
    matches!(
        status,
        StatusCode::REQUEST_TIMEOUT
            | StatusCode::TOO_MANY_REQUESTS
            | StatusCode::INTERNAL_SERVER_ERROR
            | StatusCode::BAD_GATEWAY
            | StatusCode::SERVICE_UNAVAILABLE
            | StatusCode::GATEWAY_TIMEOUT
    )
}

/// Marks a response terminal for the retry layer regardless of status, for causes that cannot clear
/// inside a backoff window (the load-shed 503).
#[derive(Debug, Clone, Copy)]
pub struct NonRetryable;

/// Marks `response` terminal for [`is_retryable_response`].
pub fn mark_non_retryable(response: &mut Response) {
    response.extensions_mut().insert(NonRetryable);
}

/// The same code on every path, so a client keys on one code whatever the transport.
pub const REQUEST_TIMEOUT_CODE: &str = "call_upstream_timeout";

/// Not a connect timeout nor an OS-level timeout below the client; under a 1 s request timeout the
/// connect and request timers race, and a dark host may read as the request's own.
pub fn is_request_timeout(error: &reqwest::Error) -> bool {
    if !error.is_timeout() || error.is_connect() {
        return false;
    }
    let mut cause = std::error::Error::source(error);
    while let Some(err) = cause {
        if err
            .downcast_ref::<std::io::Error>()
            .is_some_and(|io| io.kind() == std::io::ErrorKind::TimedOut)
        {
            return false;
        }
        cause = err.source();
    }
    true
}

/// A replay would run the work again on another worker and hold the client for a second timeout.
pub fn request_timeout_response(message: impl Into<String>) -> Response {
    let mut response = gateway_timeout(REQUEST_TIMEOUT_CODE, message);
    mark_non_retryable(&mut response);
    response
}

/// `should_retry` predicates should call this: `is_retryable_status` cannot see the `NonRetryable`
/// marker and would retry a shed.
pub fn is_retryable_response(response: &Response) -> bool {
    response.extensions().get::<NonRetryable>().is_none() && is_retryable_status(response.status())
}

#[derive(Debug, Clone)]
pub struct BackoffCalculator;

impl BackoffCalculator {
    /// The backoff after attempt `attempt` (0-based): exponential, capped at `max_backoff_ms`, then
    /// jittered.
    pub fn calculate_delay(config: &RetryConfig, attempt: u32) -> Duration {
        let pow = config.backoff_multiplier.powi(attempt as i32);
        let delay_ms = ((config.initial_backoff_ms as f32 * pow) as u64).min(config.max_backoff_ms);

        let jitter = config.jitter_factor.clamp(0.0, 1.0);
        if jitter > 0.0 {
            let mut rng = rand::rng();
            let jitter_scale: f32 = rng.random_range(-jitter..=jitter);
            let jitter_ms = (delay_ms as f32 * jitter_scale)
                .round()
                .max(-(delay_ms as f32));
            let adjusted = (delay_ms as i64 + jitter_ms as i64).max(0) as u64;
            return Duration::from_millis(adjusted);
        }

        Duration::from_millis(delay_ms)
    }
}

#[derive(Debug, thiserror::Error)]
pub enum RetryError {
    #[error("maximum retry attempts exceeded")]
    MaxRetriesExceeded,
}

#[derive(Debug, Clone, Default)]
pub struct RetryExecutor;

impl RetryExecutor {
    /// Runs `operation`, given the attempt index, up to `max_retries` times in all (at least once)
    /// with backoff between tries; `Err` once every try failed.
    pub async fn execute_with_retry<F, Fut, T>(
        config: &RetryConfig,
        mut operation: F,
    ) -> Result<T, RetryError>
    where
        F: FnMut(u32) -> Fut,
        Fut: std::future::Future<Output = Result<T, ()>>,
    {
        let max = config.max_retries.max(1);
        let mut attempt: u32 = 0;
        loop {
            if let Ok(val) = operation(attempt).await {
                return Ok(val);
            }
            let is_last = attempt + 1 >= max;
            if is_last {
                return Err(RetryError::MaxRetriesExceeded);
            }
            let delay = BackoffCalculator::calculate_delay(config, attempt);
            attempt += 1;
            tokio::time::sleep(delay).await;
        }
    }

    /// Executes an operation that returns an HTTP `Response`, with retries and backoff.
    pub async fn execute_response_with_retry<Op, Fut, ShouldRetry, OnBackoff, OnExhausted>(
        config: &RetryConfig,
        mut operation: Op,
        should_retry: ShouldRetry,
        on_backoff: OnBackoff,
        mut on_exhausted: OnExhausted,
    ) -> Response
    where
        Op: FnMut(u32) -> Fut,
        Fut: std::future::Future<Output = Response>,
        ShouldRetry: Fn(&Response, u32) -> bool,
        OnBackoff: Fn(Duration, u32),
        OnExhausted: FnMut(),
    {
        let max = config.max_retries.max(1);

        let mut attempt: u32 = 0;
        loop {
            let response = operation(attempt).await;
            let is_last = attempt + 1 >= max;

            if !should_retry(&response, attempt) {
                return response;
            }

            if is_last {
                on_exhausted();
                return response;
            }

            // The next attempt does not own the discarded worker's body, relay or permits.
            drop(response);
            let next_attempt = attempt + 1;
            let delay = BackoffCalculator::calculate_delay(config, attempt);
            debug!(
                attempt = attempt,
                next_attempt = next_attempt,
                delay_ms = delay.as_millis() as u64,
                "Retry backoff"
            );
            on_backoff(delay, next_attempt);
            tokio::time::sleep(delay).await;

            attempt = next_attempt;
        }
    }
}

#[cfg(test)]
#[path = "../tests/unit/retry/tests.rs"]
mod tests;
