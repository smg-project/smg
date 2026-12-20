//! The deadline of one request to a worker; when it passes the stream is dropped, which sends the
//! abort. Nothing goes on the wire: the worker learns of it only through the abort.

use std::time::Duration;

use tokio::time::Instant;
use tonic::{metadata::MetadataValue, Code, Status};

/// Marks the gateway's own timeout status apart from a worker's; its value is the timeout in whole
/// seconds.
const REQUEST_TIMEOUT_METADATA_KEY: &str = "smg-request-timeout";

/// The deadline of one request to a worker: `timeout` after its dispatch.
#[derive(Clone, Copy, Debug)]
pub struct RequestDeadline {
    at: Instant,
    timeout: Duration,
}

impl RequestDeadline {
    /// The deadline `timeout` from now; one the clock cannot add lies a year out.
    #[must_use]
    pub fn after(timeout: Duration) -> Self {
        Self::after_from(Instant::now(), timeout)
    }

    /// The deadline `timeout` after `dispatched`; one the clock cannot add lies a year out.
    #[must_use]
    pub fn after_from(dispatched: Instant, timeout: Duration) -> Self {
        let at = dispatched.checked_add(timeout).unwrap_or_else(far_future);
        Self { at, timeout }
    }

    /// The instant the deadline passes.
    #[must_use]
    pub fn at(self) -> Instant {
        self.at
    }

    /// The timeout the deadline was made from.
    #[must_use]
    pub fn timeout(self) -> Duration {
        self.timeout
    }

    /// The status a request ends with when its deadline passes: a `DEADLINE_EXCEEDED` of the
    /// gateway's own, marked as such (see [`is_request_timeout`]).
    #[must_use]
    pub fn status(self) -> Status {
        let mut status = Status::deadline_exceeded(format!(
            "request timed out after {:?}: the worker did not finish it within the request timeout",
            self.timeout
        ));
        if let Ok(value) = MetadataValue::try_from(self.timeout.as_secs().to_string()) {
            status
                .metadata_mut()
                .insert(REQUEST_TIMEOUT_METADATA_KEY, value);
        }
        status
    }
}

/// Whether `status` is the gateway's own request timeout and not a worker's `DEADLINE_EXCEEDED`.
#[must_use]
pub fn is_request_timeout(status: &Status) -> bool {
    status.code() == Code::DeadlineExceeded
        && status.metadata().contains_key(REQUEST_TIMEOUT_METADATA_KEY)
}

fn far_future() -> Instant {
    Instant::now() + Duration::from_secs(365 * 24 * 60 * 60)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_deadlines_status_is_told_from_a_workers_deadline_exceeded() {
        let deadline = RequestDeadline::after(Duration::from_secs(15));
        let status = deadline.status();
        assert_eq!(status.code(), Code::DeadlineExceeded);
        assert!(status.message().starts_with("request timed out after 15s"));
        assert!(is_request_timeout(&status));
        assert_eq!(deadline.timeout(), Duration::from_secs(15));
        assert!(!is_request_timeout(&Status::deadline_exceeded(
            "engine scheduling deadline exceeded"
        )));
        assert!(!is_request_timeout(&Status::cancelled("Timeout expired")));
    }

    #[tokio::test]
    async fn a_deadline_runs_from_the_dispatch_instant_it_is_given() {
        let dispatched = Instant::now();
        let deadline = RequestDeadline::after_from(dispatched, Duration::from_secs(15));
        assert_eq!(deadline.at(), dispatched + Duration::from_secs(15));
        assert_eq!(deadline.timeout(), Duration::from_secs(15));
    }

    #[tokio::test]
    async fn a_deadline_the_clock_cannot_add_never_passes() {
        let deadline = RequestDeadline::after(Duration::MAX);
        assert!(deadline.at() > Instant::now() + Duration::from_secs(60 * 60));
    }
}
