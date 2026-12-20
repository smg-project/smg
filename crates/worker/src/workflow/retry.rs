use std::time::Duration;

use wfaas::{BackoffStrategy, RetryPolicy};

pub fn single_attempt() -> RetryPolicy {
    RetryPolicy {
        max_attempts: 1,
        backoff: BackoffStrategy::Fixed(Duration::from_secs(0)),
    }
}
