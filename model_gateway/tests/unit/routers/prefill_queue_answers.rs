use axum::http::{header::RETRY_AFTER, StatusCode};

use super::{
    error, prefill_queue_full, prefill_queue_timeout, PD_PREFILL_QUEUE_FULL,
    PD_PREFILL_QUEUE_TIMEOUT,
};
use crate::{middleware::SHED_RETRY_AFTER_SECS, routers::common::retry::is_retryable_response};

fn assert_queue_refusal(answer: &axum::response::Response, code: &str) {
    assert_eq!(answer.status(), StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(error::extract_error_code_from_response(answer), code);
    assert_eq!(
        answer
            .headers()
            .get(RETRY_AFTER)
            .and_then(|value| value.to_str().ok()),
        Some(SHED_RETRY_AFTER_SECS.to_string().as_str()),
        "{code} carries no Retry-After of the shed's back-off"
    );
    assert!(
        !is_retryable_response(answer),
        "{code} is retried into the queue that refused it"
    );
}

#[test]
fn a_full_prefill_queue_answers_a_final_429_with_retry_after() {
    assert_queue_refusal(&prefill_queue_full(), PD_PREFILL_QUEUE_FULL);
}

#[test]
fn a_prefill_queue_wait_that_ran_out_answers_a_final_429_with_retry_after() {
    assert_queue_refusal(&prefill_queue_timeout(), PD_PREFILL_QUEUE_TIMEOUT);
}
