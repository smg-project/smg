use axum::{
    http::{header::RETRY_AFTER, HeaderValue, StatusCode},
    response::{IntoResponse, Response},
};

use super::engine::RejectionReason;
use crate::{middleware::SHED_RETRY_AFTER_SECS, routers::error::create_error};

/// Lets clients and proxies tell a preemption 503 apart from an ordinary overload 503.
pub const HEADER_X_SMG_PREEMPTED: &str = "X-SMG-Preempted";

/// Client-Closed-Request (nginx convention).
const STATUS_CLIENT_CLOSED_REQUEST: u16 = 499;

/// A scheduler refusal, answered to the client with its own status and error code.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SchedulerError {
    QueueFull,
    QueueTimeout,
    Preempted,
    ClientCancelled,
}

impl SchedulerError {
    fn status(self) -> StatusCode {
        match self {
            Self::QueueFull => StatusCode::TOO_MANY_REQUESTS,
            Self::QueueTimeout | Self::Preempted => StatusCode::SERVICE_UNAVAILABLE,
            Self::ClientCancelled => StatusCode::from_u16(STATUS_CLIENT_CLOSED_REQUEST)
                .unwrap_or(StatusCode::REQUEST_TIMEOUT),
        }
    }

    fn code(self) -> &'static str {
        match self {
            Self::QueueFull => "scheduler_queue_full",
            Self::QueueTimeout => "scheduler_queue_timeout",
            Self::Preempted => "scheduler_preempted",
            Self::ClientCancelled => "scheduler_client_cancelled",
        }
    }

    fn message(self) -> &'static str {
        match self {
            Self::QueueFull => "request queue is full for this priority class",
            Self::QueueTimeout => "timed out waiting for an admission slot",
            Self::Preempted => "request preempted by higher-priority traffic",
            Self::ClientCancelled => "client closed the request before admission",
        }
    }
}

impl From<RejectionReason> for SchedulerError {
    fn from(reason: RejectionReason) -> Self {
        match reason {
            RejectionReason::QueueFull => Self::QueueFull,
            RejectionReason::QueueTimeout => Self::QueueTimeout,
            RejectionReason::Preempted => Self::Preempted,
            RejectionReason::ClientCancelled => Self::ClientCancelled,
        }
    }
}

impl IntoResponse for SchedulerError {
    fn into_response(self) -> Response {
        let mut resp = create_error(self.status(), self.code(), self.message());
        let headers = resp.headers_mut();
        match self {
            Self::QueueFull | Self::QueueTimeout => {
                headers.insert(RETRY_AFTER, HeaderValue::from(SHED_RETRY_AFTER_SECS));
            }
            Self::Preempted => {
                headers.insert(RETRY_AFTER, HeaderValue::from_static("1"));
                headers.insert(HEADER_X_SMG_PREEMPTED, HeaderValue::from_static("true"));
            }
            Self::ClientCancelled => {}
        }
        resp
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/middleware/scheduler/error/tests.rs"]
mod tests;
