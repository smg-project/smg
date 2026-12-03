//! HTTP middleware stack for the gateway server.
//!
//! Each submodule owns a single concern; this `mod.rs` re-exports the
//! types and functions that `server.rs` and other call sites already
//! reference, so this split is invisible to downstream callers.

use axum::http::StatusCode;

pub mod auth;
pub mod body_limit;
pub mod body_timeout;
pub mod concurrency;
pub mod duty;
pub mod edge_body;
mod fifo;
pub mod inert;
pub mod logging;
pub mod messages_errors;
pub mod metrics;
pub mod request_id;
pub mod request_start;
pub mod scheduler;
pub mod shutdown_notice;
pub mod sse_keepalive;
pub mod storage_context;
pub mod tenant_resolution;
pub mod token_bucket;
pub mod wasm;

#[cfg(test)]
#[path = "../../tests/unit/middleware/test_support.rs"]
pub(crate) mod test_support;

pub use auth::{auth_middleware, deny_all_middleware, key_fingerprint, AuthConfig};
pub use body_limit::{RequestBodyLimit, RequestBodyLimitLayer};
pub use body_timeout::{RequestBodyTimeoutLayer, RequestBodyTimeouts};
pub use concurrency::{AdmissionQueue, ConcurrencyLimitLayer};
pub use logging::{
    create_logging_layer, debug_headers, trace_context_on_response, AccessLogFields,
    AccessLogRecord, ProbeResponse, ReportedRefusal, RequestLogger, RequestSpan, ResponseLogger,
    StreamFailureLogger,
};
pub use messages_errors::{
    into_messages_envelope, messages_error_type, request_id_of, wants_messages_envelope,
    MessagesErrorEnvelopeLayer,
};
pub use metrics::{HttpMetricsLayer, HttpMetricsMiddleware};
pub use request_id::{RequestId, RequestIdLayer, RequestIdMiddleware};
pub use request_start::RequestStarted;
pub use sse_keepalive::{SseKeepAlive, SseKeepAliveLayer};
pub use storage_context::storage_context_middleware;
pub use tenant_resolution::{
    ordinary_tenant_resolution_middleware, route_request_meta_middleware, RouteRequestMetaLayer,
    RouteRequestMetaService, TenantResolutionState,
};
pub use token_bucket::TokenBucket;
pub use wasm::wasm_middleware;

pub use crate::tenant::{
    resolve_admin_target_tenant_id, resolve_admin_target_tenant_key, AuthenticatedTenantId,
    DataPlaneCaller, RouteRequestMeta, TenantIdentity, TenantKey, TenantResolutionError,
};

/// `Retry-After` seconds on overload sheds: sheds must signal back-off; 408
/// reads as a client transport error and gets instant proxy retries.
pub(crate) const SHED_RETRY_AFTER_SECS: u32 = 2;

/// The admission queue's answer for a request it has no room for: its code
/// and its status.
pub(crate) const ADMISSION_QUEUE_FULL_CODE: &str = "admission_queue_full";
pub(crate) const ADMISSION_QUEUE_FULL_STATUS: StatusCode = StatusCode::TOO_MANY_REQUESTS;

/// The admission queue's answer for a request that outlives its wait: its
/// code and its status.
pub(crate) const ADMISSION_QUEUE_TIMEOUT_CODE: &str = "admission_queue_timeout";
pub(crate) const ADMISSION_QUEUE_TIMEOUT_STATUS: StatusCode = StatusCode::SERVICE_UNAVAILABLE;

/// Backward-compatible alias for the older tenant metadata name used in a few
/// router-path tests and plumbing call sites.
pub type TenantRequestMeta = RouteRequestMeta;
