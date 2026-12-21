pub mod proxy;
pub mod registry;
pub mod rest;
pub mod webrtc;
pub mod webrtc_bridge;
pub mod ws;

use axum::response::Response;
pub use registry::RealtimeRegistry;

use crate::{
    error::{extract_error_code_from_response, is_admission_refusal},
    metrics::{error_reason_for_refused_selection, metrics_labels, Metrics},
};

const WORKER_OVERLOAD_PROTECTION_SHED_ERROR_CODE: &str = "worker_overload_protection_shed";

/// Each router passes its own labels: the HTTP router's local workers are `regular`, not
/// `external`.
#[derive(Clone, Copy)]
pub struct RealtimeLabels {
    pub router: &'static str,
    pub backend: &'static str,
}

impl RealtimeLabels {
    /// Labels for the OpenAI router relaying to an external provider.
    pub const OPENAI: Self = Self {
        router: metrics_labels::ROUTER_OPENAI,
        backend: metrics_labels::BACKEND_EXTERNAL,
    };

    /// Labels for the HTTP router relaying to a local self-hosted worker.
    pub const HTTP: Self = Self {
        router: metrics_labels::ROUTER_HTTP,
        backend: metrics_labels::BACKEND_REGULAR,
    };

    fn record_refused_selection(
        self,
        connection: &'static str,
        model: &str,
        endpoint: &'static str,
        response: &Response,
    ) {
        let code = extract_error_code_from_response(response);
        let (kind, reason) = if is_admission_refusal(code) {
            (
                metrics_labels::ERROR_RATE_LIMIT,
                metrics_labels::REASON_OVERLOAD_SHED,
            )
        } else if code == WORKER_OVERLOAD_PROTECTION_SHED_ERROR_CODE {
            (
                metrics_labels::ERROR_UNAVAILABLE,
                metrics_labels::REASON_OVERLOAD_SHED,
            )
        } else {
            (
                metrics_labels::ERROR_NO_WORKERS,
                error_reason_for_refused_selection(response.status()),
            )
        };
        Metrics::record_router_error(
            self.router,
            self.backend,
            connection,
            model,
            endpoint,
            kind,
            reason,
        );
    }
}
