//! Realtime API transport, shared across routers (OpenAI, HTTP).
//!
//! Supports three transport mechanisms:
//! - **WebSocket** (server-to-server): Bidirectional WS proxy with transparent MCP interception
//! - **WebRTC** (browser-to-server): Dual peer-connection relay; SMG terminates both sides
//! - **REST**: Ephemeral token generation (`client_secrets`, `sessions`, `transcription_sessions`)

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

/// Metrics labels identifying which router drives a realtime relay.
///
/// The shared transport helpers are provider-agnostic; each router passes
/// its own labels so metrics attribute realtime traffic correctly — the
/// HTTP router's local workers are `regular`, not `external`.
#[derive(Clone, Copy)]
pub struct RealtimeLabels {
    /// Router label (e.g. `openai`, `http`).
    pub router: &'static str,
    /// Backend label (e.g. `external`, `regular`).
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
        let (kind, reason) = if is_admission_refusal(extract_error_code_from_response(response)) {
            (
                metrics_labels::ERROR_RATE_LIMIT,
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
