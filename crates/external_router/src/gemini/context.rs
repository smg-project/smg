use std::{sync::Arc, time::Duration};

use axum::http::HeaderMap;
use openai_protocol::interactions::InteractionsRequest;
use serde_json::Value;

use super::state::RequestState;
use crate::{
    tenant::TenantRequestMeta,
    worker::{ExternalWorker, WorkerSource},
};

/// `GeminiRouter::new` creates these immutable components once. Requests share the
/// worker registry and the router's configured per-request timeout via `Arc`.
pub(crate) struct SharedComponents {
    pub workers: Arc<dyn WorkerSource>,

    pub request_timeout: Duration,
}

/// Each attempt starts at `SelectWorker` with fresh processing state. Steps set `state` to
/// select the next step. The planned SSE channel and counters belong to the streaming task.
pub(crate) struct RequestContext {
    pub input: RequestInput,

    pub components: Arc<SharedComponents>,

    pub state: RequestState,

    pub processing: ProcessingState,
}

/// Immutable client input. The `Arc` lets tasks share the original request cheaply.
pub(crate) struct RequestInput {
    pub original_request: Arc<InteractionsRequest>,

    pub headers: Option<HeaderMap>,

    /// When set, overrides `original_request.model` in worker selection and model payloads.
    pub model_id: Option<String>,
    #[expect(
        dead_code,
        reason = "tenant-aware Gemini consumers land after the shared routing contract"
    )]
    pub tenant_request_meta: TenantRequestMeta,
}

/// `worker_selection` sets both the worker and its `/v1beta/interactions` URL.
#[derive(Default)]
pub(crate) struct ProcessingState {
    pub worker: Option<Arc<dyn ExternalWorker>>,

    pub upstream_url: Option<String>,

    /// `request_building` sets the POST body. Resuming after tool calls would update it.
    pub payload: Option<Value>,

    /// Latest response JSON from an execution step.
    pub upstream_response: Option<Value>,
}

impl RequestContext {
    pub fn new(
        original_request: Arc<InteractionsRequest>,
        headers: Option<HeaderMap>,
        model_id: Option<String>,
        tenant_request_meta: TenantRequestMeta,
        components: Arc<SharedComponents>,
    ) -> Self {
        Self {
            input: RequestInput {
                original_request,
                headers,
                model_id,
                tenant_request_meta,
            },
            components,
            state: RequestState::SelectWorker,
            processing: ProcessingState::default(),
        }
    }
}
