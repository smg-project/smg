use std::{sync::Arc, time::Duration};

use axum::http::HeaderMap;
use openai_protocol::interactions::InteractionsRequest;
use serde_json::Value;

use super::state::RequestState;
use crate::{
    tenant::TenantRequestMeta,
    worker::{ExternalWorker, WorkerSource},
};

pub(crate) struct SharedComponents {
    pub workers: Arc<dyn WorkerSource>,

    pub request_timeout: Duration,
}

pub(crate) struct RequestContext {
    pub input: RequestInput,

    pub components: Arc<SharedComponents>,

    pub state: RequestState,

    pub processing: ProcessingState,
}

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

#[derive(Default)]
pub(crate) struct ProcessingState {
    pub worker: Option<Arc<dyn ExternalWorker>>,

    pub upstream_url: Option<String>,

    pub payload: Option<Value>,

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
