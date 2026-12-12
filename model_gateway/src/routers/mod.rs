//! Router implementations

use std::{fmt::Debug, sync::Arc};

use async_trait::async_trait;
use axum::{
    body::Body,
    extract::Request,
    http::{header::RETRY_AFTER, HeaderMap, HeaderValue},
    response::Response,
};
use openai_protocol::{
    chat::ChatCompletionRequest,
    classify::ClassifyRequest,
    completion::CompletionRequest,
    decisions::DecisionsRequest,
    embedding::EmbeddingRequest,
    generate::GenerateRequest,
    interactions::InteractionsRequest,
    messages::{CountMessageTokensRequest, CreateMessageRequest},
    realtime_session::{
        RealtimeClientSecretCreateRequest, RealtimeSessionCreateRequest,
        RealtimeTranscriptionSessionCreateRequest,
    },
    rerank::RerankRequest,
    responses::ResponsesRequest,
    systemone::SystemOneRequest,
    transcription::{AudioFile, TranscriptionRequest},
};

use crate::middleware::{TenantRequestMeta, SHED_RETRY_AFTER_SECS};

pub mod common;
pub use smg_external_router::error;
pub mod external;
pub mod factory;
pub mod gateway;
pub mod grpc;
pub mod http;
pub(crate) mod inference_pool;
pub(crate) mod message_threads;
pub(crate) mod provider_support;

pub use common::body_policy::BodyPolicy;
pub use factory::RouterFactory;
// Re-export HTTP routers for convenience
pub use http::{pd_router, pd_types, router};

pub(crate) const PD_PREFILL_QUEUE_FULL: &str = "pd_prefill_queue_full";
pub(crate) const PD_PREFILL_QUEUE_TIMEOUT: &str = "pd_prefill_queue_timeout";

/// The client answer when the Prefill admission queue has no room.
pub(crate) fn prefill_queue_full() -> Response {
    final_queue_refusal(error::too_many_requests(
        PD_PREFILL_QUEUE_FULL,
        "Prefill admission queue is full",
    ))
}

/// The client answer when a queued request waited out its Prefill admission
/// timeout.
pub(crate) fn prefill_queue_timeout() -> Response {
    final_queue_refusal(error::too_many_requests(
        PD_PREFILL_QUEUE_TIMEOUT,
        "Timed out waiting for Prefill admission",
    ))
}

/// A queue refusal asks the client to back off as long as the gateway's
/// admission and selection queues do, and is final for the gateway's own
/// retries, which would wait in the same queue again.
fn final_queue_refusal(mut response: Response) -> Response {
    response
        .headers_mut()
        .insert(RETRY_AFTER, HeaderValue::from(SHED_RETRY_AFTER_SECS));
    common::retry::mark_non_retryable(&mut response);
    response
}

/// Core trait for all router implementations
///
/// This trait provides a unified interface for routing requests,
/// regardless of whether it's a regular router or PD router.
#[async_trait]
pub trait RouterTrait: Send + Sync + Debug {
    /// Get a reference to self as Any for downcasting
    fn as_any(&self) -> &dyn std::any::Any;

    /// Buffering is always correct and is the default; override only when
    /// the family forwards bodies verbatim.
    fn request_body_policy(&self) -> BodyPolicy {
        BodyPolicy::MustBuffer(self.router_type())
    }

    /// Route a health generate request
    async fn health_generate(&self, _req: Request<Body>) -> Response {
        error::not_implemented(
            "health_generate_not_implemented",
            "Health generate not implemented",
        )
    }

    /// Get server information
    async fn get_server_info(&self, _req: Request<Body>) -> Response {
        error::not_implemented("server_info_not_implemented", "Server info not implemented")
    }

    /// Get model information
    async fn get_model_info(&self, _req: Request<Body>) -> Response {
        error::not_implemented(
            "model_info_not_implemented",
            "Get model info not implemented",
        )
    }

    /// Route a generate request
    ///
    /// Typed-JSON route methods take the parsed body by value: the dispatching
    /// router owns it and can free it as soon as the upstream bytes exist,
    /// instead of the handler pinning a copy for the whole response.
    async fn route_generate(
        &self,
        _headers: Option<&HeaderMap>,
        _tenant_meta: &TenantRequestMeta,
        _body: GenerateRequest,
        _model_id: &str,
    ) -> Response {
        error::not_implemented(
            "generate_not_implemented",
            "Generate endpoint not implemented",
        )
    }

    /// Route a chat completion request. The request comes in the `Arc` its
    /// handler built: a router that shares the request with its pipeline
    /// moves the pointer, and one that forwards the body takes it out once.
    async fn route_chat(
        &self,
        _headers: Option<&HeaderMap>,
        _tenant_meta: &TenantRequestMeta,
        _body: Arc<ChatCompletionRequest>,
        _model_id: &str,
    ) -> Response {
        error::not_implemented(
            "chat_completions_not_implemented",
            "Chat completions not implemented",
        )
    }

    /// Route a completion request
    async fn route_completion(
        &self,
        _headers: Option<&HeaderMap>,
        _tenant_meta: &TenantRequestMeta,
        _body: CompletionRequest,
        _model_id: &str,
    ) -> Response {
        error::not_implemented(
            "completions_not_implemented",
            "Completion endpoint not implemented",
        )
    }

    /// Route a responses request
    async fn route_responses(
        &self,
        _headers: Option<&HeaderMap>,
        _tenant_meta: &TenantRequestMeta,
        _body: ResponsesRequest,
        _model_id: &str,
    ) -> Response {
        error::not_implemented(
            "responses_not_implemented",
            "Responses endpoint not implemented",
        )
    }

    /// Cancel a background response by id, for the caller `tenant_meta`
    /// describes (a response of another tenant answers as an unknown id does).
    async fn cancel_response(
        &self,
        _headers: Option<&HeaderMap>,
        _tenant_meta: &TenantRequestMeta,
        _response_id: &str,
    ) -> Response {
        error::not_implemented(
            "cancel_response_not_implemented",
            "Cancel response not implemented",
        )
    }

    /// Route embedding requests (OpenAI-compatible /v1/embeddings)
    async fn route_embeddings(
        &self,
        _headers: Option<&HeaderMap>,
        _tenant_meta: &TenantRequestMeta,
        _body: EmbeddingRequest,
        _model_id: &str,
    ) -> Response {
        error::not_implemented("embeddings_not_implemented", "Embeddings not implemented")
    }

    /// Route classification requests (OpenAI-compatible /v1/classify)
    async fn route_classify(
        &self,
        _headers: Option<&HeaderMap>,
        _tenant_meta: &TenantRequestMeta,
        _body: ClassifyRequest,
        _model_id: &str,
    ) -> Response {
        error::not_implemented("classify_not_implemented", "Classify not implemented")
    }

    /// Route OpenAI Decisions requests on regular HTTP workers.
    async fn route_decisions(
        &self,
        _headers: Option<&HeaderMap>,
        _tenant_meta: &TenantRequestMeta,
        _body: DecisionsRequest,
        _model_id: &str,
    ) -> Response {
        error::not_implemented(
            "decisions_not_supported",
            "Decisions is supported by regular HTTP and SGLang gRPC routers",
        )
    }

    /// Route native SystemOne requests on regular HTTP workers.
    async fn route_systemone(
        &self,
        _headers: Option<&HeaderMap>,
        _tenant_meta: &TenantRequestMeta,
        _body: SystemOneRequest,
        _model_id: &str,
    ) -> Response {
        error::not_implemented(
            "systemone_not_supported",
            "SystemOne is supported only by the regular HTTP router",
        )
    }

    /// Route audio transcription requests (OpenAI-compatible /v1/audio/transcriptions).
    ///
    /// Unlike the JSON-bodied endpoints, `/v1/audio/transcriptions` uses
    /// multipart/form-data: the server handler parses the form, packs text
    /// fields into `body` and the audio part into `audio`, and routers forward
    /// both to a worker capable of audio transcription.
    async fn route_audio_transcriptions(
        &self,
        _headers: Option<&HeaderMap>,
        _tenant_meta: &TenantRequestMeta,
        _body: &TranscriptionRequest,
        _audio: AudioFile,
        _model_id: &str,
    ) -> Response {
        error::not_implemented(
            "audio_transcriptions_not_implemented",
            "Audio transcriptions not implemented",
        )
    }

    /// Route rerank requests. Regular HTTP workers serve them at their own
    /// `/v1/rerank`; the default names that contract for the router kinds
    /// that have no rerank path.
    async fn route_rerank(
        &self,
        _headers: Option<&HeaderMap>,
        _tenant_meta: &TenantRequestMeta,
        _body: RerankRequest,
        _model_id: &str,
    ) -> Response {
        error::not_implemented(
            "rerank_not_implemented",
            "Rerank is served by regular HTTP workers that answer POST /v1/rerank with ranked \
             results; this router kind has no rerank path",
        )
    }

    /// Route Anthropic Messages API requests (/v1/messages). The request
    /// comes in the `Arc` its handler built, as a chat request does.
    async fn route_messages(
        &self,
        _headers: Option<&HeaderMap>,
        _tenant_meta: &TenantRequestMeta,
        _body: Arc<CreateMessageRequest>,
        _model_id: &str,
    ) -> Response {
        error::not_implemented(
            "messages_not_implemented",
            "Messages API not yet implemented for this router",
        )
    }

    /// Route Anthropic Messages token counting (/v1/messages/count_tokens)
    async fn route_messages_count_tokens(
        &self,
        _headers: Option<&HeaderMap>,
        _tenant_meta: &TenantRequestMeta,
        _body: CountMessageTokensRequest,
        _model_id: &str,
    ) -> Response {
        error::not_implemented(
            "count_message_tokens_not_implemented",
            "Messages token counting not implemented for this router",
        )
    }

    /// Route Gemini Interactions API requests (/v1/interactions)
    async fn route_interactions(
        &self,
        _headers: Option<&HeaderMap>,
        _tenant_meta: &TenantRequestMeta,
        _body: InteractionsRequest,
        _model_id: Option<&str>,
    ) -> Response {
        error::not_implemented(
            "interactions_not_implemented",
            "Interactions API not implemented for this router",
        )
    }

    /// Route a realtime session create request (/v1/realtime/sessions)
    ///
    /// `caller` is the route meta of the set-up's request, lent by its
    /// handler. A router that places the set-up by Grand Central states the
    /// caller there, and no other router reads it.
    async fn route_realtime_session(
        &self,
        _headers: Option<&HeaderMap>,
        _caller: Option<&TenantRequestMeta>,
        _body: &RealtimeSessionCreateRequest,
    ) -> Response {
        error::not_implemented(
            "realtime_sessions_not_implemented",
            "Realtime sessions not implemented",
        )
    }

    /// Route a realtime client secret create request (/v1/realtime/client_secrets)
    async fn route_realtime_client_secret(
        &self,
        _headers: Option<&HeaderMap>,
        _caller: Option<&TenantRequestMeta>,
        _body: &RealtimeClientSecretCreateRequest,
    ) -> Response {
        error::not_implemented(
            "realtime_client_secrets_not_implemented",
            "Realtime client secrets not implemented",
        )
    }

    /// Route a realtime transcription session create request (/v1/realtime/transcription_sessions)
    async fn route_realtime_transcription_session(
        &self,
        _headers: Option<&HeaderMap>,
        _caller: Option<&TenantRequestMeta>,
        _body: &RealtimeTranscriptionSessionCreateRequest,
    ) -> Response {
        error::not_implemented(
            "realtime_transcription_sessions_not_implemented",
            "Realtime transcription sessions not implemented",
        )
    }

    /// Route a realtime WebSocket upgrade request
    async fn route_realtime_ws(&self, _req: Request<Body>, _model_id: &str) -> Response {
        error::not_implemented(
            "realtime_websocket_not_implemented",
            "Realtime WebSocket not implemented",
        )
    }

    /// Route a realtime WebRTC upgrade request
    async fn route_realtime_webrtc(&self, _req: Request<Body>, _model_id: &str) -> Response {
        error::not_implemented(
            "realtime_webrtc_not_implemented",
            "Realtime WebRTC not implemented",
        )
    }

    /// Get router type name
    fn router_type(&self) -> &'static str;

    /// Check if this is a PD router
    fn is_pd_mode(&self) -> bool {
        matches!(self.router_type(), "pd" | "grpc_pd")
    }
}

#[cfg(test)]
#[path = "../../tests/unit/routers/tests.rs"]
mod tests;

#[cfg(test)]
#[path = "../../tests/unit/routers/prefill_queue_answers.rs"]
mod prefill_queue_answers;
