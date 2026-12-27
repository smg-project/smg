//! Shared placement boundary and query helpers for native gRPC Realtime sessions.

use std::{
    borrow::Cow,
    fmt,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    time::Duration,
};

use async_trait::async_trait;
use axum::{
    http::{header::RETRY_AFTER, HeaderMap, HeaderValue, StatusCode},
    response::Response,
};
use openai_protocol::{realtime_events::RealtimeError, UNKNOWN_MODEL_ID};
use parking_lot::Mutex;
use serde::Deserialize;
use smg_grpc_client::RealtimeClient;
use smg_worker::{
    identity::basic::Worker,
    realtime::{NativeRealtimeCapabilities, RealtimeOperation, RealtimeTurnDetection},
};

use crate::{
    middleware::TenantRequestMeta,
    observability::otel_trace::OtelTraceInjector,
    routers::{
        common::{
            realtime_placement::{
                connect_realtime_client, GatewayRealtimePlacer, RealtimeLeaseGuard,
                RealtimeLeasePhase, RealtimePlacementError, RealtimePlacementRequest,
                RealtimePlacer as _,
            },
            snapshot::WorkerRegistry,
        },
        error::{self, error_type_for_status},
    },
};

/// Required `intent` query value for deferred-model transcription sessions.
pub const REALTIME_INTENT_TRANSCRIPTION: &str = "transcription";

/// Query parameters accepted by `GET /v1/realtime`.
#[derive(Debug, Default, Deserialize)]
pub struct RealtimeWsQueryParams {
    pub model: Option<String>,
    pub intent: Option<String>,
}

/// Allowed `Origin` header values forwarded to native Realtime WebSocket handlers.
#[derive(Clone, Debug, Default)]
pub struct RealtimeAllowedOrigins(pub Arc<[String]>);

/// Parse and validate an optional `intent` query value (`None` or `"transcription"`).
pub fn parse_realtime_ws_intent(raw: Option<&str>) -> Result<Option<&'static str>, String> {
    let Some(value) = raw.map(str::trim).filter(|v| !v.is_empty()) else {
        return Ok(None);
    };
    if value == REALTIME_INTENT_TRANSCRIPTION {
        Ok(Some(REALTIME_INTENT_TRANSCRIPTION))
    } else {
        Err(format!(
            "Unsupported intent '{value}'; only '{REALTIME_INTENT_TRANSCRIPTION}' is supported"
        ))
    }
}

/// Extract and validate `intent` directly from a URI query string.
pub fn intent_from_query(query: Option<&str>) -> Result<Option<&'static str>, String> {
    let Some(query) = query else {
        return Ok(None);
    };
    let mut found = None;
    for (key, value) in url::form_urlencoded::parse(query.as_bytes()) {
        if key == "intent" {
            if found.is_some() {
                return Err("Duplicate 'intent' query parameter".to_string());
            }
            found = Some(value.into_owned());
        }
    }
    parse_realtime_ws_intent(found.as_deref())
}

/// Terminal outcome reported at most once when a native Realtime session lease ends.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RealtimeLeaseOutcome {
    Completed,
    Cancelled,
    PreOpenRefused {
        retryable: bool,
        retry_after_ms: Option<u32>,
    },
    Failed {
        status_code: u16,
    },
}

/// Typed placement failure convertible to either a pre-upgrade HTTP reply or a WS error event.
pub struct NativeRealtimePlaceError {
    pub status: StatusCode,
    pub code: Cow<'static, str>,
    pub message: String,
    pub retry_after_ms: Option<u32>,
    pub retryable: bool,
    pub failed_worker_id: Option<String>,
    pub(crate) raw_response: Option<Box<Response>>,
}

impl fmt::Debug for NativeRealtimePlaceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NativeRealtimePlaceError")
            .field("status", &self.status)
            .field("code", &self.code)
            .field("message", &self.message)
            .field("retry_after_ms", &self.retry_after_ms)
            .field("retryable", &self.retryable)
            .field("failed_worker_id", &self.failed_worker_id)
            .field("has_raw_response", &self.raw_response.is_some())
            .finish()
    }
}

impl NativeRealtimePlaceError {
    fn new(
        status: StatusCode,
        code: Cow<'static, str>,
        message: String,
        retry_after_ms: Option<u32>,
        retryable: bool,
    ) -> Self {
        Self {
            status,
            code,
            message,
            retry_after_ms,
            retryable,
            failed_worker_id: None,
            raw_response: None,
        }
    }

    pub fn model_not_found(model: &str) -> Self {
        Self::new(
            StatusCode::NOT_FOUND,
            Cow::Borrowed("model_not_found"),
            format!("No worker available for model '{model}'"),
            None,
            false,
        )
    }

    pub fn unsupported(code: impl Into<Cow<'static, str>>, message: impl Into<String>) -> Self {
        Self::new(
            StatusCode::NOT_IMPLEMENTED,
            code.into(),
            message.into(),
            None,
            false,
        )
    }

    pub fn bad_request(code: impl Into<Cow<'static, str>>, message: impl Into<String>) -> Self {
        Self::new(
            StatusCode::BAD_REQUEST,
            code.into(),
            message.into(),
            None,
            false,
        )
    }

    pub fn no_available_workers(message: impl Into<String>, retry_after_ms: Option<u32>) -> Self {
        Self::new(
            StatusCode::SERVICE_UNAVAILABLE,
            Cow::Borrowed("no_available_workers"),
            message.into(),
            retry_after_ms.or(Some(1_000)),
            true,
        )
    }

    pub fn capacity_exhausted(message: impl Into<String>, retry_after_ms: Option<u32>) -> Self {
        Self::new(
            StatusCode::SERVICE_UNAVAILABLE,
            Cow::Borrowed("capacity_exhausted"),
            message.into(),
            retry_after_ms.or(Some(1_000)),
            true,
        )
    }

    pub fn rate_limited(
        code: impl Into<Cow<'static, str>>,
        message: impl Into<String>,
        retry_after_ms: Option<u32>,
    ) -> Self {
        Self::new(
            StatusCode::TOO_MANY_REQUESTS,
            code.into(),
            message.into(),
            retry_after_ms.or(Some(1_000)),
            true,
        )
    }

    pub fn unavailable(
        code: impl Into<Cow<'static, str>>,
        message: impl Into<String>,
        retry_after_ms: Option<u32>,
        retryable: bool,
    ) -> Self {
        Self::new(
            StatusCode::SERVICE_UNAVAILABLE,
            code.into(),
            message.into(),
            retry_after_ms,
            retryable,
        )
    }

    pub fn bad_gateway(code: impl Into<Cow<'static, str>>, message: impl Into<String>) -> Self {
        Self::new(
            StatusCode::BAD_GATEWAY,
            code.into(),
            message.into(),
            None,
            false,
        )
    }

    pub fn gateway_timeout(code: impl Into<Cow<'static, str>>, message: impl Into<String>) -> Self {
        Self::new(
            StatusCode::GATEWAY_TIMEOUT,
            code.into(),
            message.into(),
            None,
            false,
        )
    }

    pub fn internal(code: impl Into<Cow<'static, str>>, message: impl Into<String>) -> Self {
        Self::new(
            StatusCode::INTERNAL_SERVER_ERROR,
            code.into(),
            message.into(),
            None,
            false,
        )
    }

    #[must_use]
    pub fn with_failed_worker_id(mut self, worker_id: impl Into<String>) -> Self {
        self.failed_worker_id = Some(worker_id.into());
        self
    }

    /// Attach a verbatim HTTP refusal response returned unchanged before WebSocket upgrade.
    #[must_use]
    pub fn with_raw_response(mut self, response: Response) -> Self {
        self.raw_response = Some(Box::new(response));
        self
    }

    #[must_use]
    pub fn retry_after_secs(&self) -> Option<u32> {
        self.retry_after_ms.map(|ms| ms.div_ceil(1_000).max(1))
    }

    pub fn into_http_response(self) -> Response {
        if let Some(response) = self.raw_response {
            return *response;
        }
        let retry_after = self.retry_after_secs();
        let mut response = error::create_error(self.status, self.code, self.message);
        if let Some(secs) = retry_after {
            response
                .headers_mut()
                .insert(RETRY_AFTER, HeaderValue::from(secs));
        }
        response
    }

    #[must_use]
    pub fn to_realtime_error(&self, event_id: Option<String>) -> RealtimeError {
        RealtimeError {
            message: self.message.clone(),
            r#type: error_type_for_status(self.status).to_string(),
            code: Some(self.code.to_string()),
            event_id,
            param: None,
        }
    }

    #[must_use]
    pub fn ws_close_code(&self) -> u16 {
        match self.status {
            StatusCode::TOO_MANY_REQUESTS | StatusCode::SERVICE_UNAVAILABLE => 1013,
            StatusCode::BAD_REQUEST
            | StatusCode::NOT_FOUND
            | StatusCode::FORBIDDEN
            | StatusCode::UNAUTHORIZED
            | StatusCode::NOT_IMPLEMENTED => 1008,
            _ => 1011,
        }
    }
}

/// Request parameters for acquiring one native gRPC Realtime worker placement and lease.
pub struct NativeRealtimePlaceRequest<'a> {
    pub model_id: &'a str,
    pub operation: RealtimeOperation,
    pub protocol_version: u32,
    pub headers: Option<&'a HeaderMap>,
    pub caller: Option<&'a TenantRequestMeta>,
    pub excluded_workers: &'a [String],
    pub session_id: &'a str,
    pub setup_timeout: Duration,
}

/// One active placement and lease for a single native gRPC Realtime session.
///
/// Dropping MUST release the worker load hold, slot reservation, and controller lease exactly
/// once even if [`Self::finish`] is never called.
pub trait NativeRealtimeLease: Send + Sync + fmt::Debug + 'static {
    /// Exact worker URL (including `@rank` if DP-aware) matching `excluded_workers` on retry.
    fn worker_id(&self) -> &str;
    fn redacted_worker_url(&self) -> &str;
    fn canonical_model_id(&self) -> &str;
    fn capabilities(&self) -> &NativeRealtimeCapabilities;
    fn dp_rank(&self) -> Option<u32>;
    fn client(&self) -> &RealtimeClient;
    fn mark_opening(&mut self) -> Result<(), NativeRealtimePlaceError> {
        Ok(())
    }
    fn mark_opened(&mut self, _accepted_dp_rank: u32) -> Result<(), NativeRealtimePlaceError> {
        Ok(())
    }
    fn begin_processing(&self) -> Option<Box<dyn Send + Sync>> {
        None
    }
    fn record_usage(&self, _input_tokens: u32, _output_tokens: u32, _cached_tokens: u32) {}
    fn finish(self: Box<Self>, outcome: RealtimeLeaseOutcome);
}

/// Strategy for acquiring one native gRPC Realtime placement and lease.
#[async_trait]
pub trait NativeRealtimePlacer: Send + Sync + fmt::Debug + 'static {
    fn supports_deferred_transcription(&self) -> bool;
    fn resolve_model_id(&self, model_id: &str) -> String {
        model_id.to_string()
    }
    async fn place(
        &self,
        req: &NativeRealtimePlaceRequest<'_>,
    ) -> Result<Box<dyn NativeRealtimeLease>, NativeRealtimePlaceError>;
}

/// Adapter backing [`NativeRealtimePlacer`] with the shared [`GatewayRealtimePlacer`].
#[derive(Debug)]
pub struct GatewayNativeRealtimePlacer {
    inner: Arc<GatewayRealtimePlacer>,
    worker_registry: Arc<WorkerRegistry>,
}

impl GatewayNativeRealtimePlacer {
    #[must_use]
    pub fn new(inner: Arc<GatewayRealtimePlacer>, worker_registry: Arc<WorkerRegistry>) -> Self {
        Self {
            inner,
            worker_registry,
        }
    }
}

#[async_trait]
impl NativeRealtimePlacer for GatewayNativeRealtimePlacer {
    fn supports_deferred_transcription(&self) -> bool {
        self.inner.has_native_realtime_worker()
    }

    fn resolve_model_id(&self, model_id: &str) -> String {
        self.worker_registry
            .resolve_model_alias(model_id)
            .as_deref()
            .unwrap_or(model_id)
            .to_string()
    }

    async fn place(
        &self,
        req: &NativeRealtimePlaceRequest<'_>,
    ) -> Result<Box<dyn NativeRealtimeLease>, NativeRealtimePlaceError> {
        if req.model_id == UNKNOWN_MODEL_ID {
            return Err(NativeRealtimePlaceError::model_not_found(req.model_id));
        }
        let placement_req = RealtimePlacementRequest {
            protocol_version: req.protocol_version,
            headers: req.headers,
            caller: req.caller,
            exclude_workers: req.excluded_workers,
            setup_timeout: req.setup_timeout,
            request_id: Some(req.session_id),
            ..RealtimePlacementRequest::native_grpc(req.model_id, req.operation)
        };
        let placement = self
            .inner
            .place(&placement_req)
            .await
            .map_err(map_placement_error)?;
        let Some(capabilities) = placement.capabilities.clone() else {
            placement.lease.release();
            return Err(NativeRealtimePlaceError::internal(
                "realtime_missing_capabilities",
                "Native Realtime placement omitted worker capabilities",
            ));
        };
        if !capabilities
            .supported_turn_detection
            .contains(&RealtimeTurnDetection::Manual)
        {
            placement.lease.release();
            return Err(NativeRealtimePlaceError::unsupported(
                "unsupported_turn_detection",
                "Selected native Realtime worker does not support manual turn detection",
            ));
        }
        let client =
            match connect_realtime_client(placement.worker.as_ref(), Arc::new(OtelTraceInjector))
                .await
            {
                Ok(client) => client,
                Err(err) => {
                    let failed_id = placement.worker.url().to_string();
                    let message = err.to_string();
                    drop(placement);
                    return Err(NativeRealtimePlaceError::unavailable(
                        "realtime_connect_failed",
                        message,
                        Some(1_000),
                        true,
                    )
                    .with_failed_worker_id(failed_id));
                }
            };
        let worker_id = placement.worker.url().to_string();
        let redacted_url = placement.worker.redacted_url().to_owned();
        Ok(Box::new(GatewayNativeRealtimeLease {
            worker: placement.worker,
            worker_id,
            redacted_url,
            canonical_model_id: placement.canonical_model,
            capabilities,
            dp_rank: placement.dp_rank,
            lease: Mutex::new(Some(placement.lease)),
            released: AtomicBool::new(false),
            client,
        }))
    }
}

pub(crate) fn map_placement_error(err: RealtimePlacementError) -> NativeRealtimePlaceError {
    let code = err.error_code().to_owned();
    let retry_after_ms = err
        .retry_after_secs()
        .map(|secs| secs.saturating_mul(1_000));
    match err {
        RealtimePlacementError::ModelNotFound { model } => {
            NativeRealtimePlaceError::model_not_found(&model)
        }
        RealtimePlacementError::NoEligibleWorker { model, reason } => {
            NativeRealtimePlaceError::unsupported(
                "realtime_native_not_supported",
                format!("No eligible native Realtime worker for model '{model}': {reason}"),
            )
        }
        RealtimePlacementError::WorkersUnavailable { model, .. } => {
            NativeRealtimePlaceError::no_available_workers(
                format!("All eligible native Realtime workers for model '{model}' are unavailable"),
                retry_after_ms,
            )
        }
        RealtimePlacementError::AllEligibleExcluded { model, .. } => {
            NativeRealtimePlaceError::unavailable(
                code,
                format!(
                    "All eligible native Realtime workers for model '{model}' were already tried"
                ),
                retry_after_ms,
                false,
            )
        }
        RealtimePlacementError::CapacityExhausted { model, .. } => {
            NativeRealtimePlaceError::rate_limited(
                code,
                format!("Realtime session capacity exhausted for model '{model}'"),
                retry_after_ms,
            )
        }
        RealtimePlacementError::SetupTimeout { model, .. } => {
            NativeRealtimePlaceError::rate_limited(
                code,
                format!("Timed out waiting for realtime session capacity for model '{model}'"),
                retry_after_ms,
            )
        }
        RealtimePlacementError::ControllerUnavailable { model, reason, .. } => {
            NativeRealtimePlaceError::unavailable(
                code,
                format!(
                    "Cannot establish safe realtime session capacity for model '{model}': {reason}"
                ),
                retry_after_ms,
                true,
            )
        }
        RealtimePlacementError::LeaseExpired { model } => NativeRealtimePlaceError::unavailable(
            code,
            format!("Realtime placement lease expired before dispatch for model '{model}'"),
            retry_after_ms,
            true,
        ),
        RealtimePlacementError::PolicyRefused(response) => {
            let status = response.status();
            let retryable = status == StatusCode::TOO_MANY_REQUESTS
                || status == StatusCode::SERVICE_UNAVAILABLE;
            let message = format!("Realtime placement refused ({} {code})", status.as_u16());
            NativeRealtimePlaceError {
                status,
                code: Cow::Owned(code),
                message,
                retry_after_ms,
                retryable,
                failed_worker_id: None,
                raw_response: Some(response),
            }
        }
        RealtimePlacementError::ConnectFailed { worker_url, reason } => {
            NativeRealtimePlaceError::bad_gateway(
                code,
                format!("Failed to connect to realtime worker '{worker_url}': {reason}"),
            )
        }
    }
}

struct GatewayNativeRealtimeLease {
    worker: Arc<dyn Worker>,
    worker_id: String,
    redacted_url: String,
    canonical_model_id: String,
    capabilities: NativeRealtimeCapabilities,
    dp_rank: Option<u32>,
    lease: Mutex<Option<RealtimeLeaseGuard>>,
    released: AtomicBool,
    client: RealtimeClient,
}

impl fmt::Debug for GatewayNativeRealtimeLease {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GatewayNativeRealtimeLease")
            .field("worker_url", &self.redacted_url)
            .field("model", &self.canonical_model_id)
            .field("dp_rank", &self.dp_rank)
            .finish()
    }
}

impl GatewayNativeRealtimeLease {
    fn release_once(&self, outcome: RealtimeLeaseOutcome) {
        if self.released.swap(true, Ordering::AcqRel) {
            return;
        }
        let lease = self.lease.lock().take();
        let gc_outcome = match outcome {
            RealtimeLeaseOutcome::Completed => {
                self.worker.record_outcome(200);
                Some((200, true))
            }
            RealtimeLeaseOutcome::Failed { status_code } => {
                self.worker.record_outcome(status_code);
                let answered = lease
                    .as_ref()
                    .is_some_and(|l| l.phase() == RealtimeLeasePhase::Live);
                Some((status_code, answered))
            }
            RealtimeLeaseOutcome::Cancelled | RealtimeLeaseOutcome::PreOpenRefused { .. } => None,
        };
        if let Some(lease) = lease {
            lease.finish_with(gc_outcome);
        }
    }
}

impl Drop for GatewayNativeRealtimeLease {
    fn drop(&mut self) {
        self.release_once(RealtimeLeaseOutcome::Cancelled);
    }
}

impl NativeRealtimeLease for GatewayNativeRealtimeLease {
    fn worker_id(&self) -> &str {
        &self.worker_id
    }

    fn redacted_worker_url(&self) -> &str {
        &self.redacted_url
    }

    fn canonical_model_id(&self) -> &str {
        &self.canonical_model_id
    }

    fn capabilities(&self) -> &NativeRealtimeCapabilities {
        &self.capabilities
    }

    fn dp_rank(&self) -> Option<u32> {
        self.lease
            .lock()
            .as_ref()
            .and_then(RealtimeLeaseGuard::dp_rank)
            .or(self.dp_rank)
    }

    fn client(&self) -> &RealtimeClient {
        &self.client
    }

    fn mark_opening(&mut self) -> Result<(), NativeRealtimePlaceError> {
        let mut guard = self.lease.lock();
        let Some(lease) = guard.as_mut() else {
            return Err(NativeRealtimePlaceError::unavailable(
                "realtime_lease_expired",
                "Realtime placement lease was already released",
                Some(1_000),
                true,
            ));
        };
        lease.mark_dispatched().map_err(map_placement_error)
    }

    fn mark_opened(&mut self, accepted_dp_rank: u32) -> Result<(), NativeRealtimePlaceError> {
        let mut guard = self.lease.lock();
        let Some(lease) = guard.as_mut() else {
            return Err(NativeRealtimePlaceError::unavailable(
                "realtime_lease_expired",
                "Realtime placement lease was already released",
                Some(1_000),
                true,
            ));
        };
        lease
            .mark_live(accepted_dp_rank)
            .map_err(map_placement_error)
    }

    fn begin_processing(&self) -> Option<Box<dyn Send + Sync>> {
        let guard = self.lease.lock();
        guard
            .as_ref()
            .map(|lease| Box::new(lease.begin_processing()) as Box<dyn Send + Sync>)
    }

    fn record_usage(&self, input_tokens: u32, output_tokens: u32, cached_tokens: u32) {
        if let Some(lease) = self.lease.lock().as_ref() {
            lease.add_tokens(input_tokens, output_tokens, cached_tokens);
        }
    }

    fn finish(self: Box<Self>, outcome: RealtimeLeaseOutcome) {
        self.release_once(outcome);
    }
}
