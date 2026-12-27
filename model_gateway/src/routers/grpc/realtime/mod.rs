//! OpenAI Realtime WebSocket transcription entry handler over native gRPC workers.

pub mod audio;
pub mod limiter;
pub mod protocol;
mod session;

use std::{fmt, sync::Arc, time::Duration};

use axum::{
    body::Body,
    extract::{ws::WebSocketUpgrade, FromRequestParts, Request},
    http::{
        header::{ORIGIN, RETRY_AFTER},
        HeaderMap, HeaderValue, StatusCode,
    },
    response::{IntoResponse, Response},
};
use openai_protocol::UNKNOWN_MODEL_ID;
use smg_external_router::realtime::{registry::ConnectionState, RealtimeRegistry};
use smg_grpc_client::{
    realtime::{OpenOutcome, RealtimeSession, DEFAULT_OUTBOUND_CAPACITY, PROTOCOL_VERSION},
    realtime_proto::{
        OpenAck, OpenSession, RealtimeOperation as ProtoOperation, SessionLimits as ProtoLimits,
        TurnDetectionMode,
    },
};
use smg_worker::realtime::{RealtimeOperation, RealtimeSessionLimits};
use tokio::time::Instant;
use tracing::{info, warn};

use self::{
    audio::{effective_audio_chunk_bytes, DEFAULT_CLIENT_SAMPLE_RATE_HZ},
    limiter::{NativeRealtimeLimiter, NativeRealtimeLimits},
    protocol::{
        is_retryable_pre_open_close, map_close_reason, new_session_id,
        place_error_from_pre_open_status, place_error_from_session_error,
        validate_against_capabilities,
    },
    session::{proto_format, run_session, DeferredStart, EagerStart, SessionEnv, SessionStart},
};
use crate::{
    middleware::TenantRequestMeta,
    observability::{
        inflight_tracker::InFlightRequestTracker,
        metrics::{metrics_labels, Metrics},
    },
    routers::{
        common::{
            realtime_native::{
                intent_from_query, NativeRealtimeLease, NativeRealtimePlaceError,
                NativeRealtimePlaceRequest, NativeRealtimePlacer, RealtimeAllowedOrigins,
                RealtimeLeaseOutcome, REALTIME_INTENT_TRANSCRIPTION,
            },
            snapshot::WorkerRegistry,
        },
        error,
    },
    tenant::{canonical_tenant_key, TenantIdentity},
};

const DRAIN_RETRY_AFTER_SECS: u32 = 2;
const LIMIT_RETRY_AFTER_SECS: u32 = 1;

/// Handles `/v1/realtime` upgrades for regular gRPC workers supporting `RealtimeService`.
pub struct NativeRealtimeHandler {
    placer: Arc<dyn NativeRealtimePlacer>,
    worker_registry: Arc<WorkerRegistry>,
    realtime_registry: Arc<RealtimeRegistry>,
    inflight_tracker: Arc<InFlightRequestTracker>,
    limiter: Arc<NativeRealtimeLimiter>,
}

impl fmt::Debug for NativeRealtimeHandler {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NativeRealtimeHandler")
            .field("placer", &self.placer)
            .field("limiter", &self.limiter)
            .finish()
    }
}

impl NativeRealtimeHandler {
    pub fn new(
        placer: Arc<dyn NativeRealtimePlacer>,
        worker_registry: Arc<WorkerRegistry>,
        realtime_registry: Arc<RealtimeRegistry>,
        inflight_tracker: Arc<InFlightRequestTracker>,
        limits: NativeRealtimeLimits,
    ) -> Self {
        Self {
            placer,
            worker_registry,
            realtime_registry,
            inflight_tracker,
            limiter: Arc::new(NativeRealtimeLimiter::new(limits)),
        }
    }

    #[cfg(any(test, feature = "test-util"))]
    #[must_use]
    pub fn with_overrides(
        &self,
        placer: Arc<dyn NativeRealtimePlacer>,
        limits: NativeRealtimeLimits,
    ) -> Self {
        Self::new(
            placer,
            Arc::clone(&self.worker_registry),
            Arc::clone(&self.realtime_registry),
            Arc::clone(&self.inflight_tracker),
            limits,
        )
    }

    pub async fn handle_ws(self: &Arc<Self>, req: Request<Body>, model_id: &str) -> Response {
        let (mut parts, _body) = req.into_parts();
        let intent = match intent_from_query(parts.uri.query()) {
            Ok(intent) => intent,
            Err(msg) => return error::bad_request("unsupported_intent", msg),
        };
        let requested_model = model_id.trim();
        let metric_model = if requested_model.is_empty() {
            "deferred"
        } else {
            self.worker_registry.metric_model_label(requested_model)
        };
        Metrics::record_router_request(
            metrics_labels::ROUTER_GRPC,
            metrics_labels::BACKEND_REGULAR,
            metrics_labels::CONNECTION_WEBSOCKET,
            metric_model,
            metrics_labels::ENDPOINT_REALTIME,
            "false",
        );

        let upgrade_guard = self.inflight_tracker.track_upgrade();
        if self.inflight_tracker.is_draining() {
            record_router_error(
                metric_model,
                metrics_labels::ERROR_UNAVAILABLE,
                metrics_labels::REASON_OVERLOAD_SHED,
            );
            return with_retry_after(
                error::service_unavailable("gateway_draining", "Gateway is draining"),
                DRAIN_RETRY_AFTER_SECS,
            );
        }

        if let Some(allowed) = parts.extensions.get::<RealtimeAllowedOrigins>() {
            if let Err(response) = check_origin(&parts.headers, &allowed.0) {
                record_router_error(
                    metric_model,
                    metrics_labels::ERROR_VALIDATION,
                    metrics_labels::REASON_INVALID_REQUEST,
                );
                return response;
            }
        }

        let ws = match WebSocketUpgrade::from_request_parts(&mut parts, &()).await {
            Ok(ws) => ws,
            Err(err) => {
                record_router_error(
                    metric_model,
                    metrics_labels::ERROR_VALIDATION,
                    metrics_labels::REASON_INVALID_REQUEST,
                );
                let msg = err.to_string();
                let status = err.into_response().status();
                return error::create_error(status, "websocket_upgrade_required", msg);
            }
        };

        let caller = parts.extensions.get::<TenantRequestMeta>().cloned();
        let tenant = caller.as_ref().map_or_else(
            || canonical_tenant_key(TenantIdentity::Anonymous),
            |meta| meta.tenant_key().clone(),
        );
        let limits = *self.limiter.limits();

        if requested_model.is_empty() {
            if intent != Some(REALTIME_INTENT_TRANSCRIPTION) {
                return error::bad_request(
                    "missing_model",
                    "Missing required 'model' query parameter",
                );
            }
            if !self.placer.supports_deferred_transcription() {
                record_router_error(
                    metric_model,
                    metrics_labels::ERROR_NO_WORKERS,
                    metrics_labels::REASON_NO_AVAILABLE_WORKERS,
                );
                return with_retry_after(
                    error::service_unavailable(
                        "no_available_workers",
                        "No native Realtime gRPC worker is registered for transcription",
                    ),
                    DRAIN_RETRY_AFTER_SECS,
                );
            }
            let pending_permit = match self.limiter.try_acquire_pending(tenant) {
                Ok(permit) => permit,
                Err(kind) => {
                    record_router_error(
                        metric_model,
                        metrics_labels::ERROR_RATE_LIMIT,
                        metrics_labels::REASON_RATE_LIMITED,
                    );
                    return with_retry_after(
                        error::too_many_requests(kind.code(), kind.message()),
                        LIMIT_RETRY_AFTER_SECS,
                    );
                }
            };
            let session_id = new_session_id();
            let entry = self.realtime_registry.register_session(
                session_id.clone(),
                String::new(),
                String::new(),
            );
            let env = SessionEnv {
                _registry_guard: RegistryGuard {
                    registry: Arc::clone(&self.realtime_registry),
                    session_id: session_id.clone(),
                },
                session_id,
                limits,
                limiter: Arc::clone(&self.limiter),
                placer: Arc::clone(&self.placer),
                registry: Arc::clone(&self.realtime_registry),
                tracker: Arc::clone(&self.inflight_tracker),
                cancel_token: entry.cancel_token,
                _upgrade_guard: upgrade_guard,
            };
            let start = SessionStart::Deferred(DeferredStart {
                headers: parts.headers,
                caller,
                pending_permit,
            });
            return ws
                .max_message_size(limits.max_ws_message_bytes)
                .max_frame_size(limits.max_ws_message_bytes)
                .on_upgrade(move |socket| Box::pin(run_session(socket, env, start)));
        }

        if requested_model == UNKNOWN_MODEL_ID
            || self.placer.resolve_model_id(requested_model) == UNKNOWN_MODEL_ID
        {
            record_router_error(
                metric_model,
                metrics_labels::ERROR_NO_WORKERS,
                metrics_labels::REASON_MODEL_NOT_FOUND,
            );
            return error::model_not_found(requested_model);
        }

        let pending_permit = match self.limiter.try_acquire_pending(tenant.clone()) {
            Ok(permit) => permit,
            Err(kind) => {
                record_router_error(
                    metric_model,
                    metrics_labels::ERROR_RATE_LIMIT,
                    metrics_labels::REASON_RATE_LIMITED,
                );
                return with_retry_after(
                    error::too_many_requests(kind.code(), kind.message()),
                    LIMIT_RETRY_AFTER_SECS,
                );
            }
        };
        let active_permit = match self.limiter.try_acquire_active(tenant) {
            Ok(permit) => permit,
            Err(kind) => {
                record_router_error(
                    metric_model,
                    metrics_labels::ERROR_RATE_LIMIT,
                    metrics_labels::REASON_RATE_LIMITED,
                );
                return with_retry_after(
                    error::too_many_requests(kind.code(), kind.message()),
                    LIMIT_RETRY_AFTER_SECS,
                );
            }
        };

        let session_id = new_session_id();
        let params = OpenParams {
            session_id: &session_id,
            requested_model,
            headers: Some(&parts.headers),
            caller: caller.as_ref(),
            client_rate_hz: DEFAULT_CLIENT_SAMPLE_RATE_HZ,
            language: None,
            prompt: None,
            event_id: None,
            deadline: Instant::now() + limits.setup_timeout,
        };
        let opened = match open_with_retry(&self.placer, &limits, &params).await {
            Ok(opened) => opened,
            Err(err) => {
                record_place_error(metric_model, &err);
                return err.into_http_response();
            }
        };
        drop(pending_permit);

        let worker_url = opened.lease.redacted_worker_url().to_string();
        let canonical = opened.lease.canonical_model_id().to_string();
        let entry = self.realtime_registry.register_session(
            session_id.clone(),
            canonical.clone(),
            worker_url.clone(),
        );
        self.realtime_registry
            .set_session_state(&session_id, ConnectionState::Connected);
        info!(
            session_id,
            model = %canonical,
            worker_url,
            dp_rank = opened.ack.dp_rank,
            "Upgrading eager native Realtime transcription WebSocket"
        );

        let env = SessionEnv {
            _registry_guard: RegistryGuard {
                registry: Arc::clone(&self.realtime_registry),
                session_id: session_id.clone(),
            },
            session_id,
            limits,
            limiter: Arc::clone(&self.limiter),
            placer: Arc::clone(&self.placer),
            registry: Arc::clone(&self.realtime_registry),
            tracker: Arc::clone(&self.inflight_tracker),
            cancel_token: entry.cancel_token,
            _upgrade_guard: upgrade_guard,
        };
        let start = SessionStart::Eager(Box::new(EagerStart {
            requested_model: requested_model.to_string(),
            opened,
            active_permit,
        }));
        ws.max_message_size(limits.max_ws_message_bytes)
            .max_frame_size(limits.max_ws_message_bytes)
            .on_upgrade(move |socket| Box::pin(run_session(socket, env, start)))
    }
}

fn record_router_error(model: &str, kind: &'static str, reason: &'static str) {
    Metrics::record_router_error(
        metrics_labels::ROUTER_GRPC,
        metrics_labels::BACKEND_REGULAR,
        metrics_labels::CONNECTION_WEBSOCKET,
        model,
        metrics_labels::ENDPOINT_REALTIME,
        kind,
        reason,
    );
}

fn record_place_error(model: &str, err: &NativeRealtimePlaceError) {
    let (kind, reason) = match err.status {
        StatusCode::TOO_MANY_REQUESTS => (
            metrics_labels::ERROR_RATE_LIMIT,
            metrics_labels::REASON_RATE_LIMITED,
        ),
        StatusCode::SERVICE_UNAVAILABLE => (
            metrics_labels::ERROR_UNAVAILABLE,
            metrics_labels::REASON_OVERLOAD_SHED,
        ),
        StatusCode::NOT_FOUND => (
            metrics_labels::ERROR_NO_WORKERS,
            metrics_labels::REASON_MODEL_NOT_FOUND,
        ),
        StatusCode::GATEWAY_TIMEOUT => (
            metrics_labels::ERROR_TIMEOUT,
            metrics_labels::REASON_DEADLINE,
        ),
        StatusCode::BAD_REQUEST | StatusCode::NOT_IMPLEMENTED => (
            metrics_labels::ERROR_VALIDATION,
            metrics_labels::REASON_INVALID_REQUEST,
        ),
        _ => (
            metrics_labels::ERROR_BACKEND,
            metrics_labels::REASON_ENGINE_ERROR,
        ),
    };
    record_router_error(model, kind, reason);
}

pub(super) struct RegistryGuard {
    registry: Arc<RealtimeRegistry>,
    session_id: String,
}

impl Drop for RegistryGuard {
    fn drop(&mut self) {
        self.registry.remove_session(&self.session_id);
    }
}

pub(super) struct OpenParams<'a> {
    pub(super) session_id: &'a str,
    pub(super) requested_model: &'a str,
    pub(super) headers: Option<&'a HeaderMap>,
    pub(super) caller: Option<&'a TenantRequestMeta>,
    pub(super) client_rate_hz: u32,
    pub(super) language: Option<&'a str>,
    pub(super) prompt: Option<&'a str>,
    pub(super) event_id: Option<&'a str>,
    pub(super) deadline: Instant,
}

pub(super) struct OpenedRealtime {
    pub(super) lease: Box<dyn NativeRealtimeLease>,
    pub(super) ack: OpenAck,
    pub(super) session: RealtimeSession,
    pub(super) worker_limits: RealtimeSessionLimits,
}

const PLACE_TIMEOUT_SLACK: Duration = Duration::from_millis(50);

pub(super) fn worker_model_id(lease: &dyn NativeRealtimeLease) -> &str {
    let advertised = lease.capabilities().model_id.as_str();
    if advertised.is_empty() {
        lease.canonical_model_id()
    } else {
        advertised
    }
}

pub(super) async fn open_with_retry(
    placer: &Arc<dyn NativeRealtimePlacer>,
    limits: &NativeRealtimeLimits,
    params: &OpenParams<'_>,
) -> Result<OpenedRealtime, NativeRealtimePlaceError> {
    let max_attempts = limits.max_open_attempts.max(1);
    let mut excluded: Vec<String> = Vec::with_capacity(max_attempts);
    let mut last_retryable: Option<NativeRealtimePlaceError> = None;

    for _ in 0..max_attempts {
        let now = Instant::now();
        if now >= params.deadline {
            return Err(last_retryable.unwrap_or_else(|| {
                NativeRealtimePlaceError::gateway_timeout(
                    "upstream_timeout",
                    "Timed out waiting to open native Realtime session",
                )
            }));
        }
        let remaining = params.deadline.saturating_duration_since(now);
        let place_req = NativeRealtimePlaceRequest {
            model_id: params.requested_model,
            operation: RealtimeOperation::Transcription,
            protocol_version: PROTOCOL_VERSION,
            headers: params.headers,
            caller: params.caller,
            excluded_workers: &excluded,
            session_id: params.session_id,
            setup_timeout: remaining,
        };
        let place_timeout = remaining.saturating_add(PLACE_TIMEOUT_SLACK);
        let mut lease = match tokio::time::timeout(place_timeout, placer.place(&place_req)).await {
            Ok(Ok(lease)) => lease,
            Ok(Err(mut err)) => {
                if err.retryable {
                    if let Some(wid) = err.failed_worker_id.take() {
                        if !excluded.contains(&wid) {
                            warn!(
                                session_id = params.session_id,
                                code = %err.code,
                                "Pre-open worker placement failed; excluding worker and retrying"
                            );
                            excluded.push(wid);
                            last_retryable = Some(match last_retryable.take() {
                                Some(prev) => merge_retry_after(prev, err),
                                None => err,
                            });
                            continue;
                        }
                    }
                }
                if let Some(prev) = last_retryable.take() {
                    return Err(merge_retry_after(prev, err));
                }
                return Err(err);
            }
            Err(_) => {
                return Err(last_retryable.unwrap_or_else(|| {
                    NativeRealtimePlaceError::gateway_timeout(
                        "upstream_timeout",
                        "Timed out waiting for native Realtime worker placement",
                    )
                }));
            }
        };

        if let Err(err) = validate_against_capabilities(
            lease.capabilities(),
            params.client_rate_hz,
            params.language,
            params.prompt,
            params.event_id.map(str::to_string),
        ) {
            lease.finish(RealtimeLeaseOutcome::Cancelled);
            return Err(NativeRealtimePlaceError::bad_request(err.code, err.message));
        }

        let open_req = OpenSession {
            session_id: params.session_id.to_string(),
            protocol_version: PROTOCOL_VERSION,
            model_id: worker_model_id(lease.as_ref()).to_string(),
            operation: ProtoOperation::Transcription as i32,
            input_format: Some(proto_format(lease.capabilities().native_input_format)),
            turn_detection: TurnDetectionMode::Manual as i32,
            dp_rank: lease.dp_rank(),
            language: params.language.map(str::to_string),
            prompt: params.prompt.map(str::to_string),
            include_provisional_partials: false,
        };
        let worker_id = lease.worker_id().to_string();
        let left = params.deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            lease.finish(RealtimeLeaseOutcome::Cancelled);
            return Err(last_retryable.unwrap_or_else(|| {
                NativeRealtimePlaceError::gateway_timeout(
                    "upstream_timeout",
                    "Timed out waiting to open native Realtime session",
                )
            }));
        }
        let shortened = left < limits.open_timeout;
        let attempt_timeout = limits.open_timeout.min(left);

        if let Err(mut err) = lease.mark_opening() {
            warn!(
                session_id = params.session_id,
                worker = %lease.redacted_worker_url(),
                code = %err.code,
                retryable = err.retryable,
                "Native Realtime lease dispatch transition failed before OpenSession"
            );
            let retryable = err.retryable;
            lease.finish(RealtimeLeaseOutcome::PreOpenRefused {
                retryable,
                retry_after_ms: err.retry_after_ms,
            });
            if retryable {
                if let Some(wid) = err.failed_worker_id.take() {
                    if !excluded.contains(&wid) {
                        excluded.push(wid);
                    }
                }
                last_retryable = Some(match last_retryable.take() {
                    Some(prev) => merge_retry_after(prev, err),
                    None => err,
                });
                continue;
            }
            return Err(err);
        }
        let outcome = tokio::time::timeout(
            attempt_timeout,
            lease
                .client()
                .open_session(open_req, DEFAULT_OUTBOUND_CAPACITY),
        )
        .await;

        match outcome {
            Ok(Ok(OpenOutcome::Opened { ack, session })) => {
                let worker_limits = ack
                    .limits
                    .map(limits_from_proto)
                    .unwrap_or_else(|| lease.capabilities().limits);
                let Some(fmt) = ack.accepted_input_format.as_ref() else {
                    lease.finish(RealtimeLeaseOutcome::Failed { status_code: 502 });
                    return Err(NativeRealtimePlaceError::bad_gateway(
                        "upstream_protocol_error",
                        "Worker OpenAck omitted accepted_input_format",
                    ));
                };
                if fmt.channels != 1
                    || fmt.sample_rate_hz == 0
                    || effective_audio_chunk_bytes(worker_limits).is_none()
                {
                    lease.finish(RealtimeLeaseOutcome::Failed { status_code: 502 });
                    return Err(NativeRealtimePlaceError::bad_gateway(
                        "upstream_protocol_error",
                        "Worker OpenAck returned unusable audio format or frame limits",
                    ));
                }
                if let Err(err) = lease.mark_opened(ack.dp_rank) {
                    warn!(
                        session_id = params.session_id,
                        worker = %lease.redacted_worker_url(),
                        dp_rank = ack.dp_rank,
                        code = %err.code,
                        "Native Realtime lease live transition failed after OpenAck"
                    );
                    drop(session);
                    lease.finish(RealtimeLeaseOutcome::Failed {
                        status_code: err.status.as_u16(),
                    });
                    return Err(err);
                }
                return Ok(OpenedRealtime {
                    lease,
                    ack,
                    session,
                    worker_limits,
                });
            }
            Ok(Ok(OpenOutcome::Rejected(err))) => {
                let worker = lease.redacted_worker_url().to_owned();
                let pe = place_error_from_session_error(&err);
                lease.finish(RealtimeLeaseOutcome::PreOpenRefused {
                    retryable: pe.retryable,
                    retry_after_ms: pe.retry_after_ms,
                });
                if pe.retryable {
                    warn!(
                        session_id = params.session_id,
                        worker = %worker,
                        proto_code = err.code,
                        code = %pe.code,
                        "Pre-open native Realtime refusal; trying another worker"
                    );
                    excluded.push(worker_id);
                    last_retryable = Some(pe);
                    continue;
                }
                warn!(
                    session_id = params.session_id,
                    worker = %worker,
                    proto_code = err.code,
                    code = %pe.code,
                    "Pre-open native Realtime refusal"
                );
                return Err(pe);
            }
            Ok(Ok(OpenOutcome::Closed(closed))) => {
                let worker = lease.redacted_worker_url().to_owned();
                let (retryable, retry_after_ms) = is_retryable_pre_open_close(closed.reason);
                let (_, code, msg) = map_close_reason(closed.reason);
                warn!(
                    session_id = params.session_id,
                    worker = %worker,
                    reason = closed.reason,
                    code,
                    retryable,
                    "Worker closed native Realtime stream before OpenAck"
                );
                let pe = if retryable {
                    NativeRealtimePlaceError::unavailable(code, msg, retry_after_ms, true)
                } else {
                    NativeRealtimePlaceError::bad_gateway(code, msg)
                };
                lease.finish(RealtimeLeaseOutcome::PreOpenRefused {
                    retryable,
                    retry_after_ms,
                });
                if retryable {
                    excluded.push(worker_id);
                    last_retryable = Some(pe);
                    continue;
                }
                return Err(pe);
            }
            Ok(Err(status)) => {
                warn!(
                    session_id = params.session_id,
                    worker = %lease.redacted_worker_url(),
                    code = ?status.code(),
                    message = %status.message(),
                    "Pre-open native Realtime RPC failed"
                );
                let pe = place_error_from_pre_open_status(&status);
                let retryable = pe.retryable;
                let retry_after_ms = pe.retry_after_ms;
                if retryable {
                    lease.finish(RealtimeLeaseOutcome::PreOpenRefused {
                        retryable: true,
                        retry_after_ms,
                    });
                    excluded.push(worker_id);
                    last_retryable = Some(pe);
                    continue;
                }
                lease.finish(RealtimeLeaseOutcome::Failed {
                    status_code: pe.status.as_u16(),
                });
                return Err(pe);
            }
            Err(_) => {
                warn!(
                    session_id = params.session_id,
                    worker = %lease.redacted_worker_url(),
                    shortened,
                    "Timed out waiting for worker OpenAck"
                );
                let outcome = if shortened {
                    RealtimeLeaseOutcome::Cancelled
                } else {
                    RealtimeLeaseOutcome::Failed { status_code: 504 }
                };
                lease.finish(outcome);
                let timeout_err = NativeRealtimePlaceError::gateway_timeout(
                    "upstream_timeout",
                    "Timed out waiting for worker OpenAck",
                );
                return Err(if shortened {
                    last_retryable.unwrap_or(timeout_err)
                } else {
                    timeout_err
                });
            }
        }
    }

    Err(last_retryable.unwrap_or_else(|| {
        NativeRealtimePlaceError::capacity_exhausted(
            "All native Realtime workers refused session open",
            Some(1_000),
        )
    }))
}

fn merge_retry_after(
    prev: NativeRealtimePlaceError,
    next: NativeRealtimePlaceError,
) -> NativeRealtimePlaceError {
    if prev.status == StatusCode::SERVICE_UNAVAILABLE
        && next.status == StatusCode::SERVICE_UNAVAILABLE
    {
        NativeRealtimePlaceError {
            retry_after_ms: prev.retry_after_ms.or(next.retry_after_ms),
            ..prev
        }
    } else if next.retryable {
        next
    } else {
        NativeRealtimePlaceError {
            retry_after_ms: prev.retry_after_ms.or(next.retry_after_ms),
            ..prev
        }
    }
}

pub(super) fn limits_from_proto(limits: ProtoLimits) -> RealtimeSessionLimits {
    RealtimeSessionLimits {
        max_frame_bytes: limits.max_frame_bytes,
        max_audio_chunk_bytes: limits.max_audio_chunk_bytes,
        max_buffered_bytes: limits.max_buffered_bytes,
        max_buffered_audio_ms: limits.max_buffered_audio_ms,
        max_utterance_duration_ms: limits.max_utterance_duration_ms,
        setup_timeout_ms: limits.setup_timeout_ms,
        idle_timeout_ms: limits.idle_timeout_ms,
        max_context_tokens: limits.max_context_tokens,
    }
}

fn check_origin(headers: &HeaderMap, allowed: &[String]) -> Result<(), Response> {
    let mut origins = headers.get_all(ORIGIN).iter();
    if let Some(origin) = origins.next() {
        let ok = origin.to_str().is_ok_and(|value| {
            value != "null" && allowed.iter().any(|item| item != "*" && item == value)
        });
        if !ok || origins.next().is_some() {
            return Err(error::create_error(
                StatusCode::FORBIDDEN,
                "websocket_origin_forbidden",
                "WebSocket Origin is not allowed",
            ));
        }
    }
    Ok(())
}

fn with_retry_after(mut response: Response, secs: u32) -> Response {
    response
        .headers_mut()
        .insert(RETRY_AFTER, HeaderValue::from(secs.max(1)));
    response
}

#[cfg(test)]
#[path = "../../../../tests/unit/routers/grpc/realtime/tests/mod.rs"]
mod tests;
