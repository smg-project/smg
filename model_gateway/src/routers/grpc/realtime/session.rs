//! Two-phase bidirectional WebSocket session loop over `RealtimeService::Session`.

use std::{
    collections::{BTreeMap, VecDeque},
    future::Future,
    sync::Arc,
    time::Duration,
};

use axum::{
    extract::ws::{CloseFrame, Message, WebSocket},
    http::HeaderMap,
};
use bytes::Bytes;
use futures::{
    stream::{SplitSink, SplitStream},
    SinkExt, StreamExt,
};
use openai_protocol::realtime_events::ServerEvent;
use smg_external_router::realtime::{registry::ConnectionState, RealtimeRegistry};
use smg_grpc_client::{
    realtime::{
        samples_to_ms, OpenOutcome, RealtimeSession, RealtimeSessionReceiver,
        RealtimeSessionSender, DEFAULT_OUTBOUND_CAPACITY, PROTOCOL_VERSION,
    },
    realtime_proto::{
        server_frame::Payload as ServerPayload, AudioEncoding, AudioFormat as ProtoAudioFormat,
        CloseReason, ErrorCode, OpenAck, OpenSession, PartialKind,
        RealtimeOperation as ProtoOperation, ServerFrame, TurnDetectionMode,
    },
};
use smg_worker::realtime::{RealtimeAudioFormat, RealtimeSessionLimits};
use tokio::{
    sync::{mpsc, oneshot},
    time::{Instant, MissedTickBehavior},
};
use tokio_util::sync::CancellationToken;
use tracing::{debug, info, trace, warn};

use super::{
    audio::{AudioPipeline, PcmChunk},
    limiter::{ActivePermit, NativeRealtimeLimiter, NativeRealtimeLimits, PendingPermit},
    open_with_retry,
    protocol::{
        client_error_json, error_event_json, failed_event_json, http_status_for_grpc_status,
        languages_from_proto, map_close_reason, map_proto_error_code, new_event_id, new_item_id,
        parse_client_event, place_error_from_pre_open_status, place_error_from_session_error,
        sanitize_status_message, serialize_server_event, serialize_session_event, usage_from_proto,
        validate_against_capabilities, EffectiveSessionConfig, FieldPatch, ParsedClientEvent,
        SessionUpdatePatch,
    },
    OpenParams, OpenedRealtime, RegistryGuard,
};
use crate::{
    middleware::TenantRequestMeta,
    observability::inflight_tracker::{InFlightRequestTracker, UpgradeGuard},
    routers::common::realtime_native::{
        NativeRealtimeLease, NativeRealtimePlacer, RealtimeLeaseOutcome,
    },
};

const WS_OUT_CAPACITY: usize = 128;
const WS_OUT_HEADROOM: usize = 4;
const GRPC_CMD_CAPACITY: usize = 32;
const MAX_DEFERRED_BYTES: usize = 1024 * 1024;
const MAX_DEFERRED_COMMITS: usize = 1;
const REOPEN_CLOSE_WAIT: Duration = Duration::from_secs(2);
const GRACEFUL_CLOSE_TIMEOUT: Duration = Duration::from_millis(500);
const WS_JSON_ENVELOPE_HEADROOM_BYTES: usize = 1024;

fn max_single_pcm_bytes(max_ws_message_bytes: usize) -> usize {
    ((max_ws_message_bytes.saturating_sub(WS_JSON_ENVELOPE_HEADROOM_BYTES) / 4) * 3) & !1
}

fn is_ws_message_too_long(err: &axum::Error) -> bool {
    // `axum::Error` erases `tungstenite::Error` without a direct `smg` dependency.
    err.to_string()
        .contains("Space limit exceeded: Message too long")
}

async fn send_frame_too_large_close(ws_out_tx: &mpsc::Sender<WsOut>, max_ws_message_bytes: usize) {
    let _ = send_text(
        ws_out_tx,
        error_event_json(
            "invalid_request_error",
            "frame_too_large",
            format!("WebSocket message exceeds maximum size of {max_ws_message_bytes} bytes"),
            None,
            None,
        ),
    )
    .await;
    send_close(ws_out_tx, 1009, "Message too big").await;
}

pub(super) struct SessionEnv {
    pub(super) session_id: String,
    pub(super) limits: NativeRealtimeLimits,
    pub(super) limiter: Arc<NativeRealtimeLimiter>,
    pub(super) placer: Arc<dyn NativeRealtimePlacer>,
    pub(super) registry: Arc<RealtimeRegistry>,
    pub(super) tracker: Arc<InFlightRequestTracker>,
    pub(super) cancel_token: CancellationToken,
    pub(super) _registry_guard: RegistryGuard,
    pub(super) _upgrade_guard: UpgradeGuard,
}

pub(super) struct EagerStart {
    pub(super) requested_model: String,
    pub(super) opened: OpenedRealtime,
    pub(super) active_permit: ActivePermit,
}

pub(super) struct DeferredStart {
    pub(super) headers: HeaderMap,
    pub(super) caller: Option<TenantRequestMeta>,
    pub(super) pending_permit: PendingPermit,
}

pub(super) enum SessionStart {
    Eager(Box<EagerStart>),
    Deferred(DeferredStart),
}

enum WsOut {
    Text(String),
    Ping(Bytes),
    Pong(Bytes),
    Close(Option<CloseFrame>),
}

enum GrpcCmd {
    Append {
        generation: u64,
        chunk: PcmChunk,
        sample_offset: u64,
    },
    Commit {
        generation: u64,
        item_id: String,
        total_samples: u64,
    },
    Clear {
        generation: u64,
    },
    Close {
        reason: CloseReason,
        message: &'static str,
    },
}

struct UtteranceRecord {
    item_id: String,
    committed: bool,
    last_partial_seq: u64,
    fallback_duration_ms: u32,
}

struct BoundContext {
    requested_model: String,
    lease: Box<dyn NativeRealtimeLease>,
    ack: OpenAck,
    config: EffectiveSessionConfig,
    audio: AudioPipeline,
    worker_limits: RealtimeSessionLimits,
    pinned_dp_rank: u32,
    reopen_count: u32,
}

enum EpochExit {
    Done {
        outcome: RealtimeLeaseOutcome,
        flush_close: bool,
    },
    Reopen {
        update_event_id: Option<String>,
        new_config: EffectiveSessionConfig,
        new_client_rate_hz: u32,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GrpcWriteFailure {
    Timeout,
    Closed,
}

struct GrpcWriterHandle {
    cmd_tx: mpsc::Sender<GrpcCmd>,
    fail_rx: oneshot::Receiver<GrpcWriteFailure>,
}

fn take_grpc_write_failure(fail_rx: &mut oneshot::Receiver<GrpcWriteFailure>) -> GrpcWriteFailure {
    fail_rx.try_recv().unwrap_or(GrpcWriteFailure::Closed)
}

struct CancelOnDrop(CancellationToken);

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.cancel();
    }
}

pub(super) async fn run_session(socket: WebSocket, env: SessionEnv, start: SessionStart) {
    let (ws_tx, mut ws_rx) = socket.split();
    let (ws_out_tx, ws_out_rx) = mpsc::channel(WS_OUT_CAPACITY);
    let writer_cancel = CancellationToken::new();

    let writer = run_ws_writer(
        ws_tx,
        ws_out_rx,
        env.limits.write_timeout,
        writer_cancel.clone(),
        env.session_id.clone(),
    );

    let driver = async {
        match start {
            SessionStart::Eager(eager) => {
                let _active = eager.active_permit;
                let config = EffectiveSessionConfig {
                    model: Some(eager.requested_model.clone()),
                    ..EffectiveSessionConfig::default()
                };
                if !send_text(
                    &ws_out_tx,
                    serialize_session_event(true, &env.session_id, &config),
                )
                .await
                {
                    eager.opened.lease.finish(RealtimeLeaseOutcome::Cancelled);
                    return;
                }
                let (bound, session) =
                    match make_bound_context(eager.requested_model, eager.opened, config, &env) {
                        Ok(pair) => pair,
                        Err((lease, code, msg)) => {
                            let _ = send_text(
                                &ws_out_tx,
                                error_event_json("server_error", code, msg, None, None),
                            )
                            .await;
                            send_close(&ws_out_tx, 1011, "Invalid worker session configuration")
                                .await;
                            lease.finish(RealtimeLeaseOutcome::Failed { status_code: 502 });
                            return;
                        }
                    };
                run_bound_session(&mut ws_rx, &ws_out_tx, &writer_cancel, &env, bound, session)
                    .await;
            }
            SessionStart::Deferred(deferred) => {
                let Some((bound, session, active_permit)) =
                    run_pending_bind(&mut ws_rx, &ws_out_tx, &writer_cancel, &env, deferred).await
                else {
                    return;
                };
                let _active = active_permit;
                run_bound_session(&mut ws_rx, &ws_out_tx, &writer_cancel, &env, bound, session)
                    .await;
            }
        }
        drop(ws_out_tx);
    };

    tokio::join!(driver, writer);
    debug!(session_id = %env.session_id, "Native Realtime WebSocket session ended");
}

type BoundContextResult =
    Result<(BoundContext, RealtimeSession), (Box<dyn NativeRealtimeLease>, &'static str, String)>;

fn make_bound_context(
    requested_model: String,
    opened: OpenedRealtime,
    config: EffectiveSessionConfig,
    env: &SessionEnv,
) -> BoundContextResult {
    let worker_rate_hz = opened
        .ack
        .accepted_input_format
        .as_ref()
        .map_or(0, |fmt| fmt.sample_rate_hz);
    let max_single_pcm = max_single_pcm_bytes(env.limits.max_ws_message_bytes);
    let audio = match AudioPipeline::new(
        config.client_sample_rate_hz,
        worker_rate_hz,
        opened.worker_limits,
        max_single_pcm,
    ) {
        Ok(audio) => audio,
        Err(err) => return Err((opened.lease, err.code, err.message)),
    };
    let pinned_dp_rank = opened.ack.dp_rank;
    Ok((
        BoundContext {
            requested_model,
            lease: opened.lease,
            ack: opened.ack,
            config,
            audio,
            worker_limits: opened.worker_limits,
            pinned_dp_rank,
            reopen_count: 0,
        },
        opened.session,
    ))
}

async fn run_ws_writer(
    mut ws_tx: SplitSink<WebSocket, Message>,
    mut rx: mpsc::Receiver<WsOut>,
    write_timeout: Duration,
    writer_cancel: CancellationToken,
    session_id: String,
) {
    while let Some(item) = rx.recv().await {
        let is_close = matches!(item, WsOut::Close(_));
        let msg = match item {
            WsOut::Text(text) => Message::Text(text.into()),
            WsOut::Ping(bytes) => Message::Ping(bytes),
            WsOut::Pong(bytes) => Message::Pong(bytes),
            WsOut::Close(frame) => Message::Close(frame),
        };
        let sent = tokio::time::timeout(write_timeout, ws_tx.send(msg)).await;
        match sent {
            Ok(Ok(())) if is_close => return,
            Ok(Ok(())) => {}
            Ok(Err(err)) => {
                debug!(session_id, error = %err, "WebSocket write failed");
                writer_cancel.cancel();
                return;
            }
            Err(_) => {
                warn!(session_id, "WebSocket write timed out");
                writer_cancel.cancel();
                return;
            }
        }
    }
}

async fn send_grpc_bounded(
    fut: impl Future<Output = Result<u64, tonic::Status>>,
    timeout: Duration,
    cancel: &CancellationToken,
) -> Result<Result<u64, tonic::Status>, Option<GrpcWriteFailure>> {
    tokio::select! {
        biased;
        () = cancel.cancelled() => Err(None),
        res = tokio::time::timeout(timeout, fut) => match res {
            Ok(inner) => Ok(inner),
            Err(_) => Err(Some(GrpcWriteFailure::Timeout)),
        },
    }
}

async fn run_grpc_writer(
    mut sender: RealtimeSessionSender,
    mut rx: mpsc::Receiver<GrpcCmd>,
    send_timeout: Duration,
    cancel: CancellationToken,
    done: CancellationToken,
    fail_tx: oneshot::Sender<GrpcWriteFailure>,
) -> Result<(), GrpcWriteFailure> {
    let _done_guard = CancelOnDrop(done);
    let close_timeout = send_timeout.min(REOPEN_CLOSE_WAIT);
    loop {
        let cmd = tokio::select! {
            biased;
            () = cancel.cancelled() => {
                sender.half_close();
                return Ok(());
            }
            cmd = rx.recv() => match cmd {
                Some(cmd) => cmd,
                None => {
                    sender.half_close();
                    return Ok(());
                }
            },
        };
        let is_close = matches!(cmd, GrpcCmd::Close { .. });
        let outcome = match cmd {
            GrpcCmd::Append {
                generation,
                chunk,
                sample_offset,
            } => {
                send_grpc_bounded(
                    sender.append(generation, chunk.bytes, sample_offset),
                    send_timeout,
                    &cancel,
                )
                .await
            }
            GrpcCmd::Commit {
                generation,
                item_id,
                total_samples,
            } => {
                send_grpc_bounded(
                    sender.commit(generation, item_id, total_samples),
                    send_timeout,
                    &cancel,
                )
                .await
            }
            GrpcCmd::Clear { generation } => {
                send_grpc_bounded(sender.clear(generation), send_timeout, &cancel).await
            }
            GrpcCmd::Close { reason, message } => {
                send_grpc_bounded(sender.close(reason, message), close_timeout, &cancel).await
            }
        };
        match outcome {
            Ok(Ok(_)) if is_close => return Ok(()),
            Ok(Ok(_)) => {}
            Err(None) => {
                sender.half_close();
                return Ok(());
            }
            Ok(Err(_)) => {
                let _ = fail_tx.send(GrpcWriteFailure::Closed);
                sender.half_close();
                return Err(GrpcWriteFailure::Closed);
            }
            Err(Some(failure)) => {
                let _ = fail_tx.send(failure);
                sender.half_close();
                return Err(failure);
            }
        }
    }
}

async fn run_pending_bind(
    ws_rx: &mut SplitStream<WebSocket>,
    ws_out_tx: &mpsc::Sender<WsOut>,
    writer_cancel: &CancellationToken,
    env: &SessionEnv,
    deferred: DeferredStart,
) -> Option<(BoundContext, RealtimeSession, ActivePermit)> {
    let mut pending_permit = Some(deferred.pending_permit);
    let initial_cfg = EffectiveSessionConfig::default();
    if !send_text(
        ws_out_tx,
        serialize_session_event(true, &env.session_id, &initial_cfg),
    )
    .await
    {
        return None;
    }

    let setup_deadline = Instant::now() + env.limits.setup_timeout;
    let mut heartbeat = tokio::time::interval_at(
        Instant::now() + env.limits.heartbeat_interval,
        env.limits.heartbeat_interval,
    );
    heartbeat.set_missed_tick_behavior(MissedTickBehavior::Delay);
    let mut consecutive_errors = 0usize;

    loop {
        let incoming = tokio::select! {
            biased;
            () = env.tracker.draining() => {
                let _ = send_text(
                    ws_out_tx,
                    error_event_json("server_error", "gateway_draining", "Gateway is draining", None, None),
                ).await;
                send_close(ws_out_tx, 1012, "Gateway is draining").await;
                return None;
            }
            () = env.cancel_token.cancelled() => {
                let _ = send_text(
                    ws_out_tx,
                    error_event_json("server_error", "session_cancelled", "Session cancelled", None, None),
                ).await;
                send_close(ws_out_tx, 1001, "Session cancelled").await;
                return None;
            }
            () = writer_cancel.cancelled() => return None,
            () = tokio::time::sleep_until(setup_deadline) => {
                let _ = send_text(
                    ws_out_tx,
                    error_event_json(
                        "invalid_request_error",
                        "session_setup_timeout",
                        "Timed out waiting for session.update with transcription model",
                        None,
                        None,
                    ),
                ).await;
                send_close(ws_out_tx, 1008, "Session setup timed out").await;
                return None;
            }
            _ = heartbeat.tick() => {
                let _ = ws_out_tx.try_send(WsOut::Ping(Bytes::new()));
                continue;
            }
            msg = ws_rx.next() => msg,
        };

        let text = match incoming {
            Some(Ok(Message::Text(text))) => text,
            Some(Ok(Message::Ping(bytes))) => {
                let _ = ws_out_tx.try_send(WsOut::Pong(bytes));
                continue;
            }
            Some(Ok(Message::Pong(_))) => continue,
            Some(Ok(Message::Binary(_))) => {
                if !record_client_error(
                    ws_out_tx,
                    &mut consecutive_errors,
                    env.limits.max_consecutive_client_errors,
                    error_event_json(
                        "invalid_request_error",
                        "invalid_message_type",
                        "Expected JSON text frame",
                        None,
                        None,
                    ),
                )
                .await
                {
                    return None;
                }
                continue;
            }
            Some(Ok(Message::Close(_))) | None => return None,
            Some(Err(err)) => {
                if is_ws_message_too_long(&err) {
                    send_frame_too_large_close(ws_out_tx, env.limits.max_ws_message_bytes).await;
                }
                return None;
            }
        };

        let parsed = match parse_client_event(&text) {
            Ok(ev) => ev,
            Err(err) => {
                if !record_client_error(
                    ws_out_tx,
                    &mut consecutive_errors,
                    env.limits.max_consecutive_client_errors,
                    client_error_json(err),
                )
                .await
                {
                    return None;
                }
                continue;
            }
        };

        match parsed {
            ParsedClientEvent::AudioAppend { event_id, .. }
            | ParsedClientEvent::AudioClear { event_id }
            | ParsedClientEvent::AudioCommit { event_id } => {
                if !record_client_error(
                    ws_out_tx,
                    &mut consecutive_errors,
                    env.limits.max_consecutive_client_errors,
                    error_event_json(
                        "invalid_request_error",
                        "session_not_configured",
                        "Send session.update with session.audio.input.transcription.model before audio events",
                        None,
                        event_id,
                    ),
                )
                .await
                {
                    return None;
                }
            }
            ParsedClientEvent::Unsupported {
                event_id,
                event_type,
            } => {
                if !record_client_error(
                    ws_out_tx,
                    &mut consecutive_errors,
                    env.limits.max_consecutive_client_errors,
                    error_event_json(
                        "invalid_request_error",
                        "unsupported_event",
                        format!("Unsupported event type '{event_type}'"),
                        Some("type"),
                        event_id,
                    ),
                )
                .await
                {
                    return None;
                }
            }
            ParsedClientEvent::SessionUpdate { event_id, patch } => {
                let Some(model) = patch.model else {
                    if !record_client_error(
                        ws_out_tx,
                        &mut consecutive_errors,
                        env.limits.max_consecutive_client_errors,
                        error_event_json(
                            "invalid_request_error",
                            "missing_required_parameter",
                            "session.update must specify session.audio.input.transcription.model",
                            Some("session.audio.input.transcription.model"),
                            event_id,
                        ),
                    )
                    .await
                    {
                        return None;
                    }
                    continue;
                };
                let client_rate_hz = patch
                    .client_sample_rate_hz
                    .unwrap_or(initial_cfg.client_sample_rate_hz);
                let language = match patch.language {
                    FieldPatch::Set(v) => Some(v),
                    FieldPatch::Clear | FieldPatch::Omitted => None,
                };
                let prompt = match patch.prompt {
                    FieldPatch::Set(v) => Some(v),
                    FieldPatch::Clear | FieldPatch::Omitted => None,
                };
                let permit = pending_permit.take()?;
                let active_permit = match env.limiter.promote(permit) {
                    Ok(active) => active,
                    Err(kind) => {
                        let _ = send_text(
                            ws_out_tx,
                            error_event_json(
                                "rate_limit_error",
                                kind.code(),
                                kind.message(),
                                None,
                                event_id,
                            ),
                        )
                        .await;
                        send_close(ws_out_tx, 1013, kind.message()).await;
                        return None;
                    }
                };
                let params = OpenParams {
                    session_id: &env.session_id,
                    requested_model: &model,
                    headers: Some(&deferred.headers),
                    caller: deferred.caller.as_ref(),
                    client_rate_hz,
                    language: language.as_deref(),
                    prompt: prompt.as_deref(),
                    event_id: event_id.as_deref(),
                    deadline: setup_deadline,
                };
                consecutive_errors = 0;
                let open_fut = open_with_retry(&env.placer, &env.limits, &params);
                let opened = tokio::select! {
                    biased;
                    () = env.tracker.draining() => {
                        let _ = send_text(
                            ws_out_tx,
                            error_event_json("server_error", "gateway_draining", "Gateway is draining", None, event_id),
                        ).await;
                        send_close(ws_out_tx, 1012, "Gateway is draining").await;
                        return None;
                    }
                    () = env.cancel_token.cancelled() => {
                        send_close(ws_out_tx, 1001, "Session cancelled").await;
                        return None;
                    }
                    () = writer_cancel.cancelled() => return None,
                    () = reject_frames_while_binding(
                        ws_rx,
                        ws_out_tx,
                        &mut consecutive_errors,
                        env.limits.max_consecutive_client_errors,
                        env.limits.max_ws_message_bytes,
                    ) => return None,
                    res = open_fut => res,
                };

                let opened = match opened {
                    Ok(opened) => opened,
                    Err(place_err) => {
                        let close_code = place_err.ws_close_code();
                        let _ = send_text(
                            ws_out_tx,
                            serialize_server_event(&ServerEvent::Error {
                                event_id: new_event_id(),
                                error: place_err.to_realtime_error(event_id),
                            }),
                        )
                        .await;
                        send_close(ws_out_tx, close_code, "Failed to bind transcription session")
                            .await;
                        return None;
                    }
                };

                let effective_cfg = EffectiveSessionConfig {
                    model: Some(model.clone()),
                    client_sample_rate_hz: client_rate_hz,
                    language,
                    prompt,
                };
                let (bound, session) = match make_bound_context(model, opened, effective_cfg, env) {
                    Ok(pair) => pair,
                    Err((lease, code, msg)) => {
                        let _ = send_text(
                            ws_out_tx,
                            error_event_json("server_error", code, msg, None, event_id),
                        )
                        .await;
                        send_close(ws_out_tx, 1011, "Invalid worker session configuration").await;
                        lease.finish(RealtimeLeaseOutcome::Failed { status_code: 502 });
                        return None;
                    }
                };
                env.registry
                    .set_session_state(&env.session_id, ConnectionState::Connected);
                info!(
                    session_id = %env.session_id,
                    model = %bound.lease.canonical_model_id(),
                    worker_url = %bound.lease.redacted_worker_url(),
                    dp_rank = bound.pinned_dp_rank,
                    client_rate_hz = bound.config.client_sample_rate_hz,
                    worker_rate_hz = bound.audio.worker_rate_hz(),
                    "Bound native Realtime transcription session"
                );
                if !send_text(
                    ws_out_tx,
                    serialize_session_event(false, &env.session_id, &bound.config),
                )
                .await
                {
                    bound.lease.finish(RealtimeLeaseOutcome::Cancelled);
                    return None;
                }
                return Some((bound, session, active_permit));
            }
        }
    }
}

async fn reject_frames_while_binding(
    ws_rx: &mut SplitStream<WebSocket>,
    ws_out_tx: &mpsc::Sender<WsOut>,
    consecutive_errors: &mut usize,
    max_errors: usize,
    max_ws_message_bytes: usize,
) {
    while let Some(msg) = ws_rx.next().await {
        let text = match msg {
            Ok(Message::Text(text)) => text,
            Ok(Message::Ping(bytes)) => {
                let _ = ws_out_tx.try_send(WsOut::Pong(bytes));
                continue;
            }
            Ok(Message::Pong(_)) => continue,
            Ok(Message::Binary(_)) => {
                if !record_client_error(
                    ws_out_tx,
                    consecutive_errors,
                    max_errors,
                    error_event_json(
                        "invalid_request_error",
                        "invalid_message_type",
                        "Expected JSON text frame",
                        None,
                        None,
                    ),
                )
                .await
                {
                    return;
                }
                continue;
            }
            Ok(Message::Close(_)) => return,
            Err(err) => {
                if is_ws_message_too_long(&err) {
                    send_frame_too_large_close(ws_out_tx, max_ws_message_bytes).await;
                }
                return;
            }
        };
        let (payload, count_as_invalid) = match parse_client_event(&text) {
            Err(err) => (client_error_json(err), true),
            Ok(
                ParsedClientEvent::AudioAppend { event_id, .. }
                | ParsedClientEvent::AudioClear { event_id }
                | ParsedClientEvent::AudioCommit { event_id },
            ) => (
                error_event_json(
                    "invalid_request_error",
                    "session_not_configured",
                    "Session is still binding; wait for session.updated before sending audio events",
                    None,
                    event_id,
                ),
                false,
            ),
            Ok(ParsedClientEvent::SessionUpdate { event_id, .. }) => (
                error_event_json(
                    "invalid_request_error",
                    "session_not_configured",
                    "Session update already in progress; wait for session.updated",
                    None,
                    event_id,
                ),
                false,
            ),
            Ok(ParsedClientEvent::Unsupported {
                event_id,
                event_type,
            }) => (
                error_event_json(
                    "invalid_request_error",
                    "unsupported_event",
                    format!("Unsupported event type '{event_type}'"),
                    Some("type"),
                    event_id,
                ),
                true,
            ),
        };
        if count_as_invalid {
            if !record_client_error(ws_out_tx, consecutive_errors, max_errors, payload).await {
                return;
            }
        } else if !send_text(ws_out_tx, payload).await {
            return;
        }
    }
}

async fn run_bound_session(
    ws_rx: &mut SplitStream<WebSocket>,
    ws_out_tx: &mpsc::Sender<WsOut>,
    writer_cancel: &CancellationToken,
    env: &SessionEnv,
    mut bound: BoundContext,
    mut session: RealtimeSession,
) {
    let outcome = loop {
        let (grpc_tx, mut grpc_rx) = session.split();
        let (grpc_cmd_tx, grpc_cmd_rx) = mpsc::channel(GRPC_CMD_CAPACITY);
        let grpc_cancel = CancellationToken::new();
        let grpc_done = CancellationToken::new();
        let (grpc_fail_tx, grpc_fail_rx) = oneshot::channel();
        let grpc_writer = run_grpc_writer(
            grpc_tx,
            grpc_cmd_rx,
            env.limits.grpc_send_timeout,
            grpc_cancel.clone(),
            grpc_done.clone(),
            grpc_fail_tx,
        );
        let epoch_fut = async {
            let exit = run_bound_epoch(
                ws_rx,
                ws_out_tx,
                &mut grpc_rx,
                GrpcWriterHandle {
                    cmd_tx: grpc_cmd_tx,
                    fail_rx: grpc_fail_rx,
                },
                writer_cancel,
                env,
                &mut bound,
            )
            .await;
            let grace = match &exit {
                EpochExit::Reopen { .. } => env.limits.grpc_send_timeout.min(REOPEN_CLOSE_WAIT),
                EpochExit::Done {
                    flush_close: true, ..
                } => env.limits.grpc_send_timeout.min(GRACEFUL_CLOSE_TIMEOUT),
                EpochExit::Done {
                    flush_close: false, ..
                } => Duration::ZERO,
            };
            let close_timed_out = !grace.is_zero()
                && tokio::time::timeout(grace, grpc_done.cancelled())
                    .await
                    .is_err();
            grpc_cancel.cancel();
            (exit, close_timed_out)
        };
        let ((exit, close_timed_out), writer_res) = tokio::join!(epoch_fut, grpc_writer);
        match exit {
            EpochExit::Done { outcome, .. } => break outcome,
            EpochExit::Reopen {
                update_event_id,
                new_config,
                new_client_rate_hz,
            } => {
                let failure = writer_res
                    .err()
                    .or_else(|| close_timed_out.then_some(GrpcWriteFailure::Timeout));
                if let Some(failure) = failure {
                    warn!(
                        session_id = %env.session_id,
                        worker = %bound.lease.redacted_worker_url(),
                        ?failure,
                        "Failed to close native Realtime worker stream before reopen"
                    );
                    let (code, msg, status_code) = match failure {
                        GrpcWriteFailure::Timeout => (
                            "upstream_timeout",
                            "Timed out closing worker stream before session update",
                            504,
                        ),
                        GrpcWriteFailure::Closed => (
                            "upstream_connection_closed",
                            "Worker stream closed before session update",
                            502,
                        ),
                    };
                    let _ = send_text(
                        ws_out_tx,
                        error_event_json("server_error", code, msg, None, update_event_id),
                    )
                    .await;
                    send_close(ws_out_tx, 1011, "Worker failed while updating session").await;
                    break RealtimeLeaseOutcome::Failed { status_code };
                }
                let _ = tokio::time::timeout(REOPEN_CLOSE_WAIT, async {
                    while let Ok(Some(frame)) = grpc_rx.next_frame().await {
                        if matches!(frame.payload, Some(ServerPayload::Closed(_))) {
                            break;
                        }
                    }
                })
                .await;
                drop(grpc_rx);

                bound.reopen_count = bound.reopen_count.saturating_add(1);
                let worker_session_id = format!("{}:r{}", env.session_id, bound.reopen_count);
                let open_req = OpenSession {
                    session_id: worker_session_id,
                    protocol_version: PROTOCOL_VERSION,
                    model_id: super::worker_model_id(bound.lease.as_ref()).to_string(),
                    operation: ProtoOperation::Transcription as i32,
                    input_format: Some(proto_format(
                        bound.lease.capabilities().native_input_format,
                    )),
                    turn_detection: TurnDetectionMode::Manual as i32,
                    dp_rank: Some(bound.pinned_dp_rank),
                    language: new_config.language.clone(),
                    prompt: new_config.prompt.clone(),
                    include_provisional_partials: false,
                };
                if let Err(err) = bound.lease.mark_opening() {
                    warn!(
                        session_id = %env.session_id,
                        worker = %bound.lease.redacted_worker_url(),
                        code = %err.code,
                        "Native Realtime lease dispatch transition failed before reopen"
                    );
                    let close = err.ws_close_code();
                    let _ = send_text(
                        ws_out_tx,
                        serialize_server_event(&ServerEvent::Error {
                            event_id: new_event_id(),
                            error: err.to_realtime_error(update_event_id),
                        }),
                    )
                    .await;
                    send_close(ws_out_tx, close, "Failed to update transcription hints").await;
                    break RealtimeLeaseOutcome::Failed {
                        status_code: err.status.as_u16(),
                    };
                }
                let reopened = tokio::time::timeout(
                    env.limits.open_timeout,
                    bound
                        .lease
                        .client()
                        .open_session(open_req, DEFAULT_OUTBOUND_CAPACITY),
                )
                .await;
                match reopened {
                    Ok(Ok(OpenOutcome::Opened { ack, session: next })) => {
                        let worker_rate_hz = ack
                            .accepted_input_format
                            .as_ref()
                            .map_or(0, |f| f.sample_rate_hz);
                        let worker_limits = ack
                            .limits
                            .map(super::limits_from_proto)
                            .unwrap_or(bound.worker_limits);
                        let max_single_pcm = max_single_pcm_bytes(env.limits.max_ws_message_bytes);
                        match AudioPipeline::new(
                            new_client_rate_hz,
                            worker_rate_hz,
                            worker_limits,
                            max_single_pcm,
                        ) {
                            Ok(audio) => {
                                if let Err(err) = bound.lease.mark_opened(ack.dp_rank) {
                                    warn!(
                                        session_id = %env.session_id,
                                        worker = %bound.lease.redacted_worker_url(),
                                        dp_rank = ack.dp_rank,
                                        code = %err.code,
                                        "Native Realtime lease live transition failed after reopen"
                                    );
                                    drop(next);
                                    let close = err.ws_close_code();
                                    let _ = send_text(
                                        ws_out_tx,
                                        serialize_server_event(&ServerEvent::Error {
                                            event_id: new_event_id(),
                                            error: err.to_realtime_error(update_event_id),
                                        }),
                                    )
                                    .await;
                                    send_close(
                                        ws_out_tx,
                                        close,
                                        "Failed to update transcription hints",
                                    )
                                    .await;
                                    break RealtimeLeaseOutcome::Failed {
                                        status_code: err.status.as_u16(),
                                    };
                                }
                                bound.pinned_dp_rank = ack.dp_rank;
                                bound.ack = ack;
                                bound.worker_limits = worker_limits;
                                bound.audio = audio;
                                bound.config = new_config;
                                session = next;
                                if !send_text(
                                    ws_out_tx,
                                    serialize_session_event(false, &env.session_id, &bound.config),
                                )
                                .await
                                {
                                    break RealtimeLeaseOutcome::Cancelled;
                                }
                            }
                            Err(err) => {
                                warn!(
                                    session_id = %env.session_id,
                                    worker = %bound.lease.redacted_worker_url(),
                                    code = err.code,
                                    "Reopened native Realtime worker returned invalid audio limits"
                                );
                                let _ = send_text(
                                    ws_out_tx,
                                    error_event_json(
                                        "server_error",
                                        err.code,
                                        err.message,
                                        None,
                                        update_event_id,
                                    ),
                                )
                                .await;
                                send_close(ws_out_tx, 1011, "Invalid reopened worker limits").await;
                                break RealtimeLeaseOutcome::Failed { status_code: 502 };
                            }
                        }
                    }
                    Ok(Ok(OpenOutcome::Rejected(err))) => {
                        let pe = place_error_from_session_error(&err);
                        warn!(
                            session_id = %env.session_id,
                            worker = %bound.lease.redacted_worker_url(),
                            proto_code = err.code,
                            code = %pe.code,
                            "Worker rejected native Realtime session reopen"
                        );
                        let close = pe.ws_close_code();
                        let _ = send_text(
                            ws_out_tx,
                            serialize_server_event(&ServerEvent::Error {
                                event_id: new_event_id(),
                                error: pe.to_realtime_error(update_event_id),
                            }),
                        )
                        .await;
                        send_close(ws_out_tx, close, "Failed to update transcription hints").await;
                        break RealtimeLeaseOutcome::Failed {
                            status_code: pe.status.as_u16(),
                        };
                    }
                    Ok(Ok(OpenOutcome::Closed(closed))) => {
                        let (close, code, msg) = map_close_reason(closed.reason);
                        warn!(
                            session_id = %env.session_id,
                            worker = %bound.lease.redacted_worker_url(),
                            reason = closed.reason,
                            code,
                            "Worker closed native Realtime stream during reopen"
                        );
                        let _ = send_text(
                            ws_out_tx,
                            error_event_json("server_error", code, msg, None, update_event_id),
                        )
                        .await;
                        send_close(ws_out_tx, close, msg).await;
                        break RealtimeLeaseOutcome::Failed { status_code: 502 };
                    }
                    Ok(Err(status)) => {
                        warn!(
                            session_id = %env.session_id,
                            worker = %bound.lease.redacted_worker_url(),
                            code = ?status.code(),
                            message = %status.message(),
                            "Native Realtime worker reopen RPC failed"
                        );
                        let pe = place_error_from_pre_open_status(&status);
                        let close = pe.ws_close_code();
                        let _ = send_text(
                            ws_out_tx,
                            serialize_server_event(&ServerEvent::Error {
                                event_id: new_event_id(),
                                error: pe.to_realtime_error(update_event_id),
                            }),
                        )
                        .await;
                        send_close(ws_out_tx, close, "Worker failed while updating session").await;
                        break RealtimeLeaseOutcome::Failed {
                            status_code: http_status_for_grpc_status(&status),
                        };
                    }
                    Err(_) => {
                        warn!(
                            session_id = %env.session_id,
                            worker = %bound.lease.redacted_worker_url(),
                            "Timed out reopening native Realtime worker stream"
                        );
                        let _ = send_text(
                            ws_out_tx,
                            error_event_json(
                                "server_error",
                                "upstream_timeout",
                                "Timed out updating session hints on worker",
                                None,
                                update_event_id,
                            ),
                        )
                        .await;
                        send_close(ws_out_tx, 1011, "Upstream timeout").await;
                        break RealtimeLeaseOutcome::Failed { status_code: 504 };
                    }
                }
            }
        }
    };
    bound.lease.finish(outcome);
}

struct SessionState {
    active_gen: u64,
    cleared_before_gen: u64,
    active_samples: u64,
    any_audio_or_commit: bool,
    pending_clears: usize,
    in_flight_commit: Option<u64>,
    processing_guard: Option<Box<dyn Send + Sync>>,
    last_committed_item_id: Option<String>,
    gen_items: BTreeMap<u64, UtteranceRecord>,
    deferred: VecDeque<GrpcCmd>,
    deferred_bytes: usize,
    deferred_commits: usize,
    max_deferred_bytes: usize,
    pending_grpc: VecDeque<GrpcCmd>,
    consecutive_errors: usize,
    closing_worker: bool,
}

impl SessionState {
    fn new(initial_gen: u64, limits: RealtimeSessionLimits) -> Self {
        let initial = initial_gen.max(1);
        let max_deferred_bytes =
            usize::try_from(limits.max_buffered_bytes.min(MAX_DEFERRED_BYTES as u64))
                .unwrap_or(MAX_DEFERRED_BYTES);
        Self {
            active_gen: initial,
            cleared_before_gen: initial,
            active_samples: 0,
            any_audio_or_commit: false,
            pending_clears: 0,
            in_flight_commit: None,
            processing_guard: None,
            last_committed_item_id: None,
            gen_items: BTreeMap::new(),
            deferred: VecDeque::new(),
            deferred_bytes: 0,
            deferred_commits: 0,
            max_deferred_bytes,
            pending_grpc: VecDeque::new(),
            consecutive_errors: 0,
            closing_worker: false,
        }
    }

    fn current_item_id(&mut self) -> String {
        self.gen_items
            .entry(self.active_gen)
            .or_insert_with(|| UtteranceRecord {
                item_id: new_item_id(),
                committed: false,
                last_partial_seq: 0,
                fallback_duration_ms: 0,
            })
            .item_id
            .clone()
    }

    fn enqueue_cmd(&mut self, cmd: GrpcCmd) {
        if self.in_flight_commit.is_some() {
            if let GrpcCmd::Append { chunk, .. } = &cmd {
                self.deferred_bytes = self.deferred_bytes.saturating_add(chunk.bytes.len());
            } else if matches!(cmd, GrpcCmd::Commit { .. }) {
                self.deferred_commits += 1;
            }
            self.deferred.push_back(cmd);
        } else {
            self.pending_grpc.push_back(cmd);
        }
    }

    fn drain_deferred(&mut self, lease: &dyn NativeRealtimeLease) {
        while self.in_flight_commit.is_none() {
            let Some(cmd) = self.deferred.pop_front() else {
                break;
            };
            match &cmd {
                GrpcCmd::Append { chunk, .. } => {
                    self.deferred_bytes = self.deferred_bytes.saturating_sub(chunk.bytes.len());
                }
                GrpcCmd::Commit { generation, .. } => {
                    self.deferred_commits = self.deferred_commits.saturating_sub(1);
                    self.in_flight_commit = Some(*generation);
                    self.processing_guard = lease.begin_processing();
                }
                GrpcCmd::Clear { .. } | GrpcCmd::Close { .. } => {}
            }
            self.pending_grpc.push_back(cmd);
        }
    }

    fn fail_in_flight_items(
        &mut self,
        ws_out_tx: &mpsc::Sender<WsOut>,
        error_type: &str,
        code: &str,
        message: &str,
    ) {
        self.in_flight_commit = None;
        self.processing_guard = None;
        let items = std::mem::take(&mut self.gen_items);
        for (_, rec) in items {
            if rec.committed {
                let _ = ws_out_tx.try_send(WsOut::Text(failed_event_json(
                    rec.item_id,
                    error_type,
                    code,
                    message.to_string(),
                )));
            }
        }
    }
}

fn effective_idle_timeout(env_idle: Duration, worker_idle_ms: u32) -> Duration {
    if worker_idle_ms == 0 {
        env_idle
    } else {
        env_idle.min(Duration::from_millis(u64::from(worker_idle_ms)))
    }
}

enum ClientAction {
    Continue,
    Control,
    Close {
        outcome: RealtimeLeaseOutcome,
        close_code: Option<(u16, &'static str)>,
        worker_close: Option<(CloseReason, &'static str)>,
    },
    Reopen {
        update_event_id: Option<String>,
        new_config: EffectiveSessionConfig,
        new_client_rate_hz: u32,
    },
}

fn finish_grpc_write_failure(
    state: &mut SessionState,
    ws_out_tx: &mpsc::Sender<WsOut>,
    session_id: &str,
    worker: &str,
    failure: GrpcWriteFailure,
) -> EpochExit {
    let (code, msg, close_reason, status_code) = match failure {
        GrpcWriteFailure::Timeout => (
            "upstream_timeout",
            "Timed out writing audio to worker",
            "Upstream write timeout",
            504,
        ),
        GrpcWriteFailure::Closed => (
            "upstream_connection_closed",
            "Worker connection closed unexpectedly",
            "Worker connection closed",
            502,
        ),
    };
    warn!(
        session_id,
        worker,
        ?failure,
        code,
        "Native Realtime outbound gRPC write failed"
    );
    state.fail_in_flight_items(ws_out_tx, "server_error", code, msg);
    let _ = ws_out_tx.try_send(WsOut::Text(error_event_json(
        "server_error",
        code,
        msg,
        None,
        None,
    )));
    let _ = ws_out_tx.try_send(WsOut::Close(Some(CloseFrame {
        code: 1011,
        reason: close_reason.into(),
    })));
    EpochExit::Done {
        outcome: RealtimeLeaseOutcome::Failed { status_code },
        flush_close: false,
    }
}

const MAX_DRAIN_SERVER_FRAMES: usize = 64;

async fn drain_ready_server_frames(
    grpc_rx: &mut RealtimeSessionReceiver,
    state: &mut SessionState,
    bound: &mut BoundContext,
    ws_out_tx: &mpsc::Sender<WsOut>,
    session_id: &str,
) -> Option<RealtimeLeaseOutcome> {
    for _ in 0..MAX_DRAIN_SERVER_FRAMES {
        let ready = tokio::select! {
            biased;
            frame = grpc_rx.next_frame() => frame,
            () = std::future::ready(()) => break,
        };
        match ready {
            Ok(Some(frame)) => {
                if let Some(outcome) =
                    handle_server_frame(frame, state, bound, ws_out_tx, session_id)
                {
                    return Some(outcome);
                }
            }
            Ok(None) | Err(_) => break,
        }
    }
    None
}

async fn handle_grpc_write_failure(
    grpc_rx: &mut RealtimeSessionReceiver,
    state: &mut SessionState,
    bound: &mut BoundContext,
    ws_out_tx: &mpsc::Sender<WsOut>,
    session_id: &str,
    failure: GrpcWriteFailure,
) -> EpochExit {
    if failure == GrpcWriteFailure::Closed {
        if let Some(outcome) =
            drain_ready_server_frames(grpc_rx, state, bound, ws_out_tx, session_id).await
        {
            return EpochExit::Done {
                outcome,
                flush_close: false,
            };
        }
    }
    finish_grpc_write_failure(
        state,
        ws_out_tx,
        session_id,
        bound.lease.redacted_worker_url(),
        failure,
    )
}

#[expect(
    clippy::too_many_lines,
    reason = "single-owner select loop coordinates WS, gRPC, deadlines, and cancellation"
)]
async fn run_bound_epoch(
    ws_rx: &mut SplitStream<WebSocket>,
    ws_out_tx: &mpsc::Sender<WsOut>,
    grpc_rx: &mut RealtimeSessionReceiver,
    mut grpc_writer: GrpcWriterHandle,
    writer_cancel: &CancellationToken,
    env: &SessionEnv,
    bound: &mut BoundContext,
) -> EpochExit {
    let mut state = SessionState::new(bound.ack.initial_generation, bound.worker_limits);
    let idle_timeout =
        effective_idle_timeout(env.limits.idle_timeout, bound.worker_limits.idle_timeout_ms);
    let mut last_activity = Instant::now();
    let mut grpc_stall_since: Option<Instant> = None;
    let mut heartbeat = tokio::time::interval_at(
        Instant::now() + env.limits.heartbeat_interval,
        env.limits.heartbeat_interval,
    );
    heartbeat.set_missed_tick_behavior(MissedTickBehavior::Delay);

    loop {
        while let Some(cmd) = state.pending_grpc.pop_front() {
            match grpc_writer.cmd_tx.try_send(cmd) {
                Ok(()) => grpc_stall_since = None,
                Err(mpsc::error::TrySendError::Full(cmd)) => {
                    state.pending_grpc.push_front(cmd);
                    grpc_stall_since.get_or_insert_with(Instant::now);
                    break;
                }
                Err(mpsc::error::TrySendError::Closed(_)) => {
                    let failure = take_grpc_write_failure(&mut grpc_writer.fail_rx);
                    return handle_grpc_write_failure(
                        grpc_rx,
                        &mut state,
                        bound,
                        ws_out_tx,
                        &env.session_id,
                        failure,
                    )
                    .await;
                }
            }
        }

        let has_pending_grpc = !state.pending_grpc.is_empty();
        let ws_has_headroom = ws_out_tx.capacity() >= WS_OUT_HEADROOM;
        let idle_deadline = last_activity + idle_timeout;
        let arm_idle = state.in_flight_commit.is_none();
        let stall_deadline = grpc_stall_since
            .map(|since| since + env.limits.grpc_send_timeout)
            .unwrap_or(idle_deadline);

        tokio::select! {
            biased;
            () = env.tracker.draining() => {
                let _ = grpc_writer.cmd_tx.try_send(GrpcCmd::Close {
                    reason: CloseReason::Draining,
                    message: "gateway draining",
                });
                let _ = ws_out_tx.try_send(WsOut::Text(error_event_json(
                    "server_error",
                    "gateway_draining",
                    "Gateway is draining",
                    None,
                    None,
                )));
                let _ = ws_out_tx.try_send(WsOut::Close(Some(CloseFrame {
                    code: 1012,
                    reason: "Gateway is draining".into(),
                })));
                return EpochExit::Done {
                    outcome: RealtimeLeaseOutcome::Completed,
                    flush_close: false,
                };
            }
            () = env.cancel_token.cancelled() => {
                let _ = grpc_writer.cmd_tx.try_send(GrpcCmd::Close {
                    reason: CloseReason::Cancelled,
                    message: "session cancelled",
                });
                let _ = ws_out_tx.try_send(WsOut::Close(Some(CloseFrame {
                    code: 1001,
                    reason: "Session cancelled".into(),
                })));
                return EpochExit::Done {
                    outcome: RealtimeLeaseOutcome::Cancelled,
                    flush_close: false,
                };
            }
            () = writer_cancel.cancelled() => {
                let _ = grpc_writer.cmd_tx.try_send(GrpcCmd::Close {
                    reason: CloseReason::ClientRequested,
                    message: "client write failed",
                });
                return EpochExit::Done {
                    outcome: RealtimeLeaseOutcome::Cancelled,
                    flush_close: false,
                };
            }
            () = tokio::time::sleep_until(stall_deadline), if grpc_stall_since.is_some() => {
                return finish_grpc_write_failure(
                    &mut state,
                    ws_out_tx,
                    &env.session_id,
                    bound.lease.redacted_worker_url(),
                    GrpcWriteFailure::Timeout,
                );
            }
            () = tokio::time::sleep_until(idle_deadline), if arm_idle => {
                let _ = grpc_writer.cmd_tx.try_send(GrpcCmd::Close {
                    reason: CloseReason::IdleTimeout,
                    message: "idle timeout",
                });
                let _ = ws_out_tx.try_send(WsOut::Text(error_event_json(
                    "invalid_request_error",
                    "session_idle_timeout",
                    "Session closed due to idle timeout",
                    None,
                    None,
                )));
                let _ = ws_out_tx.try_send(WsOut::Close(Some(CloseFrame {
                    code: 1000,
                    reason: "Idle connection expired".into(),
                })));
                return EpochExit::Done {
                    outcome: RealtimeLeaseOutcome::Completed,
                    flush_close: false,
                };
            }
            permit = grpc_writer.cmd_tx.reserve(), if has_pending_grpc => {
                match permit {
                    Ok(permit) => {
                        if let Some(cmd) = state.pending_grpc.pop_front() {
                            permit.send(cmd);
                        }
                        if state.pending_grpc.is_empty() {
                            grpc_stall_since = None;
                        }
                    }
                    Err(_) => {
                        let failure = take_grpc_write_failure(&mut grpc_writer.fail_rx);
                        return handle_grpc_write_failure(
                            grpc_rx,
                            &mut state,
                            bound,
                            ws_out_tx,
                            &env.session_id,
                            failure,
                        )
                        .await;
                    }
                }
            }
            _ = ws_out_tx.reserve_many(WS_OUT_HEADROOM), if !ws_has_headroom => {}
            frame = grpc_rx.next_frame(), if ws_has_headroom => {
                match frame {
                    Ok(Some(frame)) => {
                        last_activity = Instant::now();
                        if let Some(outcome) = handle_server_frame(
                            frame,
                            &mut state,
                            bound,
                            ws_out_tx,
                            &env.session_id,
                        ) {
                            return EpochExit::Done {
                                outcome,
                                flush_close: false,
                            };
                        }
                    }
                    Ok(None) => {
                        if state.closing_worker {
                            return EpochExit::Done {
                                outcome: RealtimeLeaseOutcome::Completed,
                                flush_close: false,
                            };
                        }
                        state.fail_in_flight_items(
                            ws_out_tx,
                            "server_error",
                            "upstream_connection_closed",
                            "Worker stream ended unexpectedly",
                        );
                        let _ = ws_out_tx.try_send(WsOut::Text(error_event_json(
                            "server_error",
                            "upstream_connection_closed",
                            "Worker stream ended unexpectedly",
                            None,
                            None,
                        )));
                        let _ = ws_out_tx.try_send(WsOut::Close(Some(CloseFrame {
                            code: 1011,
                            reason: "Worker stream closed".into(),
                        })));
                        return EpochExit::Done {
                            outcome: RealtimeLeaseOutcome::Failed { status_code: 502 },
                            flush_close: false,
                        };
                    }
                    Err(status) => {
                        warn!(
                            session_id = %env.session_id,
                            worker = %bound.lease.redacted_worker_url(),
                            code = ?status.code(),
                            message = %status.message(),
                            "Native Realtime worker stream failed"
                        );
                        let msg = sanitize_status_message(&status);
                        let code = if status.code() == tonic::Code::DataLoss {
                            "upstream_protocol_error"
                        } else {
                            "upstream_error"
                        };
                        state.fail_in_flight_items(ws_out_tx, "server_error", code, msg);
                        let _ = ws_out_tx.try_send(WsOut::Text(error_event_json(
                            "server_error",
                            code,
                            msg,
                            None,
                            None,
                        )));
                        let _ = ws_out_tx.try_send(WsOut::Close(Some(CloseFrame {
                            code: 1011,
                            reason: msg.into(),
                        })));
                        return EpochExit::Done {
                            outcome: RealtimeLeaseOutcome::Failed {
                                status_code: http_status_for_grpc_status(&status),
                            },
                            flush_close: false,
                        };
                    }
                }
            }
            fail = &mut grpc_writer.fail_rx => {
                let failure = fail.unwrap_or(GrpcWriteFailure::Closed);
                return handle_grpc_write_failure(
                    grpc_rx,
                    &mut state,
                    bound,
                    ws_out_tx,
                    &env.session_id,
                    failure,
                )
                .await;
            }
            _ = heartbeat.tick() => {
                let _ = ws_out_tx.try_send(WsOut::Ping(Bytes::new()));
            }
            msg = ws_rx.next(), if !has_pending_grpc && ws_has_headroom => {
                match handle_client_message(msg, &mut state, bound, env, ws_out_tx) {
                    ClientAction::Continue => last_activity = Instant::now(),
                    ClientAction::Control => {}
                    ClientAction::Close { outcome, close_code, worker_close } => {
                        state.closing_worker = true;
                        let mut flush_close = false;
                        if let Some((reason, message)) = worker_close {
                            let send_wait = env.limits.grpc_send_timeout.min(GRACEFUL_CLOSE_TIMEOUT);
                            flush_close = tokio::time::timeout(
                                send_wait,
                                grpc_writer.cmd_tx.send(GrpcCmd::Close { reason, message }),
                            )
                            .await
                            .is_ok_and(|res| res.is_ok());
                        }
                        if let Some((code, reason)) = close_code {
                            let _ = ws_out_tx.try_send(WsOut::Close(Some(CloseFrame {
                                code,
                                reason: reason.into(),
                            })));
                        }
                        return EpochExit::Done {
                            outcome,
                            flush_close,
                        };
                    }
                    ClientAction::Reopen {
                        update_event_id,
                        new_config,
                        new_client_rate_hz,
                    } => {
                        state.closing_worker = true;
                        let send_wait = env.limits.grpc_send_timeout.min(REOPEN_CLOSE_WAIT);
                        let _ = tokio::time::timeout(
                            send_wait,
                            grpc_writer.cmd_tx.send(GrpcCmd::Close {
                                reason: CloseReason::ClientRequested,
                                message: "reopening with updated hints",
                            }),
                        )
                        .await;
                        return EpochExit::Reopen {
                            update_event_id,
                            new_config,
                            new_client_rate_hz,
                        };
                    }
                }
            }
        }
    }
}

fn handle_client_message(
    msg: Option<Result<Message, axum::Error>>,
    state: &mut SessionState,
    bound: &mut BoundContext,
    env: &SessionEnv,
    ws_out_tx: &mpsc::Sender<WsOut>,
) -> ClientAction {
    let text = match msg {
        Some(Ok(Message::Text(text))) => text,
        Some(Ok(Message::Ping(bytes))) => {
            let _ = ws_out_tx.try_send(WsOut::Pong(bytes));
            return ClientAction::Control;
        }
        Some(Ok(Message::Pong(_))) => return ClientAction::Control,
        Some(Ok(Message::Binary(_))) => {
            return bound_client_error(
                state,
                env.limits.max_consecutive_client_errors,
                ws_out_tx,
                error_event_json(
                    "invalid_request_error",
                    "invalid_message_type",
                    "Expected JSON text frame",
                    None,
                    None,
                ),
            );
        }
        Some(Ok(Message::Close(_))) => {
            return ClientAction::Close {
                outcome: RealtimeLeaseOutcome::Completed,
                close_code: Some((1000, "Normal closure")),
                worker_close: Some((CloseReason::ClientRequested, "client closed websocket")),
            };
        }
        Some(Err(err)) => {
            if is_ws_message_too_long(&err) {
                let _ = ws_out_tx.try_send(WsOut::Text(error_event_json(
                    "invalid_request_error",
                    "frame_too_large",
                    format!(
                        "WebSocket message exceeds maximum size of {} bytes",
                        env.limits.max_ws_message_bytes
                    ),
                    None,
                    None,
                )));
                return ClientAction::Close {
                    outcome: RealtimeLeaseOutcome::Completed,
                    close_code: Some((1009, "Message too big")),
                    worker_close: Some((CloseReason::ProtocolError, "client message too large")),
                };
            }
            return ClientAction::Close {
                outcome: RealtimeLeaseOutcome::Cancelled,
                close_code: None,
                worker_close: Some((CloseReason::ClientRequested, "client disconnected")),
            };
        }
        None => {
            return ClientAction::Close {
                outcome: RealtimeLeaseOutcome::Cancelled,
                close_code: None,
                worker_close: Some((CloseReason::ClientRequested, "client disconnected")),
            };
        }
    };

    let parsed = match parse_client_event(&text) {
        Ok(ev) => ev,
        Err(err) => {
            return bound_client_error(
                state,
                env.limits.max_consecutive_client_errors,
                ws_out_tx,
                client_error_json(err),
            );
        }
    };

    match parsed {
        ParsedClientEvent::AudioAppend { event_id, audio } => {
            trace!(session_id = %env.session_id, event_type = "input_audio_buffer.append");
            let append_result = if state.in_flight_commit.is_some() {
                let headroom = state
                    .max_deferred_bytes
                    .saturating_sub(state.deferred_bytes);
                bound.audio.append_base64_within(&audio, headroom)
            } else {
                bound.audio.append_base64(&audio)
            };
            match append_result {
                Ok(chunks) => {
                    state.consecutive_errors = 0;
                    state.any_audio_or_commit = true;
                    let _ = state.current_item_id();
                    for chunk in chunks {
                        let offset = state.active_samples;
                        state.active_samples = state.active_samples.saturating_add(chunk.samples);
                        state.enqueue_cmd(GrpcCmd::Append {
                            generation: state.active_gen,
                            chunk,
                            sample_offset: offset,
                        });
                    }
                    ClientAction::Continue
                }
                Err(err) => bound_client_error(
                    state,
                    env.limits.max_consecutive_client_errors,
                    ws_out_tx,
                    error_event_json(
                        "invalid_request_error",
                        err.code,
                        err.message,
                        Some("audio"),
                        event_id,
                    ),
                ),
            }
        }
        ParsedClientEvent::AudioCommit { event_id } => {
            debug!(session_id = %env.session_id, generation = state.active_gen, "input_audio_buffer.commit");
            if state.in_flight_commit.is_some() && state.deferred_commits >= MAX_DEFERRED_COMMITS {
                return bound_client_error(
                    state,
                    env.limits.max_consecutive_client_errors,
                    ws_out_tx,
                    error_event_json(
                        "invalid_request_error",
                        "invalid_state",
                        "Too many committed utterances pending simultaneously",
                        None,
                        event_id,
                    ),
                );
            }
            let tail = match bound.audio.flush() {
                Ok(tail) => tail,
                Err(err) => {
                    return bound_client_error(
                        state,
                        env.limits.max_consecutive_client_errors,
                        ws_out_tx,
                        error_event_json(
                            "invalid_request_error",
                            err.code,
                            err.message,
                            None,
                            event_id,
                        ),
                    );
                }
            };
            for chunk in tail {
                let offset = state.active_samples;
                state.active_samples = state.active_samples.saturating_add(chunk.samples);
                state.enqueue_cmd(GrpcCmd::Append {
                    generation: state.active_gen,
                    chunk,
                    sample_offset: offset,
                });
            }
            if state.active_samples == 0 {
                return bound_client_error(
                    state,
                    env.limits.max_consecutive_client_errors,
                    ws_out_tx,
                    error_event_json(
                        "invalid_request_error",
                        "input_audio_buffer_commit_empty",
                        "Error committing input audio buffer: buffer is empty",
                        None,
                        event_id,
                    ),
                );
            }
            state.consecutive_errors = 0;
            state.any_audio_or_commit = true;
            let generation = state.active_gen;
            let total_samples = state.active_samples;
            let item_id = state.current_item_id();
            if let Some(rec) = state.gen_items.get_mut(&generation) {
                rec.committed = true;
                rec.fallback_duration_ms =
                    samples_to_ms(total_samples, bound.audio.worker_rate_hz());
            }
            let start_now = state.in_flight_commit.is_none();
            state.enqueue_cmd(GrpcCmd::Commit {
                generation,
                item_id,
                total_samples,
            });
            if start_now {
                state.in_flight_commit = Some(generation);
                state.processing_guard = bound.lease.begin_processing();
            }
            state.active_gen = state.active_gen.saturating_add(1);
            state.active_samples = 0;
            ClientAction::Continue
        }
        ParsedClientEvent::AudioClear { .. } => {
            debug!(session_id = %env.session_id, generation = state.active_gen, "input_audio_buffer.clear");
            state.consecutive_errors = 0;
            bound.audio.reset();
            state.active_samples = 0;
            if state.in_flight_commit.is_some() {
                while let Some(back) = state.deferred.back() {
                    if let GrpcCmd::Append { chunk, .. } = back {
                        state.deferred_bytes =
                            state.deferred_bytes.saturating_sub(chunk.bytes.len());
                        state.deferred.pop_back();
                    } else {
                        break;
                    }
                }
                if state
                    .gen_items
                    .get(&state.active_gen)
                    .is_some_and(|rec| !rec.committed)
                {
                    state.gen_items.remove(&state.active_gen);
                }
                let _ = ws_out_tx.try_send(WsOut::Text(serialize_server_event(
                    &ServerEvent::InputAudioBufferCleared {
                        event_id: new_event_id(),
                    },
                )));
            } else {
                let generation = state.active_gen;
                if state
                    .gen_items
                    .get(&generation)
                    .is_some_and(|r| !r.committed)
                {
                    state.gen_items.remove(&generation);
                }
                state.cleared_before_gen = generation.saturating_add(1);
                state.active_gen = generation.saturating_add(1);
                state.pending_clears += 1;
                state.pending_grpc.push_back(GrpcCmd::Clear { generation });
            }
            ClientAction::Continue
        }
        ParsedClientEvent::SessionUpdate { event_id, patch } => {
            apply_bound_session_update(patch, event_id, state, bound, env, ws_out_tx)
        }
        ParsedClientEvent::Unsupported {
            event_id,
            event_type,
        } => bound_client_error(
            state,
            env.limits.max_consecutive_client_errors,
            ws_out_tx,
            error_event_json(
                "invalid_request_error",
                "unsupported_event",
                format!("Unsupported event type '{event_type}'"),
                Some("type"),
                event_id,
            ),
        ),
    }
}

fn apply_bound_session_update(
    patch: SessionUpdatePatch,
    event_id: Option<String>,
    state: &mut SessionState,
    bound: &mut BoundContext,
    env: &SessionEnv,
    ws_out_tx: &mpsc::Sender<WsOut>,
) -> ClientAction {
    if let Some(requested) = patch.model {
        let canonical = env.placer.resolve_model_id(&requested);
        if requested != bound.requested_model && canonical != bound.lease.canonical_model_id() {
            return bound_client_error(
                state,
                env.limits.max_consecutive_client_errors,
                ws_out_tx,
                error_event_json(
                    "invalid_request_error",
                    "model_change_not_allowed",
                    "Cannot change transcription model after session is bound",
                    Some("session.audio.input.transcription.model"),
                    event_id,
                ),
            );
        }
    }

    let next_rate = patch
        .client_sample_rate_hz
        .unwrap_or(bound.config.client_sample_rate_hz);
    let next_language = match patch.language {
        FieldPatch::Omitted => bound.config.language.clone(),
        FieldPatch::Clear => None,
        FieldPatch::Set(v) => Some(v),
    };
    let next_prompt = match patch.prompt {
        FieldPatch::Omitted => bound.config.prompt.clone(),
        FieldPatch::Clear => None,
        FieldPatch::Set(v) => Some(v),
    };
    if let Err(err) = validate_against_capabilities(
        bound.lease.capabilities(),
        next_rate,
        next_language.as_deref(),
        next_prompt.as_deref(),
        event_id.clone(),
    ) {
        return bound_client_error(
            state,
            env.limits.max_consecutive_client_errors,
            ws_out_tx,
            client_error_json(err),
        );
    }

    let rate_changed = next_rate != bound.config.client_sample_rate_hz;
    if rate_changed
        && (state.active_samples > 0 || bound.audio.has_buffered() || !state.deferred.is_empty())
    {
        return bound_client_error(
            state,
            env.limits.max_consecutive_client_errors,
            ws_out_tx,
            error_event_json(
                "invalid_request_error",
                "invalid_state",
                "Cannot change input audio format while audio is buffered",
                Some("session.audio.input.format"),
                event_id,
            ),
        );
    }

    let hints_changed =
        next_language != bound.config.language || next_prompt != bound.config.prompt;
    if hints_changed && state.any_audio_or_commit {
        return bound_client_error(
            state,
            env.limits.max_consecutive_client_errors,
            ws_out_tx,
            error_event_json(
                "invalid_request_error",
                "invalid_state",
                "Cannot change language or prompt after audio has been sent",
                Some("session.audio.input.transcription"),
                event_id,
            ),
        );
    }

    let new_config = EffectiveSessionConfig {
        model: bound.config.model.clone(),
        client_sample_rate_hz: next_rate,
        language: next_language,
        prompt: next_prompt,
    };
    state.consecutive_errors = 0;

    if hints_changed {
        return ClientAction::Reopen {
            update_event_id: event_id,
            new_config,
            new_client_rate_hz: next_rate,
        };
    }

    if rate_changed {
        let max_single_pcm = max_single_pcm_bytes(env.limits.max_ws_message_bytes);
        match AudioPipeline::new(
            next_rate,
            bound.audio.worker_rate_hz(),
            bound.worker_limits,
            max_single_pcm,
        ) {
            Ok(audio) => bound.audio = audio,
            Err(err) => {
                return bound_client_error(
                    state,
                    env.limits.max_consecutive_client_errors,
                    ws_out_tx,
                    error_event_json(
                        "invalid_request_error",
                        err.code,
                        err.message,
                        Some("session.audio.input.format"),
                        event_id,
                    ),
                );
            }
        }
    }
    bound.config = new_config;
    let _ = ws_out_tx.try_send(WsOut::Text(serialize_session_event(
        false,
        &env.session_id,
        &bound.config,
    )));
    ClientAction::Continue
}

fn handle_server_frame(
    frame: ServerFrame,
    state: &mut SessionState,
    bound: &BoundContext,
    ws_out_tx: &mpsc::Sender<WsOut>,
    session_id: &str,
) -> Option<RealtimeLeaseOutcome> {
    let worker = bound.lease.redacted_worker_url();
    let Some(payload) = frame.payload else {
        return Some(protocol_fault(
            state,
            ws_out_tx,
            session_id,
            worker,
            "Worker sent empty ServerFrame payload",
        ));
    };
    match payload {
        ServerPayload::Committed(committed) => {
            if committed.utterance_generation < state.cleared_before_gen {
                return None;
            }
            let Some(rec) = state.gen_items.get(&committed.utterance_generation) else {
                return Some(protocol_fault(
                    state,
                    ws_out_tx,
                    session_id,
                    worker,
                    "Worker acknowledged commit for unknown utterance generation",
                ));
            };
            if !committed.item_id.is_empty() && committed.item_id != rec.item_id {
                return Some(protocol_fault(
                    state,
                    ws_out_tx,
                    session_id,
                    worker,
                    "Worker echoed mismatched item_id on UtteranceCommitted",
                ));
            }
            let item_id = rec.item_id.clone();
            let previous_item_id = state.last_committed_item_id.replace(item_id.clone());
            let _ = ws_out_tx.try_send(WsOut::Text(serialize_server_event(
                &ServerEvent::InputAudioBufferCommitted {
                    event_id: new_event_id(),
                    item_id,
                    previous_item_id,
                },
            )));
            None
        }
        ServerPayload::Cleared(_) => {
            if state.pending_clears > 0 {
                state.pending_clears -= 1;
                let _ = ws_out_tx.try_send(WsOut::Text(serialize_server_event(
                    &ServerEvent::InputAudioBufferCleared {
                        event_id: new_event_id(),
                    },
                )));
            }
            None
        }
        ServerPayload::Partial(partial) => {
            if partial.utterance_generation < state.cleared_before_gen {
                return None;
            }
            match PartialKind::try_from(partial.kind) {
                Ok(PartialKind::StableDelta) => {
                    if partial.text.is_empty() {
                        return None;
                    }
                    let rec = state.gen_items.get_mut(&partial.utterance_generation)?;
                    if partial.partial_seq <= rec.last_partial_seq {
                        return Some(protocol_fault(
                            state,
                            ws_out_tx,
                            session_id,
                            worker,
                            "Worker emitted non-monotonic partial_seq",
                        ));
                    }
                    rec.last_partial_seq = partial.partial_seq;
                    trace!(
                        session_id,
                        generation = partial.utterance_generation,
                        partial_seq = partial.partial_seq,
                        "Forwarding stable transcript delta"
                    );
                    let _ = ws_out_tx.try_send(WsOut::Text(serialize_server_event(
                        &ServerEvent::InputAudioTranscriptionDelta {
                            event_id: new_event_id(),
                            item_id: rec.item_id.clone(),
                            content_index: Some(0),
                            delta: Some(partial.text),
                            logprobs: None,
                        },
                    )));
                    None
                }
                Ok(PartialKind::ProvisionalDelta | PartialKind::ProvisionalText) => {
                    trace!(
                        session_id,
                        generation = partial.utterance_generation,
                        partial_seq = partial.partial_seq,
                        "Suppressing provisional transcript hypothesis"
                    );
                    None
                }
                Ok(PartialKind::Unspecified) | Err(_) => Some(protocol_fault(
                    state,
                    ws_out_tx,
                    session_id,
                    worker,
                    "Worker emitted unspecified PartialKind",
                )),
            }
        }
        ServerPayload::Final(final_msg) => {
            if final_msg.utterance_generation < state.cleared_before_gen {
                return None;
            }
            let Some(rec) = state.gen_items.get(&final_msg.utterance_generation) else {
                return Some(protocol_fault(
                    state,
                    ws_out_tx,
                    session_id,
                    worker,
                    "Worker emitted duplicate or unexpected TranscriptFinal",
                ));
            };
            if !rec.committed {
                return Some(protocol_fault(
                    state,
                    ws_out_tx,
                    session_id,
                    worker,
                    "Worker emitted TranscriptFinal for uncommitted utterance",
                ));
            }
            if !final_msg.item_id.is_empty() && final_msg.item_id != rec.item_id {
                return Some(protocol_fault(
                    state,
                    ws_out_tx,
                    session_id,
                    worker,
                    "Worker echoed mismatched item_id on TranscriptFinal",
                ));
            }
            let rec = state.gen_items.remove(&final_msg.utterance_generation)?;
            if state.in_flight_commit == Some(final_msg.utterance_generation) {
                state.in_flight_commit = None;
                state.processing_guard = None;
            }
            if let Some(proto_usage) = final_msg.usage.as_ref() {
                bound.lease.record_usage(
                    proto_usage.input_tokens,
                    proto_usage.output_tokens,
                    proto_usage.cached_tokens,
                );
            }
            let usage = usage_from_proto(final_msg.usage.as_ref(), rec.fallback_duration_ms);
            let languages = languages_from_proto(final_msg.detected_language);
            let _ = ws_out_tx.try_send(WsOut::Text(serialize_server_event(
                &ServerEvent::InputAudioTranscriptionCompleted {
                    content_index: 0,
                    event_id: new_event_id(),
                    item_id: rec.item_id,
                    transcript: final_msg.text,
                    usage,
                    logprobs: None,
                    languages,
                },
            )));
            state.drain_deferred(bound.lease.as_ref());
            None
        }
        ServerPayload::Error(err) => {
            let mapped = map_proto_error_code(err.code);
            let message = if err.message.is_empty() {
                mapped.code.to_string()
            } else {
                err.message
            };
            if !err.fatal {
                if let Some(gen_id) = err.utterance_generation {
                    if state.gen_items.get(&gen_id).is_some_and(|r| r.committed) {
                        if let Some(rec) = state.gen_items.remove(&gen_id) {
                            if state.in_flight_commit == Some(gen_id) {
                                state.in_flight_commit = None;
                                state.processing_guard = None;
                            }
                            if ErrorCode::try_from(err.code) != Ok(ErrorCode::EmptyCommit) {
                                let _ = ws_out_tx.try_send(WsOut::Text(failed_event_json(
                                    rec.item_id,
                                    mapped.error_type,
                                    mapped.code,
                                    message,
                                )));
                                state.drain_deferred(bound.lease.as_ref());
                                return None;
                            }
                            state.drain_deferred(bound.lease.as_ref());
                        }
                    }
                }
                let _ = ws_out_tx.try_send(WsOut::Text(error_event_json(
                    mapped.error_type,
                    mapped.code,
                    message,
                    None,
                    None,
                )));
                return None;
            }
            warn!(
                session_id,
                worker,
                proto_code = err.code,
                code = mapped.code,
                "Worker emitted fatal native Realtime error"
            );
            if let Some(gen_id) = err.utterance_generation {
                if let Some(rec) = state.gen_items.remove(&gen_id).filter(|r| r.committed) {
                    let _ = ws_out_tx.try_send(WsOut::Text(failed_event_json(
                        rec.item_id,
                        mapped.error_type,
                        mapped.code,
                        message.clone(),
                    )));
                }
            }
            state.fail_in_flight_items(ws_out_tx, mapped.error_type, mapped.code, &message);
            let _ = ws_out_tx.try_send(WsOut::Text(error_event_json(
                mapped.error_type,
                mapped.code,
                message,
                None,
                None,
            )));
            let _ = ws_out_tx.try_send(WsOut::Close(Some(CloseFrame {
                code: mapped.ws_close_code,
                reason: mapped.code.into(),
            })));
            let status_code = mapped.status.as_u16();
            let is_graceful_cancel = matches!(
                ErrorCode::try_from(err.code),
                Ok(ErrorCode::Draining | ErrorCode::Cancelled)
            );
            Some(if is_graceful_cancel {
                RealtimeLeaseOutcome::Cancelled
            } else if mapped.status.is_server_error() {
                RealtimeLeaseOutcome::Failed { status_code }
            } else {
                RealtimeLeaseOutcome::Completed
            })
        }
        ServerPayload::Closed(closed) => {
            if state.closing_worker {
                return Some(RealtimeLeaseOutcome::Completed);
            }
            let (close_code, code, msg) = map_close_reason(closed.reason);
            let reason = CloseReason::try_from(closed.reason).ok();
            let is_clean = matches!(
                reason,
                Some(
                    CloseReason::ClientRequested
                        | CloseReason::ClientHalfClose
                        | CloseReason::IdleTimeout
                )
            );
            let is_graceful_cancel = matches!(
                reason,
                Some(CloseReason::Draining | CloseReason::ServerShutdown | CloseReason::Cancelled)
            );
            if !is_clean {
                warn!(
                    session_id,
                    worker,
                    reason = closed.reason,
                    code,
                    "Worker closed native Realtime stream unexpectedly"
                );
                state.fail_in_flight_items(ws_out_tx, "server_error", code, msg);
                let _ = ws_out_tx.try_send(WsOut::Text(error_event_json(
                    "server_error",
                    code,
                    msg,
                    None,
                    None,
                )));
            }
            let _ = ws_out_tx.try_send(WsOut::Close(Some(CloseFrame {
                code: close_code,
                reason: msg.into(),
            })));
            Some(if is_clean {
                RealtimeLeaseOutcome::Completed
            } else if is_graceful_cancel {
                RealtimeLeaseOutcome::Cancelled
            } else {
                RealtimeLeaseOutcome::Failed { status_code: 502 }
            })
        }
        ServerPayload::OpenAck(_) => Some(protocol_fault(
            state,
            ws_out_tx,
            session_id,
            worker,
            "Worker emitted duplicate OpenAck",
        )),
    }
}

fn protocol_fault(
    state: &mut SessionState,
    ws_out_tx: &mpsc::Sender<WsOut>,
    session_id: &str,
    worker: &str,
    message: &'static str,
) -> RealtimeLeaseOutcome {
    warn!(
        session_id,
        worker,
        reason = message,
        "Native Realtime worker protocol fault"
    );
    state.fail_in_flight_items(
        ws_out_tx,
        "server_error",
        "upstream_protocol_error",
        message,
    );
    let _ = ws_out_tx.try_send(WsOut::Text(error_event_json(
        "server_error",
        "upstream_protocol_error",
        message,
        None,
        None,
    )));
    let _ = ws_out_tx.try_send(WsOut::Close(Some(CloseFrame {
        code: 1011,
        reason: "Upstream protocol error".into(),
    })));
    RealtimeLeaseOutcome::Failed { status_code: 500 }
}

fn bound_client_error(
    state: &mut SessionState,
    max_errors: usize,
    ws_out_tx: &mpsc::Sender<WsOut>,
    payload: String,
) -> ClientAction {
    state.consecutive_errors += 1;
    let _ = ws_out_tx.try_send(WsOut::Text(payload));
    if state.consecutive_errors >= max_errors.max(1) {
        ClientAction::Close {
            outcome: RealtimeLeaseOutcome::Completed,
            close_code: Some((1008, "Too many consecutive invalid events")),
            worker_close: Some((CloseReason::ProtocolError, "too many client errors")),
        }
    } else {
        ClientAction::Continue
    }
}

async fn record_client_error(
    ws_out_tx: &mpsc::Sender<WsOut>,
    consecutive_errors: &mut usize,
    max_errors: usize,
    payload: String,
) -> bool {
    *consecutive_errors += 1;
    if !send_text(ws_out_tx, payload).await {
        return false;
    }
    if *consecutive_errors >= max_errors.max(1) {
        send_close(ws_out_tx, 1008, "Too many consecutive invalid events").await;
        return false;
    }
    true
}

async fn send_text(tx: &mpsc::Sender<WsOut>, text: String) -> bool {
    tx.send(WsOut::Text(text)).await.is_ok()
}

async fn send_close(tx: &mpsc::Sender<WsOut>, code: u16, reason: &'static str) {
    let _ = tx
        .send(WsOut::Close(Some(CloseFrame {
            code,
            reason: reason.into(),
        })))
        .await;
}

pub(super) fn proto_format(fmt: RealtimeAudioFormat) -> ProtoAudioFormat {
    ProtoAudioFormat {
        encoding: AudioEncoding::PcmS16le as i32,
        sample_rate_hz: fmt.sample_rate_hz,
        channels: fmt.channels,
    }
}
