//! End-to-end tests for native gRPC Realtime WebSocket transcription (`/v1/realtime`).
#![expect(
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::panic,
    reason = "integration test helpers panic on unexpected failure"
)]

use std::{
    f32::consts::PI,
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Arc,
    },
    time::Duration,
};

use async_trait::async_trait;
use axum::http::{header::RETRY_AFTER, StatusCode};
use base64::{engine::general_purpose::STANDARD, Engine as _};
use futures_util::{SinkExt, StreamExt};
use mock_worker::{
    config::{Config as MockConfig, SchedulerWire},
    grpc::serve_with_realtime_until,
    realtime::{MockRealtimeService, ScriptedPartial, UtteranceScript},
};
use openai_protocol::{model_card::ModelCard, UNKNOWN_MODEL_ID};
use parking_lot::Mutex;
use serde_json::{json, Value};
use smg::{
    app_context::AppContext,
    config::TenantApiKeyEntry,
    routers::{
        common::realtime_native::{
            GatewayNativeRealtimePlacer, NativeRealtimeLease, NativeRealtimePlaceError,
            NativeRealtimePlaceRequest, NativeRealtimePlacer, RealtimeLeaseOutcome,
        },
        gateway::Gateway,
        grpc::{
            backend_client::BasicWorkerBuilder, realtime::limiter::NativeRealtimeLimits, GrpcRouter,
        },
        RouterFactory, RouterTrait,
    },
    server::ServerConfig,
};
use smg_grpc_client::{
    realtime::RealtimeClient,
    realtime_proto::{
        client_frame::Payload as ClientPayload,
        realtime_service_server::{RealtimeService, RealtimeServiceServer},
        server_frame::Payload as ServerPayload,
        AudioEncoding, AudioFormat as ProtoAudioFormat, ClientFrame, CloseReason, ErrorCode,
        GetCapabilitiesRequest, GetCapabilitiesResponse, OpenAck, PartialKind, ServerFrame,
        SessionClosed, SessionLimits as ProtoSessionLimits, TranscriptFinal, TranscriptUsage,
        UtteranceCommitted,
    },
};
use smg_worker::{
    identity::basic::{ConnectionMode, RuntimeType, Worker, WorkerType},
    realtime::{
        NativeRealtimeCapabilities, RealtimeAudioEncoding, RealtimeAudioFormat,
        RealtimeSessionLimits, REALTIME_NATIVE_CAPABILITIES_LABEL,
    },
};
use tokio::{
    net::TcpListener,
    sync::{mpsc, oneshot, Notify},
    time::timeout,
};
use tokio_stream::wrappers::{ReceiverStream, TcpListenerStream};
use tokio_tungstenite::{
    connect_async,
    tungstenite::{client::IntoClientRequest, error::Error as WsError, Message as WsMsg},
};

use crate::common::{
    grpc_harness::{grpc_router_config, grpc_worker, health_checks_off},
    test_app::{create_test_app_context_with_config, create_test_app_with_context},
};

const MODEL: &str = "Qwen/Qwen3-ASR-1.7B";
const TEST_TIMEOUT: Duration = Duration::from_secs(10);

struct RunningMock {
    port: u16,
    service: MockRealtimeService,
    shutdown: Option<oneshot::Sender<()>>,
}

impl Drop for RunningMock {
    fn drop(&mut self) {
        if let Some(tx) = self.shutdown.take() {
            let _ = tx.send(());
        }
    }
}

#[expect(clippy::disallowed_methods, reason = "test server stopped on drop")]
async fn spawn_realtime_mock(service: MockRealtimeService, model: &str) -> RunningMock {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind mock");
    let port = listener.local_addr().expect("addr").port();
    mock_worker::overrides::fresh_for_port(port);
    let cfg = Arc::new(MockConfig {
        http_count: 0,
        grpc_base_port: port,
        grpc_count: 1,
        grpc_wire: SchedulerWire::Vllm,
        model_id: model.to_string(),
        tokenizer_path: model.to_string(),
        realistic: false,
        ..MockConfig::default()
    });
    let (tx, rx) = oneshot::channel();
    let cloned = service.clone();
    tokio::spawn(async move {
        serve_with_realtime_until(cfg, listener, Some(cloned), async move {
            let _ = rx.await;
        })
        .await;
    });
    RunningMock {
        port,
        service,
        shutdown: Some(tx),
    }
}

#[expect(clippy::disallowed_methods, reason = "test server aborted on drop")]
async fn spawn_legacy_grpc_mock(model: &str) -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind legacy");
    let port = listener.local_addr().expect("addr").port();
    mock_worker::overrides::fresh_for_port(port);
    let cfg = Arc::new(MockConfig {
        http_count: 0,
        grpc_base_port: port,
        grpc_count: 1,
        grpc_wire: SchedulerWire::Vllm,
        model_id: model.to_string(),
        tokenizer_path: model.to_string(),
        realistic: false,
        ..MockConfig::default()
    });
    tokio::spawn(async move {
        serve_with_realtime_until(cfg, listener, None, std::future::pending()).await;
    });
    port
}

fn native_worker(port: u16, card: ModelCard, caps: &NativeRealtimeCapabilities) -> Arc<dyn Worker> {
    let encoded = caps.encode_label().expect("encode caps");
    Arc::new(
        grpc_worker(port, WorkerType::Regular, RuntimeType::Vllm, card)
            .label(REALTIME_NATIVE_CAPABILITIES_LABEL, encoded)
            .build(),
    )
}

#[expect(clippy::disallowed_methods, reason = "test gateway stopped on abort")]
async fn spawn_gateway_app(
    router: Arc<dyn RouterTrait>,
    ctx: Arc<AppContext>,
) -> (u16, tokio::task::JoinHandle<()>) {
    let app = create_test_app_with_context(router, ctx);
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind gw");
    let port = listener.local_addr().expect("addr").port();
    let handle = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    (port, handle)
}

type WsClient =
    tokio_tungstenite::WebSocketStream<tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>>;

async fn connect_ws(url: &str, headers: &[(&str, &str)]) -> WsClient {
    let mut req = url.into_client_request().expect("ws request");
    for &(k, v) in headers {
        req.headers_mut()
            .insert(k.parse::<http::HeaderName>().unwrap(), v.parse().unwrap());
    }
    timeout(TEST_TIMEOUT, connect_async(req))
        .await
        .expect("connect timeout")
        .expect("ws connect")
        .0
}

async fn expect_http_reject(url: &str, headers: &[(&str, &str)]) -> (StatusCode, Option<String>) {
    let mut req = url.into_client_request().expect("ws request");
    for &(k, v) in headers {
        req.headers_mut()
            .insert(k.parse::<http::HeaderName>().unwrap(), v.parse().unwrap());
    }
    let err = timeout(TEST_TIMEOUT, connect_async(req))
        .await
        .expect("reject timeout")
        .expect_err("expected HTTP rejection");
    match err {
        WsError::Http(resp) => {
            let ra = resp
                .headers()
                .get(RETRY_AFTER)
                .and_then(|v| v.to_str().ok())
                .map(str::to_owned);
            (resp.status(), ra)
        }
        other => panic!("expected WsError::Http, got {other:?}"),
    }
}

async fn send_json(ws: &mut WsClient, value: Value) {
    timeout(TEST_TIMEOUT, ws.send(WsMsg::Text(value.to_string().into())))
        .await
        .expect("send timeout")
        .expect("send ok");
}

async fn recv_json(ws: &mut WsClient) -> Value {
    loop {
        match timeout(TEST_TIMEOUT, ws.next())
            .await
            .expect("recv timeout")
            .expect("stream open")
            .expect("ws msg ok")
        {
            WsMsg::Text(text) => return serde_json::from_str(&text).expect("valid json"),
            WsMsg::Ping(bytes) => {
                let _ = ws.send(WsMsg::Pong(bytes)).await;
            }
            WsMsg::Pong(_) => {}
            other => panic!("expected text event, got {other:?}"),
        }
    }
}

async fn recv_close(ws: &mut WsClient) -> Option<u16> {
    loop {
        match timeout(TEST_TIMEOUT, ws.next())
            .await
            .expect("close timeout")
        {
            Some(Ok(WsMsg::Close(frame))) => return frame.map(|f| u16::from(f.code)),
            Some(Ok(WsMsg::Ping(b))) => {
                let _ = ws.send(WsMsg::Pong(b)).await;
            }
            Some(Ok(WsMsg::Pong(_) | WsMsg::Text(_) | WsMsg::Binary(_) | WsMsg::Frame(_))) => {}
            Some(Err(_)) | None => return None,
        }
    }
}

fn sine_pcm16(samples: usize, sample_rate: f32) -> Vec<u8> {
    (0..samples)
        .flat_map(|i| {
            let v = (2.0 * PI * 440.0 * (i as f32) / sample_rate).sin();
            ((v * 12_000.0) as i16).to_le_bytes()
        })
        .collect()
}

async fn wait_active_sessions(mock: &MockRealtimeService, expected: u32) {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    loop {
        if mock.active_sessions() == expected {
            return;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "timed out waiting for active_sessions == {expected}, got {}",
            mock.active_sessions()
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

async fn build_single_grpc_gateway(
    workers: Vec<Arc<dyn Worker>>,
    api_key: Option<&str>,
    tenant_keys: Vec<TenantApiKeyEntry>,
    origins: Vec<String>,
) -> (Arc<Gateway>, Arc<AppContext>) {
    let mut builder = grpc_router_config()
        .regular_mode(vec![])
        .round_robin_policy();
    if let Some(key) = api_key {
        builder = builder.api_key(key);
    }
    let mut cfg = builder.build_unchecked();
    cfg.tenant_api_keys = tenant_keys;
    cfg.cors_allowed_origins = origins;
    cfg.health_check.disable_health_check = true;
    let ctx = create_test_app_context_with_config(&cfg).await;
    for w in workers {
        ctx.worker_registry.register(w).expect("register worker");
    }
    let server_cfg = ServerConfig::minimal(cfg);
    let gw = Gateway::from_config(&server_cfg, &ctx)
        .await
        .expect("gateway");
    (gw, ctx)
}

#[tokio::test]
async fn eager_model_streams_24k_to_16k_and_suppresses_provisional() {
    let caps = MockRealtimeService::default_capabilities("vllm", MODEL, 2);
    let mock_svc = MockRealtimeService::supported(caps.clone()).push_script(UtteranceScript {
        partials: vec![
            ScriptedPartial {
                kind: PartialKind::ProvisionalDelta,
                text: "MUTABLE_DRAFT".to_string(),
                engine_request_id: "e1".to_string(),
                submission_ordinal: 1,
                audio_end_ms: 10,
                token_count: 1,
            },
            ScriptedPartial {
                kind: PartialKind::StableDelta,
                text: "hello ".to_string(),
                engine_request_id: "e1".to_string(),
                submission_ordinal: 1,
                audio_end_ms: 20,
                token_count: 1,
            },
            ScriptedPartial {
                kind: PartialKind::ProvisionalText,
                text: "MUTABLE_TAIL".to_string(),
                engine_request_id: "e1".to_string(),
                submission_ordinal: 2,
                audio_end_ms: 20,
                token_count: 1,
            },
        ],
        final_text: "hello world".to_string(),
        detected_language: Some("en".to_string()),
        ..UtteranceScript::default()
    });
    let mock = spawn_realtime_mock(mock_svc, MODEL).await;
    let worker = native_worker(mock.port, ModelCard::new(MODEL), &caps);
    let (gw, ctx) =
        build_single_grpc_gateway(vec![worker], Some("secret-key"), vec![], vec![]).await;
    let (port, handle) = spawn_gateway_app(gw, ctx).await;

    let url = format!("ws://127.0.0.1:{port}/v1/realtime?model={MODEL}");
    assert_eq!(
        expect_http_reject(&url, &[]).await.0,
        StatusCode::UNAUTHORIZED
    );
    assert_eq!(
        expect_http_reject(&url, &[("Authorization", "Bearer wrong")])
            .await
            .0,
        StatusCode::UNAUTHORIZED
    );

    let mut ws = connect_ws(&url, &[("Authorization", "Bearer secret-key")]).await;
    let created = recv_json(&mut ws).await;
    assert_eq!(created["type"], "session.created");
    assert_eq!(created["session"]["type"], "transcription");
    assert_eq!(
        created["session"]["audio"]["input"]["format"]["rate"],
        24_000
    );
    assert!(created["session"]["audio"]["input"]["turn_detection"].is_null());
    assert!(created["session"]["id"]
        .as_str()
        .unwrap()
        .starts_with("sess_"));

    let pcm_24k = sine_pcm16(960, 24_000.0);
    send_json(
        &mut ws,
        json!({"type": "input_audio_buffer.append", "audio": STANDARD.encode(&pcm_24k[..960])}),
    )
    .await;
    send_json(
        &mut ws,
        json!({"type": "input_audio_buffer.append", "audio": STANDARD.encode(&pcm_24k[960..])}),
    )
    .await;
    send_json(&mut ws, json!({"type": "input_audio_buffer.commit"})).await;

    let committed = recv_json(&mut ws).await;
    assert_eq!(committed["type"], "input_audio_buffer.committed");
    let item_id = committed["item_id"].as_str().unwrap().to_string();
    assert!(committed.get("previous_item_id").is_none_or(Value::is_null));

    let delta = recv_json(&mut ws).await;
    assert_eq!(
        delta["type"],
        "conversation.item.input_audio_transcription.delta"
    );
    assert_eq!(delta["item_id"], item_id);
    assert_eq!(delta["delta"], "hello ");

    let completed = recv_json(&mut ws).await;
    assert_eq!(
        completed["type"],
        "conversation.item.input_audio_transcription.completed"
    );
    assert_eq!(completed["item_id"], item_id);
    assert_eq!(completed["transcript"], "hello world");
    assert_eq!(completed["languages"][0]["code"], "en");

    let frames = mock.service.recorded_frames();
    let total_samples: u64 = frames
        .iter()
        .filter_map(|f| match &f.payload {
            Some(ClientPayload::Commit(c)) => Some(c.total_samples),
            _ => None,
        })
        .sum();
    assert_eq!(total_samples, 640);

    let _ = ws.close(None).await;
    wait_active_sessions(&mock.service, 0).await;
    handle.abort();
}

#[tokio::test]
async fn deferred_intent_handshake_rejects_early_audio_and_supports_multiturn_clear_and_16k() {
    let caps = MockRealtimeService::default_capabilities("sglang", MODEL, 2);
    let mock_svc = MockRealtimeService::supported(caps.clone())
        .push_script(UtteranceScript {
            final_text: "first".to_string(),
            ..UtteranceScript::default()
        })
        .push_script(UtteranceScript {
            final_text: "second".to_string(),
            ..UtteranceScript::default()
        });
    let mock = spawn_realtime_mock(mock_svc, MODEL).await;
    let worker = native_worker(
        mock.port,
        ModelCard::new(MODEL).with_alias("asr-alias"),
        &caps,
    );
    let (gw, ctx) = build_single_grpc_gateway(vec![worker], None, vec![], vec![]).await;
    let (port, handle) = spawn_gateway_app(gw, ctx).await;

    let url = format!("ws://127.0.0.1:{port}/v1/realtime?intent=transcription");
    let mut ws = connect_ws(&url, &[]).await;
    let created = recv_json(&mut ws).await;
    assert_eq!(created["type"], "session.created");
    assert!(mock.service.recorded_frames().is_empty());

    send_json(
        &mut ws,
        json!({"type": "input_audio_buffer.append", "event_id": "e_early", "audio": STANDARD.encode([0_u8; 64])}),
    )
    .await;
    let early_err = recv_json(&mut ws).await;
    assert_eq!(early_err["type"], "error");
    assert_eq!(early_err["error"]["code"], "session_not_configured");
    assert_eq!(early_err["error"]["event_id"], "e_early");
    assert!(mock.service.recorded_frames().is_empty());

    send_json(
        &mut ws,
        json!({
            "type": "session.update",
            "session": {
                "type": "transcription",
                "audio": {
                    "input": {
                        "format": {"type": "audio/pcm", "rate": 16000},
                        "transcription": {"model": "asr-alias", "language": "en"},
                        "turn_detection": null
                    }
                }
            }
        }),
    )
    .await;
    let updated = recv_json(&mut ws).await;
    assert_eq!(updated["type"], "session.updated");
    assert_eq!(
        updated["session"]["audio"]["input"]["format"]["rate"],
        16_000
    );

    send_json(
        &mut ws,
        json!({
            "type": "session.update",
            "event_id": "e_switch",
            "session": {"type": "transcription", "audio": {"input": {"transcription": {"model": "other-model"}}}}
        }),
    )
    .await;
    let switch_err = recv_json(&mut ws).await;
    assert_eq!(switch_err["error"]["code"], "model_change_not_allowed");

    send_json(
        &mut ws,
        json!({"type": "input_audio_buffer.append", "audio": STANDARD.encode([1_u8, 2, 3, 4])}),
    )
    .await;
    send_json(&mut ws, json!({"type": "input_audio_buffer.clear"})).await;
    assert_eq!(
        recv_json(&mut ws).await["type"],
        "input_audio_buffer.cleared"
    );

    send_json(
        &mut ws,
        json!({"type": "input_audio_buffer.commit", "event_id": "e_empty"}),
    )
    .await;
    assert_eq!(
        recv_json(&mut ws).await["error"]["code"],
        "input_audio_buffer_commit_empty"
    );

    let exact_pcm = vec![10_u8, 20, 30, 40, 50, 60];
    send_json(
        &mut ws,
        json!({"type": "input_audio_buffer.append", "audio": STANDARD.encode(&exact_pcm)}),
    )
    .await;
    send_json(&mut ws, json!({"type": "input_audio_buffer.commit"})).await;
    let c1 = recv_json(&mut ws).await;
    let id1 = c1["item_id"].as_str().unwrap().to_string();
    assert!(c1.get("previous_item_id").is_none_or(Value::is_null));
    assert_eq!(recv_json(&mut ws).await["transcript"], "first");

    send_json(
        &mut ws,
        json!({"type": "input_audio_buffer.append", "audio": "!!!"}),
    )
    .await;
    assert_eq!(
        recv_json(&mut ws).await["error"]["code"],
        "invalid_audio_data"
    );

    send_json(
        &mut ws,
        json!({"type": "input_audio_buffer.append", "audio": STANDARD.encode([7_u8, 8])}),
    )
    .await;
    send_json(&mut ws, json!({"type": "input_audio_buffer.commit"})).await;
    let c2 = recv_json(&mut ws).await;
    assert_eq!(c2["previous_item_id"], id1);
    assert_eq!(recv_json(&mut ws).await["transcript"], "second");

    let appended: Vec<Vec<u8>> = mock
        .service
        .recorded_frames()
        .into_iter()
        .filter_map(|f| match f.payload {
            Some(ClientPayload::Append(a)) if a.utterance_generation == 2 => Some(a.pcm.to_vec()),
            _ => None,
        })
        .collect();
    assert_eq!(appended, vec![exact_pcm]);

    let _ = ws.close(None).await;
    wait_active_sessions(&mock.service, 0).await;
    handle.abort();
}

#[tokio::test]
async fn eager_pre_audio_language_update_reopens_on_same_worker_and_rejects_post_audio() {
    let caps = MockRealtimeService::default_capabilities("vllm", MODEL, 1);
    let mock = spawn_realtime_mock(MockRealtimeService::supported(caps.clone()), MODEL).await;
    let worker = native_worker(mock.port, ModelCard::new(MODEL), &caps);
    let (gw, ctx) = build_single_grpc_gateway(vec![worker], None, vec![], vec![]).await;
    let (port, handle) = spawn_gateway_app(gw, ctx).await;

    let mut ws = connect_ws(
        &format!("ws://127.0.0.1:{port}/v1/realtime?model={MODEL}"),
        &[],
    )
    .await;
    let _ = recv_json(&mut ws).await;

    send_json(
        &mut ws,
        json!({
            "type": "session.update",
            "session": {"type": "transcription", "audio": {"input": {"transcription": {"language": "fr"}}}}
        }),
    )
    .await;
    let updated = recv_json(&mut ws).await;
    assert_eq!(updated["type"], "session.updated");
    assert_eq!(
        updated["session"]["audio"]["input"]["transcription"]["language"],
        "fr"
    );

    let opens: Vec<Option<String>> = mock
        .service
        .recorded_frames()
        .into_iter()
        .filter_map(|f| match f.payload {
            Some(ClientPayload::Open(o)) => Some(o.language),
            _ => None,
        })
        .collect();
    assert_eq!(opens, vec![None, Some("fr".to_string())]);

    send_json(&mut ws, json!({"type": "input_audio_buffer.append", "audio": STANDARD.encode(sine_pcm16(480, 24_000.0))})).await;
    send_json(
        &mut ws,
        json!({
            "type": "session.update",
            "session": {"type": "transcription", "audio": {"input": {"transcription": {"language": "de"}}}}
        }),
    )
    .await;
    assert_eq!(recv_json(&mut ws).await["error"]["code"], "invalid_state");

    let _ = ws.close(None).await;
    wait_active_sessions(&mock.service, 0).await;
    handle.abort();
}

#[derive(Debug)]
struct LeaseTracker {
    releases: AtomicUsize,
    mark_opening: AtomicUsize,
    mark_opened: AtomicUsize,
    processing_started: AtomicUsize,
    processing_active: AtomicUsize,
    outcomes: Mutex<Vec<RealtimeLeaseOutcome>>,
    usage: Mutex<Vec<(u32, u32, u32)>>,
}

impl LeaseTracker {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            releases: AtomicUsize::new(0),
            mark_opening: AtomicUsize::new(0),
            mark_opened: AtomicUsize::new(0),
            processing_started: AtomicUsize::new(0),
            processing_active: AtomicUsize::new(0),
            outcomes: Mutex::new(Vec::new()),
            usage: Mutex::new(Vec::new()),
        })
    }
}

struct ProcessingGuard(Arc<LeaseTracker>);
impl Drop for ProcessingGuard {
    fn drop(&mut self) {
        self.0.processing_active.fetch_sub(1, Ordering::SeqCst);
    }
}

struct ScriptedLease {
    id: String,
    caps: NativeRealtimeCapabilities,
    client: RealtimeClient,
    tracker: Arc<LeaseTracker>,
    released: AtomicBool,
}

impl std::fmt::Debug for ScriptedLease {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ScriptedLease")
            .field("id", &self.id)
            .finish()
    }
}

impl ScriptedLease {
    fn release(&self, outcome: RealtimeLeaseOutcome) {
        if !self.released.swap(true, Ordering::AcqRel) {
            self.tracker.releases.fetch_add(1, Ordering::SeqCst);
            self.tracker.outcomes.lock().push(outcome);
        }
    }
}

impl Drop for ScriptedLease {
    fn drop(&mut self) {
        self.release(RealtimeLeaseOutcome::Cancelled);
    }
}

impl NativeRealtimeLease for ScriptedLease {
    fn worker_id(&self) -> &str {
        &self.id
    }
    fn redacted_worker_url(&self) -> &str {
        &self.id
    }
    fn canonical_model_id(&self) -> &str {
        &self.caps.model_id
    }
    fn capabilities(&self) -> &NativeRealtimeCapabilities {
        &self.caps
    }
    fn dp_rank(&self) -> Option<u32> {
        Some(0)
    }
    fn client(&self) -> &RealtimeClient {
        &self.client
    }
    fn mark_opening(&mut self) -> Result<(), NativeRealtimePlaceError> {
        self.tracker.mark_opening.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }
    fn mark_opened(&mut self, _rank: u32) -> Result<(), NativeRealtimePlaceError> {
        self.tracker.mark_opened.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }
    fn begin_processing(&self) -> Option<Box<dyn Send + Sync>> {
        self.tracker
            .processing_started
            .fetch_add(1, Ordering::SeqCst);
        self.tracker
            .processing_active
            .fetch_add(1, Ordering::SeqCst);
        Some(Box::new(ProcessingGuard(Arc::clone(&self.tracker))))
    }
    fn record_usage(&self, input_tokens: u32, output_tokens: u32, cached_tokens: u32) {
        self.tracker
            .usage
            .lock()
            .push((input_tokens, output_tokens, cached_tokens));
    }
    fn finish(self: Box<Self>, outcome: RealtimeLeaseOutcome) {
        self.release(outcome);
    }
}

type PlacerTarget = (
    String,
    NativeRealtimeCapabilities,
    RealtimeClient,
    Arc<LeaseTracker>,
);

struct MockPlacer {
    targets: Vec<PlacerTarget>,
    deferred: bool,
}

impl std::fmt::Debug for MockPlacer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MockPlacer")
            .field("count", &self.targets.len())
            .finish()
    }
}

#[async_trait]
impl NativeRealtimePlacer for MockPlacer {
    fn supports_deferred_transcription(&self) -> bool {
        self.deferred
    }
    async fn place(
        &self,
        req: &NativeRealtimePlaceRequest<'_>,
    ) -> Result<Box<dyn NativeRealtimeLease>, NativeRealtimePlaceError> {
        for (id, caps, client, tracker) in &self.targets {
            if !req.excluded_workers.iter().any(|e| e == id) {
                return Ok(Box::new(ScriptedLease {
                    id: id.clone(),
                    caps: caps.clone(),
                    client: client.clone(),
                    tracker: Arc::clone(tracker),
                    released: AtomicBool::new(false),
                }));
            }
        }
        Err(NativeRealtimePlaceError::capacity_exhausted(
            "all tried",
            Some(1_000),
        ))
    }
}

#[tokio::test]
async fn retries_retryable_pre_open_refusal_and_releases_each_lease_once() {
    let caps = MockRealtimeService::default_capabilities("vllm", MODEL, 2);
    let gate = Arc::new(Notify::new());
    let mock_a = spawn_realtime_mock(
        MockRealtimeService::supported(caps.clone()).with_ready(false),
        MODEL,
    )
    .await;
    let mock_b = spawn_realtime_mock(
        MockRealtimeService::supported(caps.clone()).push_script(UtteranceScript {
            final_text: "from-b".to_string(),
            release_gate: Some(Arc::clone(&gate)),
            ..UtteranceScript::default()
        }),
        MODEL,
    )
    .await;
    let client_a = RealtimeClient::connect(&format!("grpc://127.0.0.1:{}", mock_a.port))
        .await
        .unwrap();
    let client_b = RealtimeClient::connect(&format!("grpc://127.0.0.1:{}", mock_b.port))
        .await
        .unwrap();
    let tracker_a = LeaseTracker::new();
    let tracker_b = LeaseTracker::new();
    let placer = Arc::new(MockPlacer {
        targets: vec![
            (
                format!("grpc://127.0.0.1:{}@0", mock_a.port),
                caps.clone(),
                client_a,
                Arc::clone(&tracker_a),
            ),
            (
                format!("grpc://127.0.0.1:{}@1", mock_b.port),
                caps,
                client_b,
                Arc::clone(&tracker_b),
            ),
        ],
        deferred: true,
    });

    let cfg = grpc_router_config().regular_mode(vec![]).build_unchecked();
    let ctx = create_test_app_context_with_config(&cfg).await;
    let router = Arc::new(
        GrpcRouter::new_regular(&ctx)
            .expect("grpc router")
            .with_native_realtime_placer(placer, NativeRealtimeLimits::default()),
    );
    let (port, handle) = spawn_gateway_app(router, ctx).await;

    let mut ws = connect_ws(
        &format!("ws://127.0.0.1:{port}/v1/realtime?model={MODEL}"),
        &[],
    )
    .await;
    let _ = recv_json(&mut ws).await;
    assert_eq!(tracker_a.releases.load(Ordering::SeqCst), 1);
    assert_eq!(tracker_a.mark_opening.load(Ordering::SeqCst), 1);
    assert_eq!(tracker_a.mark_opened.load(Ordering::SeqCst), 0);
    assert!(matches!(
        tracker_a.outcomes.lock().as_slice(),
        [RealtimeLeaseOutcome::PreOpenRefused {
            retryable: true,
            ..
        }]
    ));
    assert_eq!(tracker_b.mark_opening.load(Ordering::SeqCst), 1);
    assert_eq!(tracker_b.mark_opened.load(Ordering::SeqCst), 1);
    assert_eq!(tracker_b.releases.load(Ordering::SeqCst), 0);

    send_json(
        &mut ws,
        json!({"type": "input_audio_buffer.append", "audio": STANDARD.encode(sine_pcm16(480, 24_000.0))}),
    )
    .await;
    send_json(&mut ws, json!({"type": "input_audio_buffer.commit"})).await;
    let _ = recv_json(&mut ws).await;
    assert_eq!(tracker_b.processing_started.load(Ordering::SeqCst), 1);
    assert_eq!(tracker_b.processing_active.load(Ordering::SeqCst), 1);

    gate.notify_one();
    assert_eq!(recv_json(&mut ws).await["transcript"], "from-b");
    assert_eq!(tracker_b.processing_active.load(Ordering::SeqCst), 0);

    let _ = ws.close(None).await;
    wait_active_sessions(&mock_b.service, 0).await;
    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    while tracker_b.releases.load(Ordering::SeqCst) == 0 {
        assert!(tokio::time::Instant::now() < deadline);
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert_eq!(tracker_b.releases.load(Ordering::SeqCst), 1);
    assert_eq!(
        tracker_b.outcomes.lock().as_slice(),
        &[RealtimeLeaseOutcome::Completed]
    );
    handle.abort();
}

#[tokio::test]
async fn query_validation_origin_check_legacy_worker_and_capacity_503() {
    let caps = MockRealtimeService::default_capabilities("vllm", MODEL, 1);
    let mock = spawn_realtime_mock(MockRealtimeService::supported(caps.clone()), MODEL).await;
    let legacy_port = spawn_legacy_grpc_mock("legacy-model").await;
    let workers = vec![
        native_worker(mock.port, ModelCard::new(MODEL), &caps),
        Arc::new(
            grpc_worker(
                legacy_port,
                WorkerType::Regular,
                RuntimeType::Vllm,
                ModelCard::new("legacy-model"),
            )
            .build(),
        ) as Arc<dyn Worker>,
    ];
    let (gw, ctx) = build_single_grpc_gateway(
        workers,
        None,
        vec![],
        vec!["https://allowed.example".to_string()],
    )
    .await;
    let (port, handle) = spawn_gateway_app(gw, Arc::clone(&ctx)).await;

    assert_eq!(
        expect_http_reject(&format!("ws://127.0.0.1:{port}/v1/realtime"), &[])
            .await
            .0,
        StatusCode::BAD_REQUEST
    );
    assert_eq!(
        expect_http_reject(&format!("ws://127.0.0.1:{port}/v1/realtime?model=+++"), &[])
            .await
            .0,
        StatusCode::BAD_REQUEST
    );
    assert_eq!(
        expect_http_reject(
            &format!("ws://127.0.0.1:{port}/v1/realtime?intent=bogus"),
            &[]
        )
        .await
        .0,
        StatusCode::BAD_REQUEST
    );
    assert_eq!(
        expect_http_reject(
            &format!("ws://127.0.0.1:{port}/v1/realtime?model=missing"),
            &[]
        )
        .await
        .0,
        StatusCode::NOT_FOUND
    );
    assert_eq!(
        expect_http_reject(
            &format!("ws://127.0.0.1:{port}/v1/realtime?model={UNKNOWN_MODEL_ID}"),
            &[],
        )
        .await
        .0,
        StatusCode::NOT_FOUND
    );
    assert_eq!(
        expect_http_reject(
            &format!("ws://127.0.0.1:{port}/v1/realtime?model=legacy-model"),
            &[]
        )
        .await
        .0,
        StatusCode::NOT_IMPLEMENTED
    );
    assert_eq!(
        expect_http_reject(
            &format!("ws://127.0.0.1:{port}/v1/realtime?model={MODEL}"),
            &[("Origin", "https://evil.example")],
        )
        .await
        .0,
        StatusCode::FORBIDDEN
    );

    let mut held = connect_ws(
        &format!("ws://127.0.0.1:{port}/v1/realtime?model={MODEL}"),
        &[("Origin", "https://allowed.example")],
    )
    .await;
    let _ = recv_json(&mut held).await;
    let shared_placer = Arc::new(GatewayNativeRealtimePlacer::new(
        ctx.realtime_placer.clone(),
        ctx.worker_registry.clone(),
    ));
    let short_limits = NativeRealtimeLimits {
        setup_timeout: Duration::from_millis(150),
        ..NativeRealtimeLimits::default()
    };
    let cap_router = Arc::new(
        GrpcRouter::new_regular(&ctx)
            .unwrap()
            .with_native_realtime_placer(shared_placer, short_limits),
    );
    let (cap_port, cap_handle) = spawn_gateway_app(cap_router, ctx).await;
    let (status, retry_after) = expect_http_reject(
        &format!("ws://127.0.0.1:{cap_port}/v1/realtime?model={MODEL}"),
        &[],
    )
    .await;
    assert_eq!(status, StatusCode::TOO_MANY_REQUESTS);
    assert!(retry_after.is_some());
    cap_handle.abort();

    let _ = held.close(None).await;
    wait_active_sessions(&mock.service, 0).await;
    handle.abort();
}

#[tokio::test]
async fn setup_timeout_and_per_tenant_pending_and_active_limits() {
    let caps = MockRealtimeService::default_capabilities("vllm", MODEL, 8);
    let mock = spawn_realtime_mock(MockRealtimeService::supported(caps.clone()), MODEL).await;
    let client = RealtimeClient::connect(&format!("grpc://127.0.0.1:{}", mock.port))
        .await
        .unwrap();
    let tracker = LeaseTracker::new();
    let placer = Arc::new(MockPlacer {
        targets: vec![(
            format!("grpc://127.0.0.1:{}", mock.port),
            caps,
            client,
            tracker,
        )],
        deferred: true,
    });
    let mut cfg = grpc_router_config().regular_mode(vec![]).build_unchecked();
    cfg.tenant_api_keys = vec![
        TenantApiKeyEntry {
            tenant_id: "t1".to_string(),
            key: "k1".to_string(),
        },
        TenantApiKeyEntry {
            tenant_id: "t2".to_string(),
            key: "k2".to_string(),
        },
    ];
    let ctx = create_test_app_context_with_config(&cfg).await;
    let limits = NativeRealtimeLimits {
        max_pending_total: 2,
        max_pending_per_tenant: 1,
        max_sessions_total: 2,
        max_sessions_per_tenant: 1,
        setup_timeout: Duration::from_millis(250),
        heartbeat_interval: Duration::from_secs(60),
        ..NativeRealtimeLimits::default()
    };
    let router = Arc::new(
        GrpcRouter::new_regular(&ctx)
            .unwrap()
            .with_native_realtime_placer(placer, limits),
    );
    let (port, handle) = spawn_gateway_app(router, ctx).await;

    let deferred_url = format!("ws://127.0.0.1:{port}/v1/realtime?intent=transcription");
    let mut ws1 = connect_ws(&deferred_url, &[("Authorization", "Bearer k1")]).await;
    let _ = recv_json(&mut ws1).await;
    let (status, ra) = expect_http_reject(&deferred_url, &[("Authorization", "Bearer k1")]).await;
    assert_eq!(status, StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(ra.as_deref(), Some("1"));

    let mut ws2 = connect_ws(&deferred_url, &[("Authorization", "Bearer k2")]).await;
    let _ = recv_json(&mut ws2).await;

    for _ in 0..3 {
        let _ = ws1.send(WsMsg::Ping(vec![1].into())).await;
        tokio::time::sleep(Duration::from_millis(60)).await;
    }
    let err = recv_json(&mut ws1).await;
    assert_eq!(err["error"]["code"], "session_setup_timeout");
    assert_eq!(recv_close(&mut ws1).await, Some(1008));
    let _ = ws2.close(None).await;

    let eager_url = format!("ws://127.0.0.1:{port}/v1/realtime?model={MODEL}");
    let mut a1 = connect_ws(&eager_url, &[("Authorization", "Bearer k1")]).await;
    let _ = recv_json(&mut a1).await;
    assert_eq!(
        expect_http_reject(&eager_url, &[("Authorization", "Bearer k1")])
            .await
            .0,
        StatusCode::TOO_MANY_REQUESTS
    );
    let mut a2 = connect_ws(&eager_url, &[("Authorization", "Bearer k2")]).await;
    let _ = recv_json(&mut a2).await;
    let _ = a1.close(None).await;
    let _ = a2.close(None).await;
    wait_active_sessions(&mock.service, 0).await;
    handle.abort();
}

#[tokio::test]
async fn worker_errors_drain_and_pipelined_turn_with_release_gate() {
    let caps = MockRealtimeService::default_capabilities("vllm", MODEL, 4);
    let gate = Arc::new(Notify::new());
    let mock_svc = MockRealtimeService::supported(caps.clone())
        .push_script(UtteranceScript {
            error: Some((
                ErrorCode::ContextLengthExceeded,
                "too long".to_string(),
                false,
            )),
            ..UtteranceScript::default()
        })
        .push_script(UtteranceScript {
            final_text: "turn-2".to_string(),
            release_gate: Some(Arc::clone(&gate)),
            ..UtteranceScript::default()
        })
        .push_script(UtteranceScript {
            final_text: "turn-3".to_string(),
            ..UtteranceScript::default()
        });
    let mock = spawn_realtime_mock(mock_svc, MODEL).await;
    let worker = native_worker(mock.port, ModelCard::new(MODEL), &caps);
    let (gw, ctx) = build_single_grpc_gateway(vec![worker], None, vec![], vec![]).await;
    let (port, handle) = spawn_gateway_app(gw, Arc::clone(&ctx)).await;

    let mut ws = connect_ws(
        &format!("ws://127.0.0.1:{port}/v1/realtime?model={MODEL}"),
        &[],
    )
    .await;
    let _ = recv_json(&mut ws).await;

    let audio = STANDARD.encode(sine_pcm16(480, 24_000.0));
    send_json(
        &mut ws,
        json!({"type": "input_audio_buffer.append", "audio": &audio}),
    )
    .await;
    send_json(&mut ws, json!({"type": "input_audio_buffer.commit"})).await;
    let c1 = recv_json(&mut ws).await;
    let f1 = recv_json(&mut ws).await;
    assert_eq!(
        f1["type"],
        "conversation.item.input_audio_transcription.failed"
    );
    assert_eq!(f1["item_id"], c1["item_id"]);
    assert_eq!(f1["error"]["code"], "context_length_exceeded");

    send_json(
        &mut ws,
        json!({"type": "input_audio_buffer.append", "audio": &audio}),
    )
    .await;
    send_json(&mut ws, json!({"type": "input_audio_buffer.commit"})).await;
    let _ = recv_json(&mut ws).await;

    send_json(
        &mut ws,
        json!({"type": "input_audio_buffer.append", "audio": &audio}),
    )
    .await;
    send_json(&mut ws, json!({"type": "input_audio_buffer.clear"})).await;
    assert_eq!(
        recv_json(&mut ws).await["type"],
        "input_audio_buffer.cleared"
    );

    send_json(
        &mut ws,
        json!({"type": "input_audio_buffer.append", "audio": &audio}),
    )
    .await;
    send_json(&mut ws, json!({"type": "input_audio_buffer.commit"})).await;

    send_json(
        &mut ws,
        json!({"type": "response.create", "event_id": "e_barrier"}),
    )
    .await;
    let barrier = recv_json(&mut ws).await;
    assert_eq!(barrier["error"]["code"], "unsupported_event");
    assert_eq!(barrier["error"]["event_id"], "e_barrier");
    let commits_before_release = mock
        .service
        .recorded_frames()
        .iter()
        .filter(|f| matches!(f.payload, Some(ClientPayload::Commit(_))))
        .count();
    assert_eq!(commits_before_release, 2);

    gate.notify_one();
    assert_eq!(recv_json(&mut ws).await["transcript"], "turn-2");
    assert_eq!(
        recv_json(&mut ws).await["type"],
        "input_audio_buffer.committed"
    );
    assert_eq!(recv_json(&mut ws).await["transcript"], "turn-3");

    ctx.inflight_tracker.begin_drain();
    let (status, ra) = expect_http_reject(
        &format!("ws://127.0.0.1:{port}/v1/realtime?model={MODEL}"),
        &[],
    )
    .await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert!(ra.is_some());
    assert_eq!(
        recv_json(&mut ws).await["error"]["code"],
        "gateway_draining"
    );
    assert_eq!(recv_close(&mut ws).await, Some(1012));

    wait_active_sessions(&mock.service, 0).await;
    handle.abort();
}

#[tokio::test]
async fn concurrent_sessions_are_isolated_and_non_retryable_does_not_retry() {
    let caps = MockRealtimeService::default_capabilities("vllm", MODEL, 4);
    let mock = spawn_realtime_mock(
        MockRealtimeService::supported(caps.clone())
            .push_script(UtteranceScript {
                final_text: "alpha".to_string(),
                ..UtteranceScript::default()
            })
            .push_script(UtteranceScript {
                final_text: "beta".to_string(),
                ..UtteranceScript::default()
            }),
        MODEL,
    )
    .await;
    let worker = native_worker(mock.port, ModelCard::new(MODEL), &caps);
    let (gw, ctx) = build_single_grpc_gateway(vec![worker], None, vec![], vec![]).await;
    let (port, handle) = spawn_gateway_app(gw, ctx).await;

    let url = format!("ws://127.0.0.1:{port}/v1/realtime?model={MODEL}");
    let mut s1 = connect_ws(&url, &[]).await;
    let mut s2 = connect_ws(&url, &[]).await;
    let id1 = recv_json(&mut s1).await["session"]["id"]
        .as_str()
        .unwrap()
        .to_string();
    let id2 = recv_json(&mut s2).await["session"]["id"]
        .as_str()
        .unwrap()
        .to_string();
    assert_ne!(id1, id2);
    wait_active_sessions(&mock.service, 2).await;

    let audio = STANDARD.encode(sine_pcm16(480, 24_000.0));
    send_json(
        &mut s1,
        json!({"type": "input_audio_buffer.append", "audio": &audio}),
    )
    .await;
    send_json(&mut s1, json!({"type": "input_audio_buffer.commit"})).await;
    let _ = recv_json(&mut s1).await;
    assert_eq!(recv_json(&mut s1).await["transcript"], "alpha");

    send_json(
        &mut s2,
        json!({"type": "input_audio_buffer.append", "audio": &audio}),
    )
    .await;
    send_json(&mut s2, json!({"type": "input_audio_buffer.commit"})).await;
    let _ = recv_json(&mut s2).await;
    assert_eq!(recv_json(&mut s2).await["transcript"], "beta");

    drop(s1);
    drop(s2);
    wait_active_sessions(&mock.service, 0).await;
    handle.abort();

    let mut caps_wrong = MockRealtimeService::default_capabilities("vllm", "other-loaded", 2);
    let mock_wrong = spawn_realtime_mock(
        MockRealtimeService::supported(caps_wrong.clone()),
        "other-loaded",
    )
    .await;
    caps_wrong.model_id = MODEL.to_string();
    let mock_ok = spawn_realtime_mock(
        MockRealtimeService::supported(MockRealtimeService::default_capabilities("vllm", MODEL, 2)),
        MODEL,
    )
    .await;
    let c_wrong = RealtimeClient::connect(&format!("grpc://127.0.0.1:{}", mock_wrong.port))
        .await
        .unwrap();
    let c_ok = RealtimeClient::connect(&format!("grpc://127.0.0.1:{}", mock_ok.port))
        .await
        .unwrap();
    let t_wrong = LeaseTracker::new();
    let t_ok = LeaseTracker::new();
    let placer = Arc::new(MockPlacer {
        targets: vec![
            (
                format!("grpc://127.0.0.1:{}", mock_wrong.port),
                caps_wrong,
                c_wrong,
                Arc::clone(&t_wrong),
            ),
            (
                format!("grpc://127.0.0.1:{}", mock_ok.port),
                caps,
                c_ok,
                Arc::clone(&t_ok),
            ),
        ],
        deferred: false,
    });
    let cfg = grpc_router_config().regular_mode(vec![]).build_unchecked();
    let ctx = create_test_app_context_with_config(&cfg).await;
    let router = Arc::new(
        GrpcRouter::new_regular(&ctx)
            .unwrap()
            .with_native_realtime_placer(placer, NativeRealtimeLimits::default()),
    );
    let (p2, h2) = spawn_gateway_app(router, ctx).await;
    assert_eq!(
        expect_http_reject(
            &format!("ws://127.0.0.1:{p2}/v1/realtime?model={MODEL}"),
            &[]
        )
        .await
        .0,
        StatusCode::NOT_FOUND
    );
    assert_eq!(t_wrong.releases.load(Ordering::SeqCst), 1);
    assert_eq!(t_ok.mark_opening.load(Ordering::SeqCst), 0);
    h2.abort();
}

#[tokio::test]
async fn igw_routes_intent_to_native_grpc_and_preserves_http_relay() {
    let caps = MockRealtimeService::default_capabilities("vllm", MODEL, 2);
    let mock = spawn_realtime_mock(MockRealtimeService::supported(caps.clone()), MODEL).await;
    let legacy_port = spawn_legacy_grpc_mock("plain-grpc").await;

    let mut cfg = grpc_router_config().regular_mode(vec![]).build_unchecked();
    cfg.enable_igw = true;
    cfg.health_check.disable_health_check = true;
    let ctx = create_test_app_context_with_config(&cfg).await;
    ctx.worker_registry
        .register(native_worker(mock.port, ModelCard::new(MODEL), &caps))
        .unwrap();
    ctx.worker_registry
        .register(Arc::new(
            BasicWorkerBuilder::new("http://127.0.0.1:1")
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Http)
                .health_config(health_checks_off())
                .model(ModelCard::new(MODEL))
                .model(ModelCard::new("http-only-rt"))
                .label("realtime", "true")
                .build(),
        ))
        .unwrap();
    ctx.worker_registry
        .register(Arc::new(
            grpc_worker(
                legacy_port,
                WorkerType::Regular,
                RuntimeType::Vllm,
                ModelCard::new("plain-grpc"),
            )
            .build(),
        ))
        .unwrap();
    let server_cfg = ServerConfig::minimal(cfg);
    let gw = Gateway::from_config(&server_cfg, &ctx).await.unwrap();
    let (port, handle) = spawn_gateway_app(gw, ctx).await;

    let mut ws = connect_ws(
        &format!("ws://127.0.0.1:{port}/v1/realtime?model={MODEL}&intent=transcription"),
        &[],
    )
    .await;
    assert_eq!(recv_json(&mut ws).await["type"], "session.created");
    let _ = ws.close(None).await;

    let mut deferred_ws = connect_ws(
        &format!("ws://127.0.0.1:{port}/v1/realtime?intent=transcription"),
        &[],
    )
    .await;
    assert_eq!(recv_json(&mut deferred_ws).await["type"], "session.created");
    let _ = deferred_ws.close(None).await;

    assert_eq!(
        expect_http_reject(
            &format!("ws://127.0.0.1:{port}/v1/realtime?model=http-only-rt"),
            &[]
        )
        .await
        .0,
        StatusCode::UNAUTHORIZED
    );
    assert_eq!(
        expect_http_reject(
            &format!("ws://127.0.0.1:{port}/v1/realtime?model=plain-grpc"),
            &[]
        )
        .await
        .0,
        StatusCode::NOT_IMPLEMENTED
    );

    wait_active_sessions(&mock.service, 0).await;
    handle.abort();

    let mut http_cfg = smg::config::RouterConfig::builder()
        .regular_mode(vec![])
        .build_unchecked();
    http_cfg.connection_mode = ConnectionMode::Http;
    http_cfg.health_check.disable_health_check = true;
    let http_ctx = create_test_app_context_with_config(&http_cfg).await;
    let http_router: Arc<dyn RouterTrait> =
        Arc::from(RouterFactory::create_router(&http_ctx).await.unwrap());
    let (hp, hh) = spawn_gateway_app(http_router, http_ctx).await;
    assert_eq!(
        expect_http_reject(
            &format!("ws://127.0.0.1:{hp}/v1/realtime?intent=transcription"),
            &[]
        )
        .await
        .0,
        StatusCode::NOT_IMPLEMENTED
    );
    hh.abort();
}

#[tokio::test]
async fn supports_24k_only_worker_rejecting_16k_and_pipelined_session_update() {
    let pcm24k = RealtimeAudioFormat {
        encoding: RealtimeAudioEncoding::PcmS16le,
        sample_rate_hz: 24_000,
        channels: 1,
    };
    let mut caps = MockRealtimeService::default_capabilities("sglang", MODEL, 2);
    caps.native_input_format = pcm24k;
    caps.supported_input_formats = vec![pcm24k];
    let mock = spawn_realtime_mock(MockRealtimeService::supported(caps.clone()), MODEL).await;
    let worker = native_worker(mock.port, ModelCard::new(MODEL), &caps);
    let (gw, ctx) = build_single_grpc_gateway(vec![worker], None, vec![], vec![]).await;
    let (port, handle) = spawn_gateway_app(gw, ctx).await;

    let mut ws = connect_ws(
        &format!("ws://127.0.0.1:{port}/v1/realtime?intent=transcription"),
        &[],
    )
    .await;
    send_json(
        &mut ws,
        json!({
            "type": "session.update",
            "session": {"type": "transcription", "audio": {"input": {"format": {"type": "audio/pcm", "rate": 16000}, "transcription": {"model": MODEL}}}}
        }),
    )
    .await;
    assert_eq!(recv_json(&mut ws).await["type"], "session.created");
    assert_eq!(
        recv_json(&mut ws).await["error"]["code"],
        "unsupported_audio_format"
    );
    assert_eq!(recv_close(&mut ws).await, Some(1008));

    let _ = ws.close(None).await;
    wait_active_sessions(&mock.service, 0).await;
    handle.abort();
}

#[tokio::test]
async fn fatal_error_abrupt_worker_drop_binary_frame_and_deferred_active_limit() {
    let caps = MockRealtimeService::default_capabilities("vllm", MODEL, 4);
    let mock_fatal = spawn_realtime_mock(
        MockRealtimeService::supported(caps.clone()).push_script(UtteranceScript {
            error: Some((ErrorCode::EngineFailure, "boom".to_string(), true)),
            ..UtteranceScript::default()
        }),
        MODEL,
    )
    .await;
    let w = native_worker(mock_fatal.port, ModelCard::new(MODEL), &caps);
    let (gw, ctx) = build_single_grpc_gateway(vec![w], None, vec![], vec![]).await;
    let (port, handle) = spawn_gateway_app(gw, ctx).await;

    let mut ws = connect_ws(
        &format!("ws://127.0.0.1:{port}/v1/realtime?model={MODEL}"),
        &[],
    )
    .await;
    let _ = recv_json(&mut ws).await;
    timeout(TEST_TIMEOUT, ws.send(WsMsg::Binary(vec![1, 2, 3].into())))
        .await
        .unwrap()
        .unwrap();
    assert_eq!(
        recv_json(&mut ws).await["error"]["code"],
        "invalid_message_type"
    );

    let audio = STANDARD.encode(sine_pcm16(480, 24_000.0));
    send_json(
        &mut ws,
        json!({"type": "input_audio_buffer.append", "audio": &audio}),
    )
    .await;
    send_json(&mut ws, json!({"type": "input_audio_buffer.commit"})).await;
    let c = recv_json(&mut ws).await;
    let failed = recv_json(&mut ws).await;
    assert_eq!(
        failed["type"],
        "conversation.item.input_audio_transcription.failed"
    );
    assert_eq!(failed["item_id"], c["item_id"]);
    assert_eq!(recv_json(&mut ws).await["error"]["code"], "upstream_error");
    assert_eq!(recv_close(&mut ws).await, Some(1011));
    handle.abort();

    let gate = Arc::new(Notify::new());
    let mock_drop = spawn_realtime_mock(
        MockRealtimeService::supported(caps.clone()).push_script(UtteranceScript {
            final_text: "never".to_string(),
            release_gate: Some(Arc::clone(&gate)),
            ..UtteranceScript::default()
        }),
        MODEL,
    )
    .await;
    let w2 = native_worker(mock_drop.port, ModelCard::new(MODEL), &caps);
    let (gw2, ctx2) = build_single_grpc_gateway(vec![w2], None, vec![], vec![]).await;
    let (port2, handle2) = spawn_gateway_app(gw2, ctx2).await;
    let mut ws2 = connect_ws(
        &format!("ws://127.0.0.1:{port2}/v1/realtime?model={MODEL}"),
        &[],
    )
    .await;
    let _ = recv_json(&mut ws2).await;
    send_json(
        &mut ws2,
        json!({"type": "input_audio_buffer.append", "audio": &audio}),
    )
    .await;
    send_json(&mut ws2, json!({"type": "input_audio_buffer.commit"})).await;
    let c2 = recv_json(&mut ws2).await;
    drop(mock_drop);
    let f2 = recv_json(&mut ws2).await;
    assert_eq!(
        f2["type"],
        "conversation.item.input_audio_transcription.failed"
    );
    assert_eq!(f2["item_id"], c2["item_id"]);
    let e2 = recv_json(&mut ws2).await;
    assert_eq!(e2["type"], "error");
    assert!(matches!(recv_close(&mut ws2).await, Some(1011 | 1012)));
    handle2.abort();

    let mock_lim = spawn_realtime_mock(MockRealtimeService::supported(caps.clone()), MODEL).await;
    let client = RealtimeClient::connect(&format!("grpc://127.0.0.1:{}", mock_lim.port))
        .await
        .unwrap();
    let tracker = LeaseTracker::new();
    let placer = Arc::new(MockPlacer {
        targets: vec![(
            format!("grpc://127.0.0.1:{}", mock_lim.port),
            caps,
            client,
            Arc::clone(&tracker),
        )],
        deferred: true,
    });
    let cfg = grpc_router_config().regular_mode(vec![]).build_unchecked();
    let ctx = create_test_app_context_with_config(&cfg).await;
    let limits = NativeRealtimeLimits {
        max_pending_total: 4,
        max_pending_per_tenant: 4,
        max_sessions_total: 1,
        max_sessions_per_tenant: 1,
        ..NativeRealtimeLimits::default()
    };
    let router = Arc::new(
        GrpcRouter::new_regular(&ctx)
            .unwrap()
            .with_native_realtime_placer(placer, limits),
    );
    let (p3, h3) = spawn_gateway_app(router, ctx).await;
    let mut held = connect_ws(
        &format!("ws://127.0.0.1:{p3}/v1/realtime?model={MODEL}"),
        &[],
    )
    .await;
    let _ = recv_json(&mut held).await;
    let mut def = connect_ws(
        &format!("ws://127.0.0.1:{p3}/v1/realtime?intent=transcription"),
        &[],
    )
    .await;
    let _ = recv_json(&mut def).await;
    send_json(
        &mut def,
        json!({"type": "session.update", "session": {"type": "transcription", "audio": {"input": {"transcription": {"model": MODEL}}}}}),
    )
    .await;
    assert_eq!(
        recv_json(&mut def).await["error"]["code"],
        "realtime_session_limit_exceeded"
    );
    assert_eq!(recv_close(&mut def).await, Some(1013));
    let _ = held.close(None).await;
    wait_active_sessions(&mock_lim.service, 0).await;
    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    while tracker.releases.load(Ordering::SeqCst) < 1 {
        assert!(tokio::time::Instant::now() < deadline);
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert_eq!(tracker.releases.load(Ordering::SeqCst), 1);
    assert_eq!(tracker.mark_opening.load(Ordering::SeqCst), 1);
    h3.abort();
}

#[derive(Clone)]
enum StubMode {
    StallReads {
        release: Arc<Notify>,
    },
    MismatchedFinalItemId,
    DelayedOpen {
        open_seen: Arc<Notify>,
        allow_ack: Arc<Notify>,
        post_open_frames: Arc<AtomicUsize>,
    },
    EmitUsage {
        counts: Vec<(u32, u32, u32)>,
    },
    CloseDrainingOnAppend,
}

#[derive(Clone)]
struct ScriptedGrpcStub {
    mode: StubMode,
    limits: RealtimeSessionLimits,
}

fn stub_limits(limits: RealtimeSessionLimits) -> ProtoSessionLimits {
    ProtoSessionLimits {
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

#[tonic::async_trait]
impl RealtimeService for ScriptedGrpcStub {
    type SessionStream = ReceiverStream<Result<ServerFrame, tonic::Status>>;

    async fn get_capabilities(
        &self,
        _request: tonic::Request<GetCapabilitiesRequest>,
    ) -> Result<tonic::Response<GetCapabilitiesResponse>, tonic::Status> {
        Err(tonic::Status::unimplemented("unused in stub"))
    }

    async fn session(
        &self,
        request: tonic::Request<tonic::Streaming<ClientFrame>>,
    ) -> Result<tonic::Response<Self::SessionStream>, tonic::Status> {
        let mut inbound = request.into_inner();
        let (tx, rx) = mpsc::channel(16);
        let mode = self.mode.clone();
        let limits = self.limits;
        #[expect(clippy::disallowed_methods, reason = "test stub exits on stream close")]
        tokio::spawn(async move {
            let Some(Ok(first)) = inbound.message().await.transpose() else {
                return;
            };
            let Some(ClientPayload::Open(open)) = first.payload else {
                return;
            };
            if let StubMode::DelayedOpen {
                open_seen,
                allow_ack,
                ..
            } = &mode
            {
                open_seen.notify_one();
                tokio::select! {
                    () = allow_ack.notified() => {}
                    () = tx.closed() => return,
                }
            }
            let fmt = ProtoAudioFormat {
                encoding: AudioEncoding::PcmS16le as i32,
                sample_rate_hz: 16_000,
                channels: 1,
            };
            let ack = OpenAck {
                session_id: open.session_id,
                protocol_version: open.protocol_version,
                model_id: MODEL.to_string(),
                model_revision: String::new(),
                engine: "vllm".to_string(),
                dp_rank: open.dp_rank.unwrap_or(0),
                accepted_input_format: Some(fmt),
                initial_generation: 1,
                limits: Some(stub_limits(limits)),
                active_sessions: 1,
                max_sessions: 4,
            };
            if tx
                .send(Ok(ServerFrame {
                    seq: 1,
                    payload: Some(ServerPayload::OpenAck(ack)),
                }))
                .await
                .is_err()
            {
                return;
            }
            match mode {
                StubMode::StallReads { release } => {
                    let _hold_inbound = inbound;
                    tokio::select! {
                        () = release.notified() => {}
                        () = tx.closed() => {}
                    }
                }
                StubMode::MismatchedFinalItemId => {
                    let mut seq = 2_u64;
                    while let Ok(Some(frame)) = inbound.message().await {
                        if let Some(ClientPayload::Commit(commit)) = frame.payload {
                            let _ = tx
                                .send(Ok(ServerFrame {
                                    seq,
                                    payload: Some(ServerPayload::Committed(UtteranceCommitted {
                                        utterance_generation: commit.utterance_generation,
                                        item_id: commit.item_id,
                                        total_samples: commit.total_samples,
                                        audio_duration_ms: 10,
                                    })),
                                }))
                                .await;
                            seq += 1;
                            let _ = tx
                                .send(Ok(ServerFrame {
                                    seq,
                                    payload: Some(ServerPayload::Final(TranscriptFinal {
                                        utterance_generation: commit.utterance_generation,
                                        item_id: "item_mismatched".to_string(),
                                        text: "bad".to_string(),
                                        engine_request_id: "e1".to_string(),
                                        submission_ordinal: 1,
                                        usage: None,
                                        detected_language: None,
                                    })),
                                }))
                                .await;
                            break;
                        }
                    }
                }
                StubMode::DelayedOpen {
                    post_open_frames, ..
                } => {
                    while let Ok(Some(frame)) = inbound.message().await {
                        if matches!(
                            frame.payload,
                            Some(
                                ClientPayload::Append(_)
                                    | ClientPayload::Commit(_)
                                    | ClientPayload::Clear(_)
                            )
                        ) {
                            post_open_frames.fetch_add(1, Ordering::SeqCst);
                        }
                    }
                }
                StubMode::EmitUsage { counts } => {
                    let mut seq = 2_u64;
                    let mut idx = 0_usize;
                    while let Ok(Some(frame)) = inbound.message().await {
                        if let Some(ClientPayload::Commit(commit)) = frame.payload {
                            let (input_tokens, output_tokens, cached_tokens) =
                                counts.get(idx).copied().unwrap_or((0, 0, 0));
                            idx += 1;
                            let _ = tx
                                .send(Ok(ServerFrame {
                                    seq,
                                    payload: Some(ServerPayload::Committed(UtteranceCommitted {
                                        utterance_generation: commit.utterance_generation,
                                        item_id: commit.item_id.clone(),
                                        total_samples: commit.total_samples,
                                        audio_duration_ms: 10,
                                    })),
                                }))
                                .await;
                            seq += 1;
                            let _ = tx
                                .send(Ok(ServerFrame {
                                    seq,
                                    payload: Some(ServerPayload::Final(TranscriptFinal {
                                        utterance_generation: commit.utterance_generation,
                                        item_id: commit.item_id,
                                        text: format!("turn-{idx}"),
                                        engine_request_id: format!("u-{idx}"),
                                        submission_ordinal: 1,
                                        usage: Some(TranscriptUsage {
                                            input_audio_ms: 10,
                                            input_tokens,
                                            output_tokens,
                                            total_tokens: input_tokens + output_tokens,
                                            cached_tokens,
                                            reencoded_audio_ms: 10,
                                            audio_tokens: 0,
                                        }),
                                        detected_language: None,
                                    })),
                                }))
                                .await;
                            seq += 1;
                        }
                    }
                }
                StubMode::CloseDrainingOnAppend => {
                    while let Ok(Some(frame)) = inbound.message().await {
                        if matches!(frame.payload, Some(ClientPayload::Append(_))) {
                            let _ = tx
                                .send(Ok(ServerFrame {
                                    seq: 2,
                                    payload: Some(ServerPayload::Closed(SessionClosed {
                                        reason: CloseReason::Draining as i32,
                                        message: "draining".to_string(),
                                        last_completed_generation: None,
                                    })),
                                }))
                                .await;
                            break;
                        }
                    }
                }
            }
        });
        Ok(tonic::Response::new(ReceiverStream::new(rx)))
    }
}

struct RunningStub {
    port: u16,
    shutdown: Option<oneshot::Sender<()>>,
}

impl Drop for RunningStub {
    fn drop(&mut self) {
        if let Some(tx) = self.shutdown.take() {
            let _ = tx.send(());
        }
    }
}

#[expect(clippy::disallowed_methods, reason = "test stub stopped on drop")]
async fn spawn_stub_realtime(
    mode: StubMode,
    limits: RealtimeSessionLimits,
    initial_window: Option<u32>,
) -> RunningStub {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind stub");
    let port = listener.local_addr().expect("stub addr").port();
    let (tx, rx) = oneshot::channel();
    let stub = ScriptedGrpcStub { mode, limits };
    let mut builder = tonic::transport::Server::builder();
    if let Some(window) = initial_window {
        builder = builder
            .initial_stream_window_size(window)
            .initial_connection_window_size(window);
    }
    tokio::spawn(async move {
        let _ = builder
            .add_service(RealtimeServiceServer::new(stub))
            .serve_with_incoming_shutdown(TcpListenerStream::new(listener), async move {
                let _ = rx.await;
            })
            .await;
    });
    RunningStub {
        port,
        shutdown: Some(tx),
    }
}

async fn wait_tracker_releases(tracker: &LeaseTracker, expected: usize) {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    while tracker.releases.load(Ordering::SeqCst) < expected {
        assert!(
            tokio::time::Instant::now() < deadline,
            "timed out waiting for {expected} lease releases, got {}",
            tracker.releases.load(Ordering::SeqCst)
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

struct SequencePlacer {
    targets: Vec<PlacerTarget>,
    cursor: AtomicUsize,
}

impl std::fmt::Debug for SequencePlacer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SequencePlacer").finish()
    }
}

#[async_trait]
impl NativeRealtimePlacer for SequencePlacer {
    fn supports_deferred_transcription(&self) -> bool {
        true
    }
    async fn place(
        &self,
        _req: &NativeRealtimePlaceRequest<'_>,
    ) -> Result<Box<dyn NativeRealtimeLease>, NativeRealtimePlaceError> {
        let idx = self.cursor.fetch_add(1, Ordering::SeqCst);
        let (id, caps, client, tracker) = &self.targets[idx % self.targets.len()];
        Ok(Box::new(ScriptedLease {
            id: id.clone(),
            caps: caps.clone(),
            client: client.clone(),
            tracker: Arc::clone(tracker),
            released: AtomicBool::new(false),
        }))
    }
}

#[tokio::test]
async fn stalled_grpc_writer_exits_and_releases_lease_and_active_permit() {
    let stub_lim = RealtimeSessionLimits {
        max_frame_bytes: 8_192,
        max_audio_chunk_bytes: 4_096,
        max_buffered_bytes: 16 * 1024 * 1024,
        max_buffered_audio_ms: 600_000,
        idle_timeout_ms: 0,
        ..Default::default()
    };
    let mut caps = MockRealtimeService::default_capabilities("vllm", MODEL, 4);
    caps.limits = stub_lim;
    let release = Arc::new(Notify::new());
    let stall_stub = spawn_stub_realtime(
        StubMode::StallReads {
            release: Arc::clone(&release),
        },
        stub_lim,
        Some(4_096),
    )
    .await;
    let healthy = spawn_realtime_mock(MockRealtimeService::supported(caps.clone()), MODEL).await;
    let c_stall = RealtimeClient::connect(&format!("grpc://127.0.0.1:{}", stall_stub.port))
        .await
        .unwrap();
    let c_ok = RealtimeClient::connect(&format!("grpc://127.0.0.1:{}", healthy.port))
        .await
        .unwrap();
    let t_stall = LeaseTracker::new();
    let t_ok = LeaseTracker::new();
    let placer = Arc::new(SequencePlacer {
        targets: vec![
            (
                format!("grpc://127.0.0.1:{}", stall_stub.port),
                caps.clone(),
                c_stall,
                Arc::clone(&t_stall),
            ),
            (
                format!("grpc://127.0.0.1:{}", healthy.port),
                caps,
                c_ok,
                Arc::clone(&t_ok),
            ),
        ],
        cursor: AtomicUsize::new(0),
    });
    let cfg = grpc_router_config().regular_mode(vec![]).build_unchecked();
    let ctx = create_test_app_context_with_config(&cfg).await;
    let limits = NativeRealtimeLimits {
        max_sessions_total: 1,
        max_sessions_per_tenant: 1,
        grpc_send_timeout: Duration::from_millis(200),
        idle_timeout: Duration::from_secs(30),
        heartbeat_interval: Duration::from_secs(60),
        ..NativeRealtimeLimits::default()
    };
    let router = Arc::new(
        GrpcRouter::new_regular(&ctx)
            .unwrap()
            .with_native_realtime_placer(placer, limits),
    );
    let (port, handle) = spawn_gateway_app(router, ctx).await;

    let mut ws = connect_ws(
        &format!("ws://127.0.0.1:{port}/v1/realtime?intent=transcription"),
        &[],
    )
    .await;
    assert_eq!(recv_json(&mut ws).await["type"], "session.created");
    send_json(
        &mut ws,
        json!({
            "type": "session.update",
            "session": {"type": "transcription", "audio": {"input": {"format": {"type": "audio/pcm", "rate": 16000}, "transcription": {"model": MODEL}}}}
        }),
    )
    .await;
    assert_eq!(recv_json(&mut ws).await["type"], "session.updated");

    let chunk = STANDARD.encode(vec![7_u8; 2_048]);
    for _ in 0..160 {
        let msg = WsMsg::Text(
            json!({"type": "input_audio_buffer.append", "audio": &chunk})
                .to_string()
                .into(),
        );
        if timeout(Duration::from_millis(500), ws.send(msg))
            .await
            .is_err()
        {
            break;
        }
    }

    let err = recv_json(&mut ws).await;
    assert_eq!(err["type"], "error");
    assert_eq!(err["error"]["code"], "upstream_timeout");
    assert_eq!(recv_close(&mut ws).await, Some(1011));
    wait_tracker_releases(&t_stall, 1).await;
    assert_eq!(
        t_stall.outcomes.lock().as_slice(),
        &[RealtimeLeaseOutcome::Failed { status_code: 504 }]
    );

    let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
    let mut second = loop {
        let req = format!("ws://127.0.0.1:{port}/v1/realtime?model={MODEL}")
            .into_client_request()
            .unwrap();
        match connect_async(req).await {
            Ok((sock, _)) => break sock,
            Err(_) if tokio::time::Instant::now() < deadline => {
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
            Err(err) => panic!("active permit was not released after stall: {err}"),
        }
    };
    assert_eq!(recv_json(&mut second).await["type"], "session.created");
    let _ = second.close(None).await;
    release.notify_waiters();
    wait_tracker_releases(&t_ok, 1).await;
    handle.abort();
}

#[tokio::test]
async fn mismatched_final_item_id_emits_terminal_failed_event() {
    let caps = MockRealtimeService::default_capabilities("vllm", MODEL, 4);
    let stub = spawn_stub_realtime(StubMode::MismatchedFinalItemId, caps.limits, None).await;
    let client = RealtimeClient::connect(&format!("grpc://127.0.0.1:{}", stub.port))
        .await
        .unwrap();
    let tracker = LeaseTracker::new();
    let placer = Arc::new(MockPlacer {
        targets: vec![(
            format!("grpc://127.0.0.1:{}", stub.port),
            caps,
            client,
            Arc::clone(&tracker),
        )],
        deferred: true,
    });
    let cfg = grpc_router_config().regular_mode(vec![]).build_unchecked();
    let ctx = create_test_app_context_with_config(&cfg).await;
    let router = Arc::new(
        GrpcRouter::new_regular(&ctx)
            .unwrap()
            .with_native_realtime_placer(placer, NativeRealtimeLimits::default()),
    );
    let (port, handle) = spawn_gateway_app(router, ctx).await;

    let mut ws = connect_ws(
        &format!("ws://127.0.0.1:{port}/v1/realtime?model={MODEL}"),
        &[],
    )
    .await;
    let _ = recv_json(&mut ws).await;
    send_json(
        &mut ws,
        json!({"type": "input_audio_buffer.append", "audio": STANDARD.encode(sine_pcm16(480, 24_000.0))}),
    )
    .await;
    send_json(&mut ws, json!({"type": "input_audio_buffer.commit"})).await;

    let committed = recv_json(&mut ws).await;
    assert_eq!(committed["type"], "input_audio_buffer.committed");
    let item_id = committed["item_id"].as_str().unwrap().to_string();

    let failed = recv_json(&mut ws).await;
    assert_eq!(
        failed["type"],
        "conversation.item.input_audio_transcription.failed"
    );
    assert_eq!(failed["item_id"], item_id);
    assert_eq!(failed["error"]["code"], "upstream_protocol_error");

    let err = recv_json(&mut ws).await;
    assert_eq!(err["type"], "error");
    assert_eq!(err["error"]["code"], "upstream_protocol_error");
    assert_eq!(recv_close(&mut ws).await, Some(1011));
    wait_tracker_releases(&tracker, 1).await;
    assert_eq!(
        tracker.outcomes.lock().as_slice(),
        &[RealtimeLeaseOutcome::Failed { status_code: 500 }]
    );
    handle.abort();
}

#[tokio::test]
async fn delayed_open_ack_rejects_pipelined_frames_and_honors_close() {
    let caps = MockRealtimeService::default_capabilities("vllm", MODEL, 4);
    let open_seen = Arc::new(Notify::new());
    let allow_ack = Arc::new(Notify::new());
    let post_open_frames = Arc::new(AtomicUsize::new(0));
    let stub = spawn_stub_realtime(
        StubMode::DelayedOpen {
            open_seen: Arc::clone(&open_seen),
            allow_ack: Arc::clone(&allow_ack),
            post_open_frames: Arc::clone(&post_open_frames),
        },
        caps.limits,
        None,
    )
    .await;
    let client = RealtimeClient::connect(&format!("grpc://127.0.0.1:{}", stub.port))
        .await
        .unwrap();
    let t1 = LeaseTracker::new();
    let t2 = LeaseTracker::new();
    let placer = Arc::new(SequencePlacer {
        targets: vec![
            (
                format!("grpc://127.0.0.1:{}", stub.port),
                caps.clone(),
                client.clone(),
                Arc::clone(&t1),
            ),
            (
                format!("grpc://127.0.0.1:{}", stub.port),
                caps,
                client,
                Arc::clone(&t2),
            ),
        ],
        cursor: AtomicUsize::new(0),
    });
    let cfg = grpc_router_config().regular_mode(vec![]).build_unchecked();
    let ctx = create_test_app_context_with_config(&cfg).await;
    let router = Arc::new(
        GrpcRouter::new_regular(&ctx)
            .unwrap()
            .with_native_realtime_placer(placer, NativeRealtimeLimits::default()),
    );
    let (port, handle) = spawn_gateway_app(router, ctx).await;
    let url = format!("ws://127.0.0.1:{port}/v1/realtime?intent=transcription");

    let mut ws1 = connect_ws(&url, &[]).await;
    assert_eq!(recv_json(&mut ws1).await["type"], "session.created");
    send_json(
        &mut ws1,
        json!({"type": "session.update", "session": {"type": "transcription", "audio": {"input": {"transcription": {"model": MODEL}}}}}),
    )
    .await;
    timeout(TEST_TIMEOUT, open_seen.notified()).await.unwrap();
    send_json(
        &mut ws1,
        json!({"type": "input_audio_buffer.append", "event_id": "e_pipe_1", "audio": STANDARD.encode([0_u8; 64])}),
    )
    .await;
    send_json(
        &mut ws1,
        json!({"type": "input_audio_buffer.commit", "event_id": "e_pipe_2"}),
    )
    .await;

    let e1 = recv_json(&mut ws1).await;
    let e2 = recv_json(&mut ws1).await;
    assert_eq!(e1["error"]["code"], "session_not_configured");
    assert_eq!(e1["error"]["event_id"], "e_pipe_1");
    assert_eq!(e2["error"]["code"], "session_not_configured");
    assert_eq!(e2["error"]["event_id"], "e_pipe_2");

    allow_ack.notify_one();
    assert_eq!(recv_json(&mut ws1).await["type"], "session.updated");
    assert_eq!(post_open_frames.load(Ordering::SeqCst), 0);
    let _ = ws1.close(None).await;
    wait_tracker_releases(&t1, 1).await;

    let mut ws2 = connect_ws(&url, &[]).await;
    assert_eq!(recv_json(&mut ws2).await["type"], "session.created");
    send_json(
        &mut ws2,
        json!({"type": "session.update", "session": {"type": "transcription", "audio": {"input": {"transcription": {"model": MODEL}}}}}),
    )
    .await;
    timeout(TEST_TIMEOUT, open_seen.notified()).await.unwrap();
    let _ = ws2.close(None).await;
    wait_tracker_releases(&t2, 1).await;
    assert_eq!(
        t2.outcomes.lock().as_slice(),
        &[RealtimeLeaseOutcome::Cancelled]
    );
    allow_ack.notify_waiters();
    handle.abort();
}

#[tokio::test]
async fn heartbeat_pings_and_pongs_do_not_extend_idle_timeout() {
    let mut caps = MockRealtimeService::default_capabilities("vllm", MODEL, 4);
    caps.limits.idle_timeout_ms = 0;
    let mock = spawn_realtime_mock(MockRealtimeService::supported(caps.clone()), MODEL).await;
    let client = RealtimeClient::connect(&format!("grpc://127.0.0.1:{}", mock.port))
        .await
        .unwrap();
    let tracker = LeaseTracker::new();
    let placer = Arc::new(MockPlacer {
        targets: vec![(
            format!("grpc://127.0.0.1:{}", mock.port),
            caps,
            client,
            Arc::clone(&tracker),
        )],
        deferred: true,
    });
    let cfg = grpc_router_config().regular_mode(vec![]).build_unchecked();
    let ctx = create_test_app_context_with_config(&cfg).await;
    let limits = NativeRealtimeLimits {
        idle_timeout: Duration::from_millis(250),
        heartbeat_interval: Duration::from_millis(40),
        ..NativeRealtimeLimits::default()
    };
    let router = Arc::new(
        GrpcRouter::new_regular(&ctx)
            .unwrap()
            .with_native_realtime_placer(placer, limits),
    );
    let (port, handle) = spawn_gateway_app(router, ctx).await;

    let mut ws = connect_ws(
        &format!("ws://127.0.0.1:{port}/v1/realtime?model={MODEL}"),
        &[],
    )
    .await;
    assert_eq!(recv_json(&mut ws).await["type"], "session.created");

    let mut pings_seen = 0_usize;
    let mut pongs_seen = 0_usize;
    let mut ping_tick = tokio::time::interval(Duration::from_millis(30));
    let event = timeout(Duration::from_secs(3), async {
        loop {
            tokio::select! {
                _ = ping_tick.tick() => {
                    let _ = ws.send(WsMsg::Ping(vec![1].into())).await;
                }
                msg = ws.next() => match msg.expect("open").expect("ok") {
                    WsMsg::Ping(b) => {
                        pings_seen += 1;
                        let _ = ws.send(WsMsg::Pong(b)).await;
                    }
                    WsMsg::Pong(_) => pongs_seen += 1,
                    WsMsg::Text(t) => break serde_json::from_str::<Value>(&t).unwrap(),
                    other => panic!("unexpected ws message: {other:?}"),
                }
            }
        }
    })
    .await
    .expect("idle timeout should fire despite pings and pongs");

    assert!(pings_seen >= 2, "expected heartbeats, saw {pings_seen}");
    assert!(pongs_seen >= 2, "expected pongs, saw {pongs_seen}");
    assert_eq!(event["error"]["code"], "session_idle_timeout");
    assert_eq!(recv_close(&mut ws).await, Some(1000));
    wait_tracker_releases(&tracker, 1).await;
    assert_eq!(
        tracker.outcomes.lock().as_slice(),
        &[RealtimeLeaseOutcome::Completed]
    );
    handle.abort();
}

struct FailConnectPlacer {
    bad_id: String,
    good: Option<PlacerTarget>,
    seen_exclusions: Arc<Mutex<Vec<Vec<String>>>>,
}

impl std::fmt::Debug for FailConnectPlacer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FailConnectPlacer").finish()
    }
}

#[async_trait]
impl NativeRealtimePlacer for FailConnectPlacer {
    fn supports_deferred_transcription(&self) -> bool {
        true
    }
    async fn place(
        &self,
        req: &NativeRealtimePlaceRequest<'_>,
    ) -> Result<Box<dyn NativeRealtimeLease>, NativeRealtimePlaceError> {
        self.seen_exclusions
            .lock()
            .push(req.excluded_workers.to_vec());
        if !req.excluded_workers.iter().any(|e| e == &self.bad_id) {
            return Err(NativeRealtimePlaceError::unavailable(
                "worker_connection_failed",
                "dial refused",
                Some(1_000),
                true,
            )
            .with_failed_worker_id(self.bad_id.clone()));
        }
        if let Some((id, caps, client, tracker)) = &self.good {
            if !req.excluded_workers.iter().any(|e| e == id) {
                return Ok(Box::new(ScriptedLease {
                    id: id.clone(),
                    caps: caps.clone(),
                    client: client.clone(),
                    tracker: Arc::clone(tracker),
                    released: AtomicBool::new(false),
                }));
            }
        }
        Err(NativeRealtimePlaceError::no_available_workers(
            "none left",
            Some(1_000),
        ))
    }
}

#[tokio::test]
async fn retryable_place_connection_failure_excludes_worker_and_fails_over() {
    let caps = MockRealtimeService::default_capabilities("vllm", MODEL, 4);
    let mock = spawn_realtime_mock(
        MockRealtimeService::supported(caps.clone()).push_script(UtteranceScript {
            final_text: "from-second".to_string(),
            ..UtteranceScript::default()
        }),
        MODEL,
    )
    .await;
    let client = RealtimeClient::connect(&format!("grpc://127.0.0.1:{}", mock.port))
        .await
        .unwrap();
    let tracker = LeaseTracker::new();
    let seen = Arc::new(Mutex::new(Vec::new()));
    let bad_id = "grpc://127.0.0.1:1@0".to_string();
    let placer = Arc::new(FailConnectPlacer {
        bad_id: bad_id.clone(),
        good: Some((
            format!("grpc://127.0.0.1:{}@1", mock.port),
            caps,
            client,
            Arc::clone(&tracker),
        )),
        seen_exclusions: Arc::clone(&seen),
    });
    let cfg = grpc_router_config().regular_mode(vec![]).build_unchecked();
    let ctx = create_test_app_context_with_config(&cfg).await;
    let router = Arc::new(
        GrpcRouter::new_regular(&ctx)
            .unwrap()
            .with_native_realtime_placer(placer, NativeRealtimeLimits::default()),
    );
    let (port, handle) = spawn_gateway_app(router, ctx).await;

    let mut ws = connect_ws(
        &format!("ws://127.0.0.1:{port}/v1/realtime?model={MODEL}"),
        &[],
    )
    .await;
    assert_eq!(recv_json(&mut ws).await["type"], "session.created");
    send_json(
        &mut ws,
        json!({"type": "input_audio_buffer.append", "audio": STANDARD.encode(sine_pcm16(480, 24_000.0))}),
    )
    .await;
    send_json(&mut ws, json!({"type": "input_audio_buffer.commit"})).await;
    let _ = recv_json(&mut ws).await;
    assert_eq!(recv_json(&mut ws).await["transcript"], "from-second");
    assert_eq!(
        seen.lock().as_slice(),
        &[Vec::<String>::new(), vec![bad_id.clone()]]
    );
    let _ = ws.close(None).await;
    wait_tracker_releases(&tracker, 1).await;
    handle.abort();

    let only_bad = Arc::new(FailConnectPlacer {
        bad_id,
        good: None,
        seen_exclusions: Arc::new(Mutex::new(Vec::new())),
    });
    let ctx2 = create_test_app_context_with_config(&cfg).await;
    let router2 = Arc::new(
        GrpcRouter::new_regular(&ctx2)
            .unwrap()
            .with_native_realtime_placer(only_bad, NativeRealtimeLimits::default()),
    );
    let (p2, h2) = spawn_gateway_app(router2, ctx2).await;
    let (status, ra) = expect_http_reject(
        &format!("ws://127.0.0.1:{p2}/v1/realtime?model={MODEL}"),
        &[],
    )
    .await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(ra.as_deref(), Some("1"));
    h2.abort();
}

#[tokio::test]
async fn oversized_audio_triggers_frame_too_large_and_oversized_ws_closes_1009() {
    let caps = MockRealtimeService::default_capabilities("vllm", MODEL, 4);
    let mock = spawn_realtime_mock(
        MockRealtimeService::supported(caps.clone()).push_script(UtteranceScript {
            final_text: "still-open".to_string(),
            ..UtteranceScript::default()
        }),
        MODEL,
    )
    .await;
    let client = RealtimeClient::connect(&format!("grpc://127.0.0.1:{}", mock.port))
        .await
        .unwrap();
    let tracker = LeaseTracker::new();
    let placer = Arc::new(MockPlacer {
        targets: vec![(
            format!("grpc://127.0.0.1:{}", mock.port),
            caps,
            client,
            Arc::clone(&tracker),
        )],
        deferred: true,
    });
    let cfg = grpc_router_config().regular_mode(vec![]).build_unchecked();
    let ctx = create_test_app_context_with_config(&cfg).await;
    let limits = NativeRealtimeLimits {
        max_ws_message_bytes: 8_192,
        ..NativeRealtimeLimits::default()
    };
    let router = Arc::new(
        GrpcRouter::new_regular(&ctx)
            .unwrap()
            .with_native_realtime_placer(placer, limits),
    );
    let (port, handle) = spawn_gateway_app(router, ctx).await;

    let mut ws = connect_ws(
        &format!("ws://127.0.0.1:{port}/v1/realtime?model={MODEL}"),
        &[],
    )
    .await;
    assert_eq!(recv_json(&mut ws).await["type"], "session.created");

    let over_pcm = STANDARD.encode(vec![0_u8; 5_378]);
    let over_pcm_msg = json!({
        "type": "input_audio_buffer.append",
        "event_id": "e_big_pcm",
        "audio": over_pcm
    });
    assert!(over_pcm_msg.to_string().len() < 8_192);
    send_json(&mut ws, over_pcm_msg).await;
    let err = recv_json(&mut ws).await;
    assert_eq!(err["error"]["code"], "frame_too_large");
    assert_eq!(err["error"]["event_id"], "e_big_pcm");

    send_json(
        &mut ws,
        json!({"type": "input_audio_buffer.append", "audio": STANDARD.encode(sine_pcm16(480, 24_000.0))}),
    )
    .await;
    send_json(&mut ws, json!({"type": "input_audio_buffer.commit"})).await;
    let _ = recv_json(&mut ws).await;
    assert_eq!(recv_json(&mut ws).await["transcript"], "still-open");

    let over_ws = json!({
        "type": "response.create",
        "event_id": "x".repeat(10_000)
    });
    send_json(&mut ws, over_ws).await;
    let mut text_events = Vec::new();
    let close_code = loop {
        match timeout(TEST_TIMEOUT, ws.next())
            .await
            .expect("close timeout")
        {
            Some(Ok(WsMsg::Text(text))) => {
                text_events.push(serde_json::from_str::<Value>(&text).unwrap());
            }
            Some(Ok(WsMsg::Close(frame))) => break frame.map(|f| u16::from(f.code)),
            Some(Ok(WsMsg::Ping(b))) => {
                let _ = ws.send(WsMsg::Pong(b)).await;
            }
            Some(Ok(WsMsg::Pong(_) | WsMsg::Binary(_) | WsMsg::Frame(_))) => {}
            Some(Err(_)) | None => break None,
        }
    };
    assert_eq!(close_code, Some(1009));
    assert!(
        text_events
            .iter()
            .any(|ev| ev["error"]["code"] == "frame_too_large"),
        "expected frame_too_large error event, got {text_events:?}"
    );
    wait_tracker_releases(&tracker, 1).await;
    assert_eq!(
        tracker.outcomes.lock().as_slice(),
        &[RealtimeLeaseOutcome::Completed]
    );
    handle.abort();
}

struct FailOpeningLease {
    inner: ScriptedLease,
    fail_opening: bool,
}

impl std::fmt::Debug for FailOpeningLease {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FailOpeningLease").finish()
    }
}

impl NativeRealtimeLease for FailOpeningLease {
    fn worker_id(&self) -> &str {
        self.inner.worker_id()
    }
    fn redacted_worker_url(&self) -> &str {
        self.inner.redacted_worker_url()
    }
    fn canonical_model_id(&self) -> &str {
        self.inner.canonical_model_id()
    }
    fn capabilities(&self) -> &NativeRealtimeCapabilities {
        self.inner.capabilities()
    }
    fn dp_rank(&self) -> Option<u32> {
        self.inner.dp_rank()
    }
    fn client(&self) -> &RealtimeClient {
        self.inner.client()
    }
    fn mark_opening(&mut self) -> Result<(), NativeRealtimePlaceError> {
        self.inner.mark_opening()?;
        if self.fail_opening {
            return Err(NativeRealtimePlaceError::unavailable(
                "realtime_lease_expired",
                "lease expired before dispatch",
                Some(1_000),
                true,
            ));
        }
        Ok(())
    }
    fn mark_opened(&mut self, rank: u32) -> Result<(), NativeRealtimePlaceError> {
        self.inner.mark_opened(rank)
    }
    fn begin_processing(&self) -> Option<Box<dyn Send + Sync>> {
        self.inner.begin_processing()
    }
    fn finish(self: Box<Self>, outcome: RealtimeLeaseOutcome) {
        self.inner.release(outcome);
    }
}

struct RetryOpeningPlacer {
    id: String,
    caps: NativeRealtimeCapabilities,
    client: RealtimeClient,
    trackers: [Arc<LeaseTracker>; 2],
    calls: AtomicUsize,
    seen_exclusions: Arc<Mutex<Vec<Vec<String>>>>,
}

impl std::fmt::Debug for RetryOpeningPlacer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RetryOpeningPlacer").finish()
    }
}

#[async_trait]
impl NativeRealtimePlacer for RetryOpeningPlacer {
    fn supports_deferred_transcription(&self) -> bool {
        true
    }
    async fn place(
        &self,
        req: &NativeRealtimePlaceRequest<'_>,
    ) -> Result<Box<dyn NativeRealtimeLease>, NativeRealtimePlaceError> {
        self.seen_exclusions
            .lock()
            .push(req.excluded_workers.to_vec());
        let idx = self.calls.fetch_add(1, Ordering::SeqCst);
        let tracker = Arc::clone(&self.trackers[idx.min(1)]);
        Ok(Box::new(FailOpeningLease {
            inner: ScriptedLease {
                id: self.id.clone(),
                caps: self.caps.clone(),
                client: self.client.clone(),
                tracker,
                released: AtomicBool::new(false),
            },
            fail_opening: idx == 0,
        }))
    }
}

#[tokio::test]
async fn reopen_invokes_lease_hooks_and_retryable_mark_opening_keeps_worker() {
    let caps = MockRealtimeService::default_capabilities("vllm", MODEL, 2);
    let mock = spawn_realtime_mock(
        MockRealtimeService::supported(caps.clone()).push_script(UtteranceScript {
            final_text: "after-reacquire".to_string(),
            ..UtteranceScript::default()
        }),
        MODEL,
    )
    .await;
    let client = RealtimeClient::connect(&format!("grpc://127.0.0.1:{}", mock.port))
        .await
        .unwrap();
    let t_reopen = LeaseTracker::new();
    let reopen_placer = Arc::new(MockPlacer {
        targets: vec![(
            format!("grpc://127.0.0.1:{}@0", mock.port),
            caps.clone(),
            client.clone(),
            Arc::clone(&t_reopen),
        )],
        deferred: true,
    });
    let cfg = grpc_router_config().regular_mode(vec![]).build_unchecked();
    let ctx = create_test_app_context_with_config(&cfg).await;
    let router = Arc::new(
        GrpcRouter::new_regular(&ctx)
            .unwrap()
            .with_native_realtime_placer(reopen_placer, NativeRealtimeLimits::default()),
    );
    let (port, handle) = spawn_gateway_app(router, ctx).await;
    let mut ws = connect_ws(
        &format!("ws://127.0.0.1:{port}/v1/realtime?model={MODEL}"),
        &[],
    )
    .await;
    assert_eq!(recv_json(&mut ws).await["type"], "session.created");
    send_json(
        &mut ws,
        json!({
            "type": "session.update",
            "session": {"type": "transcription", "audio": {"input": {"transcription": {"language": "es"}}}}
        }),
    )
    .await;
    assert_eq!(recv_json(&mut ws).await["type"], "session.updated");
    assert_eq!(t_reopen.mark_opening.load(Ordering::SeqCst), 2);
    assert_eq!(t_reopen.mark_opened.load(Ordering::SeqCst), 2);
    let _ = ws.close(None).await;
    wait_tracker_releases(&t_reopen, 1).await;
    handle.abort();

    let t_first = LeaseTracker::new();
    let t_second = LeaseTracker::new();
    let seen = Arc::new(Mutex::new(Vec::new()));
    let retry_placer = Arc::new(RetryOpeningPlacer {
        id: format!("grpc://127.0.0.1:{}@0", mock.port),
        caps,
        client,
        trackers: [Arc::clone(&t_first), Arc::clone(&t_second)],
        calls: AtomicUsize::new(0),
        seen_exclusions: Arc::clone(&seen),
    });
    let ctx2 = create_test_app_context_with_config(&cfg).await;
    let router2 = Arc::new(
        GrpcRouter::new_regular(&ctx2)
            .unwrap()
            .with_native_realtime_placer(retry_placer, NativeRealtimeLimits::default()),
    );
    let (p2, h2) = spawn_gateway_app(router2, ctx2).await;
    let mut ws2 = connect_ws(
        &format!("ws://127.0.0.1:{p2}/v1/realtime?model={MODEL}"),
        &[],
    )
    .await;
    assert_eq!(recv_json(&mut ws2).await["type"], "session.created");
    assert_eq!(
        seen.lock().as_slice(),
        &[Vec::<String>::new(), Vec::<String>::new()]
    );
    assert_eq!(t_first.releases.load(Ordering::SeqCst), 1);
    assert!(matches!(
        t_first.outcomes.lock().as_slice(),
        [RealtimeLeaseOutcome::PreOpenRefused {
            retryable: true,
            ..
        }]
    ));
    send_json(
        &mut ws2,
        json!({"type": "input_audio_buffer.append", "audio": STANDARD.encode(sine_pcm16(480, 24_000.0))}),
    )
    .await;
    send_json(&mut ws2, json!({"type": "input_audio_buffer.commit"})).await;
    let _ = recv_json(&mut ws2).await;
    assert_eq!(recv_json(&mut ws2).await["transcript"], "after-reacquire");
    let _ = ws2.close(None).await;
    wait_tracker_releases(&t_second, 1).await;
    assert_eq!(
        t_second.outcomes.lock().as_slice(),
        &[RealtimeLeaseOutcome::Completed]
    );
    h2.abort();
}

#[tokio::test]
async fn session_records_accumulated_transcript_usage_on_lease() {
    let caps = MockRealtimeService::default_capabilities("vllm", MODEL, 4);
    let stub = spawn_stub_realtime(
        StubMode::EmitUsage {
            counts: vec![(100, 25, 40), (50, 10, 5)],
        },
        caps.limits,
        None,
    )
    .await;
    let client = RealtimeClient::connect(&format!("grpc://127.0.0.1:{}", stub.port))
        .await
        .unwrap();
    let tracker = LeaseTracker::new();
    let placer = Arc::new(MockPlacer {
        targets: vec![(
            format!("grpc://127.0.0.1:{}", stub.port),
            caps,
            client,
            Arc::clone(&tracker),
        )],
        deferred: true,
    });
    let cfg = grpc_router_config().regular_mode(vec![]).build_unchecked();
    let ctx = create_test_app_context_with_config(&cfg).await;
    let router = Arc::new(
        GrpcRouter::new_regular(&ctx)
            .unwrap()
            .with_native_realtime_placer(placer, NativeRealtimeLimits::default()),
    );
    let (port, handle) = spawn_gateway_app(router, ctx).await;

    let mut ws = connect_ws(
        &format!("ws://127.0.0.1:{port}/v1/realtime?model={MODEL}"),
        &[],
    )
    .await;
    assert_eq!(recv_json(&mut ws).await["type"], "session.created");
    for expected in ["turn-1", "turn-2"] {
        send_json(
            &mut ws,
            json!({"type": "input_audio_buffer.append", "audio": STANDARD.encode(sine_pcm16(480, 24_000.0))}),
        )
        .await;
        send_json(&mut ws, json!({"type": "input_audio_buffer.commit"})).await;
        assert_eq!(
            recv_json(&mut ws).await["type"],
            "input_audio_buffer.committed"
        );
        assert_eq!(recv_json(&mut ws).await["transcript"], expected);
    }
    let _ = ws.close(None).await;
    wait_tracker_releases(&tracker, 1).await;
    assert_eq!(
        tracker.usage.lock().as_slice(),
        &[(100, 25, 40), (50, 10, 5)]
    );
    assert_eq!(
        tracker.outcomes.lock().as_slice(),
        &[RealtimeLeaseOutcome::Completed]
    );
    handle.abort();
}

#[tokio::test]
async fn production_placer_sole_unreachable_worker_returns_503_not_429() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let dead_port = listener.local_addr().unwrap().port();
    drop(listener);
    let caps = MockRealtimeService::default_capabilities("vllm", MODEL, 2);
    let worker = native_worker(dead_port, ModelCard::new(MODEL), &caps);
    let (gw, ctx) = build_single_grpc_gateway(vec![worker], None, vec![], vec![]).await;
    let (port, handle) = spawn_gateway_app(gw, ctx).await;

    let (status, retry_after) = expect_http_reject(
        &format!("ws://127.0.0.1:{port}/v1/realtime?model={MODEL}"),
        &[],
    )
    .await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert!(retry_after.is_some());
    handle.abort();
}

#[tokio::test]
async fn deferred_valid_model_under_full_capacity_closes_1013() {
    let caps = MockRealtimeService::default_capabilities("vllm", MODEL, 1);
    let mock = spawn_realtime_mock(MockRealtimeService::supported(caps.clone()), MODEL).await;
    let worker = native_worker(mock.port, ModelCard::new(MODEL), &caps);
    let (gw, ctx) = build_single_grpc_gateway(vec![worker], None, vec![], vec![]).await;
    let (port, handle) = spawn_gateway_app(gw, Arc::clone(&ctx)).await;

    let mut held = connect_ws(
        &format!("ws://127.0.0.1:{port}/v1/realtime?model={MODEL}"),
        &[],
    )
    .await;
    assert_eq!(recv_json(&mut held).await["type"], "session.created");

    let shared_placer = Arc::new(GatewayNativeRealtimePlacer::new(
        ctx.realtime_placer.clone(),
        ctx.worker_registry.clone(),
    ));
    let short_limits = NativeRealtimeLimits {
        setup_timeout: Duration::from_millis(200),
        ..NativeRealtimeLimits::default()
    };
    let cap_router = Arc::new(
        GrpcRouter::new_regular(&ctx)
            .unwrap()
            .with_native_realtime_placer(shared_placer, short_limits),
    );
    let (cap_port, cap_handle) = spawn_gateway_app(cap_router, ctx).await;

    let mut ws = connect_ws(
        &format!("ws://127.0.0.1:{cap_port}/v1/realtime?intent=transcription"),
        &[],
    )
    .await;
    assert_eq!(recv_json(&mut ws).await["type"], "session.created");
    send_json(
        &mut ws,
        json!({"type": "session.update", "session": {"type": "transcription", "audio": {"input": {"transcription": {"model": MODEL}}}}}),
    )
    .await;
    let err = recv_json(&mut ws).await;
    assert_eq!(err["type"], "error");
    assert_eq!(err["error"]["type"], "rate_limit_error");
    assert_eq!(err["error"]["code"], "policy_hold_timeout");
    assert_eq!(recv_close(&mut ws).await, Some(1013));

    cap_handle.abort();
    let _ = held.close(None).await;
    wait_active_sessions(&mock.service, 0).await;
    handle.abort();
}

#[tokio::test]
async fn policy_refused_response_preserved_on_eager_and_translated_on_deferred() {
    use axum::{body::Body, response::Response};

    const BODY: &str = r#"{"error":{"code":"rate_limit_exceeded","message":"tenant cap hit"}}"#;

    #[derive(Debug)]
    struct PolicyRefusedPlacer;

    #[async_trait]
    impl NativeRealtimePlacer for PolicyRefusedPlacer {
        fn supports_deferred_transcription(&self) -> bool {
            true
        }
        async fn place(
            &self,
            _req: &NativeRealtimePlaceRequest<'_>,
        ) -> Result<Box<dyn NativeRealtimeLease>, NativeRealtimePlaceError> {
            let resp = Response::builder()
                .status(StatusCode::TOO_MANY_REQUESTS)
                .header("content-type", "application/json")
                .header(RETRY_AFTER, "7")
                .header("x-smg-preempted", "1")
                .header("x-refusal-detail", "tenant-cap")
                .body(Body::from(BODY))
                .unwrap();
            Err(NativeRealtimePlaceError::rate_limited(
                "rate_limit_exceeded",
                "Realtime placement refused (429 rate_limit_exceeded)",
                Some(7_000),
            )
            .with_raw_response(resp))
        }
    }

    let cfg = grpc_router_config().regular_mode(vec![]).build_unchecked();
    let ctx = create_test_app_context_with_config(&cfg).await;
    let router = Arc::new(
        GrpcRouter::new_regular(&ctx)
            .unwrap()
            .with_native_realtime_placer(
                Arc::new(PolicyRefusedPlacer),
                NativeRealtimeLimits::default(),
            ),
    );
    let (port, handle) = spawn_gateway_app(router, ctx).await;

    let req = format!("ws://127.0.0.1:{port}/v1/realtime?model={MODEL}")
        .into_client_request()
        .unwrap();
    let err = timeout(TEST_TIMEOUT, connect_async(req))
        .await
        .unwrap()
        .unwrap_err();
    match err {
        WsError::Http(resp) => {
            assert_eq!(resp.status(), StatusCode::TOO_MANY_REQUESTS);
            assert_eq!(resp.headers()["x-smg-preempted"], "1");
            assert_eq!(resp.headers()["x-refusal-detail"], "tenant-cap");
            assert_eq!(resp.headers()[RETRY_AFTER], "7");
            assert_eq!(resp.body().as_deref(), Some(BODY.as_bytes()));
        }
        other => panic!("expected WsError::Http, got {other:?}"),
    }

    let mut ws = connect_ws(
        &format!("ws://127.0.0.1:{port}/v1/realtime?intent=transcription"),
        &[],
    )
    .await;
    assert_eq!(recv_json(&mut ws).await["type"], "session.created");
    send_json(
        &mut ws,
        json!({"type": "session.update", "session": {"type": "transcription", "audio": {"input": {"transcription": {"model": MODEL}}}}}),
    )
    .await;
    let ws_err = recv_json(&mut ws).await;
    assert_eq!(ws_err["type"], "error");
    assert_eq!(ws_err["error"]["code"], "rate_limit_exceeded");
    assert_eq!(recv_close(&mut ws).await, Some(1013));
    handle.abort();
}

#[tokio::test]
async fn worker_advertised_alias_model_id_sent_on_open_and_reopen() {
    let caps = MockRealtimeService::default_capabilities("vllm", "worker-alias", 4);
    let mock =
        spawn_realtime_mock(MockRealtimeService::supported(caps.clone()), "worker-alias").await;
    let card = ModelCard::new("canonical-asr").with_alias("worker-alias");
    let worker = native_worker(mock.port, card, &caps);
    let (gw, ctx) = build_single_grpc_gateway(vec![worker], None, vec![], vec![]).await;
    let (port, handle) = spawn_gateway_app(gw, ctx).await;

    let mut ws = connect_ws(
        &format!("ws://127.0.0.1:{port}/v1/realtime?model=canonical-asr"),
        &[],
    )
    .await;
    assert_eq!(recv_json(&mut ws).await["type"], "session.created");
    send_json(
        &mut ws,
        json!({"type": "session.update", "session": {"type": "transcription", "audio": {"input": {"transcription": {"language": "fr"}}}}}),
    )
    .await;
    assert_eq!(recv_json(&mut ws).await["type"], "session.updated");

    let opens: Vec<(String, Option<String>)> = mock
        .service
        .recorded_frames()
        .into_iter()
        .filter_map(|f| match f.payload {
            Some(ClientPayload::Open(o)) => Some((o.model_id, o.language)),
            _ => None,
        })
        .collect();
    assert_eq!(
        opens,
        vec![
            ("worker-alias".to_string(), None),
            ("worker-alias".to_string(), Some("fr".to_string())),
        ]
    );
    let _ = ws.close(None).await;
    wait_active_sessions(&mock.service, 0).await;
    handle.abort();
}

#[tokio::test]
async fn pipelined_valid_events_during_slow_bind_do_not_trip_error_limit() {
    let caps = MockRealtimeService::default_capabilities("vllm", MODEL, 4);
    let open_seen = Arc::new(Notify::new());
    let allow_ack = Arc::new(Notify::new());
    let post_open_frames = Arc::new(AtomicUsize::new(0));
    let stub = spawn_stub_realtime(
        StubMode::DelayedOpen {
            open_seen: Arc::clone(&open_seen),
            allow_ack: Arc::clone(&allow_ack),
            post_open_frames: Arc::clone(&post_open_frames),
        },
        caps.limits,
        None,
    )
    .await;
    let client = RealtimeClient::connect(&format!("grpc://127.0.0.1:{}", stub.port))
        .await
        .unwrap();
    let t1 = LeaseTracker::new();
    let t2 = LeaseTracker::new();
    let placer = Arc::new(SequencePlacer {
        targets: vec![
            (
                format!("grpc://127.0.0.1:{}", stub.port),
                caps.clone(),
                client.clone(),
                Arc::clone(&t1),
            ),
            (
                format!("grpc://127.0.0.1:{}", stub.port),
                caps,
                client,
                Arc::clone(&t2),
            ),
        ],
        cursor: AtomicUsize::new(0),
    });
    let cfg = grpc_router_config().regular_mode(vec![]).build_unchecked();
    let ctx = create_test_app_context_with_config(&cfg).await;
    let limits = NativeRealtimeLimits {
        max_consecutive_client_errors: 4,
        ..NativeRealtimeLimits::default()
    };
    let router = Arc::new(
        GrpcRouter::new_regular(&ctx)
            .unwrap()
            .with_native_realtime_placer(placer, limits),
    );
    let (port, handle) = spawn_gateway_app(router, ctx).await;
    let url = format!("ws://127.0.0.1:{port}/v1/realtime?intent=transcription");

    let mut ws1 = connect_ws(&url, &[]).await;
    assert_eq!(recv_json(&mut ws1).await["type"], "session.created");
    send_json(
        &mut ws1,
        json!({"type": "session.update", "session": {"type": "transcription", "audio": {"input": {"transcription": {"model": MODEL}}}}}),
    )
    .await;
    timeout(TEST_TIMEOUT, open_seen.notified()).await.unwrap();
    for i in 0..20 {
        send_json(
            &mut ws1,
            json!({"type": "input_audio_buffer.append", "event_id": format!("p_{i}"), "audio": STANDARD.encode([0_u8; 64])}),
        )
        .await;
        let err = recv_json(&mut ws1).await;
        assert_eq!(err["error"]["code"], "session_not_configured");
    }
    allow_ack.notify_one();
    assert_eq!(recv_json(&mut ws1).await["type"], "session.updated");
    assert_eq!(post_open_frames.load(Ordering::SeqCst), 0);
    let _ = ws1.close(None).await;
    wait_tracker_releases(&t1, 1).await;

    let mut ws2 = connect_ws(&url, &[]).await;
    assert_eq!(recv_json(&mut ws2).await["type"], "session.created");
    send_json(
        &mut ws2,
        json!({"type": "session.update", "session": {"type": "transcription", "audio": {"input": {"transcription": {"model": MODEL}}}}}),
    )
    .await;
    timeout(TEST_TIMEOUT, open_seen.notified()).await.unwrap();
    for _ in 0..4 {
        ws2.send(WsMsg::Text("{not-json".into())).await.unwrap();
        let err = recv_json(&mut ws2).await;
        assert_eq!(err["type"], "error");
    }
    assert_eq!(recv_close(&mut ws2).await, Some(1008));
    wait_tracker_releases(&t2, 1).await;
    allow_ack.notify_waiters();
    handle.abort();
}

#[tokio::test]
async fn draining_close_during_write_preserves_1012_and_cancels_lease() {
    let caps = MockRealtimeService::default_capabilities("vllm", MODEL, 4);
    let stub = spawn_stub_realtime(StubMode::CloseDrainingOnAppend, caps.limits, None).await;
    let client = RealtimeClient::connect(&format!("grpc://127.0.0.1:{}", stub.port))
        .await
        .unwrap();
    let tracker = LeaseTracker::new();
    let placer = Arc::new(MockPlacer {
        targets: vec![(
            format!("grpc://127.0.0.1:{}", stub.port),
            caps,
            client,
            Arc::clone(&tracker),
        )],
        deferred: true,
    });
    let cfg = grpc_router_config().regular_mode(vec![]).build_unchecked();
    let ctx = create_test_app_context_with_config(&cfg).await;
    let router = Arc::new(
        GrpcRouter::new_regular(&ctx)
            .unwrap()
            .with_native_realtime_placer(placer, NativeRealtimeLimits::default()),
    );
    let (port, handle) = spawn_gateway_app(router, ctx).await;

    let mut ws = connect_ws(
        &format!("ws://127.0.0.1:{port}/v1/realtime?model={MODEL}"),
        &[],
    )
    .await;
    assert_eq!(recv_json(&mut ws).await["type"], "session.created");
    let frame = json!({"type": "input_audio_buffer.append", "audio": STANDARD.encode(sine_pcm16(480, 24_000.0))}).to_string();
    for _ in 0..8 {
        if ws.send(WsMsg::Text(frame.clone().into())).await.is_err() {
            break;
        }
    }
    let mut saw_draining = false;
    let close_code = loop {
        match timeout(TEST_TIMEOUT, ws.next()).await.unwrap() {
            Some(Ok(WsMsg::Text(text))) => {
                let v: Value = serde_json::from_str(&text).unwrap();
                if v["error"]["code"] == "server_shutting_down" {
                    saw_draining = true;
                }
            }
            Some(Ok(WsMsg::Close(f))) => break f.map(|c| u16::from(c.code)),
            Some(Ok(WsMsg::Ping(b))) => {
                let _ = ws.send(WsMsg::Pong(b)).await;
            }
            Some(Ok(_)) => {}
            Some(Err(_)) | None => break None,
        }
    };
    assert!(saw_draining, "expected server_shutting_down error event");
    assert_eq!(close_code, Some(1012));
    wait_tracker_releases(&tracker, 1).await;
    assert_eq!(
        tracker.outcomes.lock().as_slice(),
        &[RealtimeLeaseOutcome::Cancelled]
    );
    handle.abort();
}

#[tokio::test]
async fn open_ack_timeout_cancels_when_shortened_and_fails_504_when_full() {
    struct DelayedPlacer {
        delay: Duration,
        target: PlacerTarget,
    }
    impl std::fmt::Debug for DelayedPlacer {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("DelayedPlacer").finish()
        }
    }
    #[async_trait]
    impl NativeRealtimePlacer for DelayedPlacer {
        fn supports_deferred_transcription(&self) -> bool {
            true
        }
        async fn place(
            &self,
            _req: &NativeRealtimePlaceRequest<'_>,
        ) -> Result<Box<dyn NativeRealtimeLease>, NativeRealtimePlaceError> {
            if !self.delay.is_zero() {
                tokio::time::sleep(self.delay).await;
            }
            let (id, caps, client, tracker) = &self.target;
            Ok(Box::new(ScriptedLease {
                id: id.clone(),
                caps: caps.clone(),
                client: client.clone(),
                tracker: Arc::clone(tracker),
                released: AtomicBool::new(false),
            }))
        }
    }

    let caps = MockRealtimeService::default_capabilities("vllm", MODEL, 4);
    let stub = spawn_stub_realtime(
        StubMode::DelayedOpen {
            open_seen: Arc::new(Notify::new()),
            allow_ack: Arc::new(Notify::new()),
            post_open_frames: Arc::new(AtomicUsize::new(0)),
        },
        caps.limits,
        None,
    )
    .await;
    let client = RealtimeClient::connect(&format!("grpc://127.0.0.1:{}", stub.port))
        .await
        .unwrap();
    let cfg = grpc_router_config().regular_mode(vec![]).build_unchecked();

    for (delay, setup_timeout, open_timeout, expected) in [
        (
            Duration::from_millis(100),
            Duration::from_millis(180),
            Duration::from_millis(600),
            RealtimeLeaseOutcome::Cancelled,
        ),
        (
            Duration::ZERO,
            Duration::from_secs(2),
            Duration::from_millis(120),
            RealtimeLeaseOutcome::Failed { status_code: 504 },
        ),
    ] {
        let tracker = LeaseTracker::new();
        let placer = Arc::new(DelayedPlacer {
            delay,
            target: (
                format!("grpc://127.0.0.1:{}", stub.port),
                caps.clone(),
                client.clone(),
                Arc::clone(&tracker),
            ),
        });
        let ctx = create_test_app_context_with_config(&cfg).await;
        let limits = NativeRealtimeLimits {
            setup_timeout,
            open_timeout,
            ..NativeRealtimeLimits::default()
        };
        let router = Arc::new(
            GrpcRouter::new_regular(&ctx)
                .unwrap()
                .with_native_realtime_placer(placer, limits),
        );
        let (port, handle) = spawn_gateway_app(router, ctx).await;
        let (status, _) = expect_http_reject(
            &format!("ws://127.0.0.1:{port}/v1/realtime?model={MODEL}"),
            &[],
        )
        .await;
        assert_eq!(status, StatusCode::GATEWAY_TIMEOUT);
        wait_tracker_releases(&tracker, 1).await;
        assert_eq!(tracker.outcomes.lock().as_slice(), &[expected]);
        handle.abort();
    }
}

#[tokio::test]
#[ignore = "loopback fixture server for e2e_test/realtime/test_realtime_native_sdk.py"]
#[expect(
    clippy::print_stdout,
    reason = "prints bound loopback URL for the SDK test runner"
)]
async fn serve_native_realtime_sdk_fixture() {
    use std::io::Write as _;

    let api_key =
        std::env::var("SMG_REALTIME_SDK_API_KEY").unwrap_or_else(|_| "test-sdk-key".to_string());
    let caps = MockRealtimeService::default_capabilities("vllm", MODEL, 8);
    let mut mock_svc = MockRealtimeService::supported(caps.clone());
    for _ in 0..16 {
        mock_svc = mock_svc.push_script(UtteranceScript {
            partials: vec![
                ScriptedPartial {
                    kind: PartialKind::StableDelta,
                    text: "hello ".to_string(),
                    engine_request_id: "sdk-1".to_string(),
                    submission_ordinal: 1,
                    audio_end_ms: 10,
                    token_count: 1,
                },
                ScriptedPartial {
                    kind: PartialKind::ProvisionalDelta,
                    text: "DO_NOT_EMIT".to_string(),
                    engine_request_id: "sdk-1".to_string(),
                    submission_ordinal: 2,
                    audio_end_ms: 15,
                    token_count: 1,
                },
            ],
            final_text: "hello world".to_string(),
            detected_language: Some("en".to_string()),
            ..UtteranceScript::default()
        });
    }
    let mock = spawn_realtime_mock(mock_svc, MODEL).await;
    let worker = native_worker(mock.port, ModelCard::new(MODEL), &caps);
    let (gw, ctx) = build_single_grpc_gateway(vec![worker], Some(&api_key), vec![], vec![]).await;
    let (port, handle) = spawn_gateway_app(gw, ctx).await;
    let ws_url = format!("ws://127.0.0.1:{port}/v1");
    if let Ok(path) = std::env::var("SMG_REALTIME_SDK_READY_FILE") {
        std::fs::write(&path, &ws_url).expect("write ready file");
    }
    println!("REALTIME_WS_BASE={ws_url}");
    let _ = std::io::stdout().flush();

    if let Ok(stop_path) = std::env::var("SMG_REALTIME_SDK_STOP_FILE") {
        while !std::path::Path::new(&stop_path).exists() {
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    } else {
        let _ = tokio::signal::ctrl_c().await;
    }
    handle.abort();
    drop(mock);
}
