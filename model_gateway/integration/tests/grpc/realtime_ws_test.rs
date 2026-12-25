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
            NativeRealtimeLease, NativeRealtimePlaceError, NativeRealtimePlaceRequest,
            NativeRealtimePlacer, RealtimeLeaseOutcome,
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
    realtime_proto::{client_frame::Payload as ClientPayload, ErrorCode, PartialKind},
};
use smg_worker::{
    identity::basic::{ConnectionMode, RuntimeType, Worker, WorkerType},
    realtime::{
        NativeRealtimeCapabilities, RealtimeAudioEncoding, RealtimeAudioFormat,
        REALTIME_NATIVE_CAPABILITIES_LABEL,
    },
};
use tokio::{
    net::TcpListener,
    sync::{oneshot, Notify},
    time::timeout,
};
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
    fn mark_opening(&mut self) {
        self.tracker.mark_opening.fetch_add(1, Ordering::SeqCst);
    }
    fn mark_opened(&mut self, _rank: u32) {
        self.tracker.mark_opened.fetch_add(1, Ordering::SeqCst);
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
    let (port, handle) = spawn_gateway_app(gw, ctx).await;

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
    let (status, retry_after) = expect_http_reject(
        &format!("ws://127.0.0.1:{port}/v1/realtime?model={MODEL}"),
        &[],
    )
    .await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert!(retry_after.is_some());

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
