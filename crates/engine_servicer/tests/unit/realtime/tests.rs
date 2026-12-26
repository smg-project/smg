use std::{
    collections::{BTreeMap, HashMap},
    pin::Pin,
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Arc, Mutex, PoisonError,
    },
    task::{Context, Poll},
    thread::ThreadId,
    time::Duration,
};

use bytes::Bytes;
use engine_zmq_client::{
    mock_engine::{connect_to_frontend, default_ready_response},
    EngineId, LoadSignal,
};
use futures::{future::BoxFuture, Stream, StreamExt};
use prost::Message as _;
use smg_grpc_client::{
    common_proto as common,
    realtime::{
        NativeRealtimeCapabilities, OpenOutcome, RealtimeAudioEncoding, RealtimeAudioFormat,
        RealtimeClient, RealtimeOperation, RealtimeSessionLimits, RealtimeTurnDetection,
        PROTOCOL_VERSION,
    },
    realtime_proto::{
        client_frame, server_frame, AudioAppend, AudioEncoding, AudioFormat as ProtoAudioFormat,
        CancelUtterance, ClearUtterance, ClientFrame, CloseReason, CloseSession, CommitUtterance,
        ErrorCode, OpenSession, PartialKind, RealtimeOperation as ProtoOperation, ServerFrame,
        TranscriptUsage, TurnDetectionMode,
    },
    vllm_proto::{self as vllm, vllm_engine_client::VllmEngineClient},
};
use tokio::sync::{mpsc, Notify};
use tonic::{Code, Status};

use super::*;
use crate::{
    kv_events::values_changed,
    load_stream::{load_records, Cadence, RankedLoads},
    metrics::{names, Identity, ServicerMetrics, ServicerState, Snapshot},
    requests::RequestRegistry,
    testing::{grpc_channel, handshake_address, http_get, servicer_config, thread_logs, Bounded},
    ServicerConfig, SglangModelInfo, SglangServicerConfig, SglangServicerServer,
    TokenSpeedModelInfo, TokenSpeedServicerConfig, TokenSpeedServicerServer, TrtllmModelInfo,
    TrtllmServicerConfig, TrtllmServicerServer, VllmModelInfo, VllmServicerConfig,
    VllmServicerServer,
};

const MODEL: &str = "Qwen/Qwen3-ASR-1.7B";
const PCM_16K_20MS_BYTES: usize = 640; // 320 mono s16le samples at 16 kHz.
const PCM_16K_20MS_SAMPLES: u64 = 320;

fn pcm16k_format() -> RealtimeAudioFormat {
    RealtimeAudioFormat {
        encoding: RealtimeAudioEncoding::PcmS16le,
        sample_rate_hz: 16_000,
        channels: 1,
    }
}

fn proto_pcm16k() -> ProtoAudioFormat {
    ProtoAudioFormat {
        encoding: AudioEncoding::PcmS16le as i32,
        sample_rate_hz: 16_000,
        channels: 1,
    }
}

fn default_caps(max_sessions: u32) -> NativeRealtimeCapabilities {
    let fmt = pcm16k_format();
    NativeRealtimeCapabilities {
        protocol_version: PROTOCOL_VERSION,
        min_protocol_version: 1,
        max_protocol_version: 1,
        engine: "vllm".to_string(),
        model_id: MODEL.to_string(),
        model_revision: "rev-test".to_string(),
        operations: vec![RealtimeOperation::Transcription],
        supported_input_formats: vec![fmt],
        native_input_format: fmt,
        supported_turn_detection: vec![RealtimeTurnDetection::Manual],
        max_sessions,
        data_parallel_size: 1,
        available_dp_ranks: vec![0],
        limits: RealtimeSessionLimits::default(),
        emits_provisional_partials: true,
        supports_language_hint: true,
        supports_prompt_hint: true,
        emits_pre_commit_partials: true,
        segment_duration_ms: Some(5_000),
    }
}

fn open_msg(session_id: &str) -> OpenSession {
    OpenSession {
        session_id: session_id.to_string(),
        protocol_version: PROTOCOL_VERSION,
        model_id: MODEL.to_string(),
        operation: ProtoOperation::Transcription as i32,
        input_format: Some(proto_pcm16k()),
        turn_detection: TurnDetectionMode::Manual as i32,
        dp_rank: None,
        language: None,
        prompt: None,
        include_provisional_partials: false,
    }
}

fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

#[derive(Default)]
struct SessionRecord {
    appended: Vec<RealtimeAudioChunk>,
    committed: Vec<RealtimeCommitRequest>,
    cleared: Vec<u64>,
    cancelled: Vec<u64>,
    closed: Option<CloseReason>,
}

struct LiveCounter(Arc<AtomicUsize>);
impl LiveCounter {
    fn enter(counter: &Arc<AtomicUsize>) -> Self {
        counter.fetch_add(1, Ordering::AcqRel);
        Self(Arc::clone(counter))
    }
}
impl Drop for LiveCounter {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

struct MockHandle {
    events: Mutex<Option<mpsc::Sender<RealtimeBackendEvent>>>,
    audio_credits: RealtimeAudioCredits,
    record: Arc<Mutex<SessionRecord>>,
    activity: Arc<Notify>,
    auto_final: Arc<AtomicBool>,
    block_on_auto_final: Arc<AtomicBool>,
    emit_consumed_on_append: Arc<AtomicBool>,
    append_gate: Arc<Mutex<Option<Arc<Notify>>>>,
    append_gates_by_gen: Arc<Mutex<HashMap<u64, Arc<Notify>>>>,
    append_entered: Arc<Notify>,
    append_live_futures: Arc<AtomicUsize>,
    cancel_observed_live_appends: Arc<AtomicUsize>,
    close_observed_live_appends: Arc<AtomicUsize>,
    commit_gate: Arc<Mutex<Option<Arc<Notify>>>>,
    commit_entered: Arc<Notify>,
    cancel_gate: Arc<Mutex<Option<Arc<Notify>>>>,
    cancel_entered: Arc<Notify>,
    fail_clear: Arc<Mutex<Option<(ErrorCode, String, bool)>>>,
    fail_cancel: Arc<Mutex<Option<(ErrorCode, String, bool)>>>,
    offload: RealtimeOffload,
}

impl MockHandle {
    fn snapshot(&self) -> (usize, usize, Vec<u64>, Vec<u64>, Option<CloseReason>) {
        let rec = lock(&self.record);
        (
            rec.appended.len(),
            rec.committed.len(),
            rec.cleared.clone(),
            rec.cancelled.clone(),
            rec.closed,
        )
    }

    fn committed_generations(&self) -> Vec<u64> {
        lock(&self.record)
            .committed
            .iter()
            .map(|req| req.utterance_generation)
            .collect()
    }

    fn event_tx(&self) -> Option<mpsc::Sender<RealtimeBackendEvent>> {
        lock(&self.events).clone()
    }

    fn close_events(&self) {
        lock(&self.events).take();
    }

    async fn emit(&self, event: RealtimeBackendEvent) {
        let tx = self.event_tx().expect("events sender open");
        tx.send(event).await.expect("send backend event");
    }

    fn try_emit(&self, event: RealtimeBackendEvent) -> bool {
        self.event_tx().is_some_and(|tx| tx.try_send(event).is_ok())
    }
}

fn make_error(spec: (ErrorCode, String, bool), generation: u64) -> RealtimeBackendError {
    if spec.2 {
        RealtimeBackendError::fatal(spec.0, spec.1).with_utterance_generation(generation)
    } else {
        RealtimeBackendError::non_fatal(spec.0, spec.1, Some(generation))
    }
}

impl RealtimeSessionHandle for MockHandle {
    fn append_audio(
        &self,
        chunk: RealtimeAudioChunk,
    ) -> BoxFuture<'_, Result<(), RealtimeBackendError>> {
        let live = LiveCounter::enter(&self.append_live_futures);
        Box::pin(async move {
            let _live = live;
            let generation = chunk.utterance_generation;
            let bytes = chunk.pcm.len() as u64;
            let audio_ms = (chunk.sample_count.saturating_mul(1_000) / 16_000) as u32;
            lock(&self.record).appended.push(chunk);
            self.activity.notify_waiters();
            let gate = lock(&self.append_gates_by_gen)
                .get(&generation)
                .cloned()
                .or_else(|| lock(&self.append_gate).clone());
            if let Some(gate) = gate {
                self.append_entered.notify_waiters();
                gate.notified().await;
            }
            if self.emit_consumed_on_append.load(Ordering::Acquire) {
                if let Some(tx) = self.event_tx() {
                    let _ = tx.try_send(RealtimeBackendEvent::AudioConsumed {
                        utterance_generation: generation,
                        bytes,
                        audio_ms,
                    });
                }
            }
            Ok(())
        })
    }

    fn commit_utterance(
        &self,
        request: RealtimeCommitRequest,
    ) -> BoxFuture<'_, Result<(), RealtimeBackendError>> {
        Box::pin(async move {
            let auto = self.auto_final.load(Ordering::Acquire);
            let block_auto = self.block_on_auto_final.load(Ordering::Acquire);
            lock(&self.record).committed.push(request.clone());
            self.activity.notify_waiters();
            let gate = lock(&self.commit_gate).clone();
            if let Some(gate) = gate {
                self.commit_entered.notify_waiters();
                gate.notified().await;
            }
            if auto || block_auto {
                let event = RealtimeBackendEvent::Final(RealtimeFinalEvent {
                    utterance_generation: request.utterance_generation,
                    item_id: request.item_id,
                    text: format!("gen-{}", request.utterance_generation),
                    engine_request_id: format!("eng-{}", request.utterance_generation),
                    submission_ordinal: 1,
                    usage: TranscriptUsage {
                        input_audio_ms: request.audio_duration_ms,
                        input_tokens: 1,
                        output_tokens: 1,
                        total_tokens: 2,
                        cached_tokens: 0,
                        reencoded_audio_ms: request.audio_duration_ms,
                        audio_tokens: 1,
                    },
                    detected_language: Some("en".to_string()),
                });
                if let Some(tx) = self.event_tx() {
                    if block_auto {
                        let _ = tx.send(event).await;
                    } else {
                        let _ = tx.try_send(event);
                    }
                }
            }
            Ok(())
        })
    }

    fn clear_utterance(
        &self,
        utterance_generation: u64,
    ) -> BoxFuture<'_, Result<(), RealtimeBackendError>> {
        Box::pin(async move {
            lock(&self.record).cleared.push(utterance_generation);
            self.activity.notify_waiters();
            if let Some(spec) = lock(&self.fail_clear).clone() {
                return Err(make_error(spec, utterance_generation));
            }
            Ok(())
        })
    }

    fn cancel_utterance(
        &self,
        utterance_generation: u64,
    ) -> BoxFuture<'_, Result<(), RealtimeBackendError>> {
        Box::pin(async move {
            self.cancel_observed_live_appends.fetch_max(
                self.append_live_futures.load(Ordering::Acquire),
                Ordering::AcqRel,
            );
            lock(&self.record).cancelled.push(utterance_generation);
            self.activity.notify_waiters();
            let gate = lock(&self.cancel_gate).clone();
            if let Some(gate) = gate {
                self.cancel_entered.notify_waiters();
                gate.notified().await;
            }
            if let Some(spec) = lock(&self.fail_cancel).clone() {
                return Err(make_error(spec, utterance_generation));
            }
            Ok(())
        })
    }

    fn close(&self, reason: CloseReason) -> BoxFuture<'_, ()> {
        Box::pin(async move {
            self.close_observed_live_appends.fetch_max(
                self.append_live_futures.load(Ordering::Acquire),
                Ordering::AcqRel,
            );
            lock(&self.record).closed = Some(reason);
            self.activity.notify_waiters();
        })
    }
}

struct MockBackend {
    caps: NativeRealtimeCapabilities,
    ready: AtomicBool,
    open_gate: Option<Arc<Notify>>,
    open_gates_by_id: Mutex<HashMap<String, Arc<Notify>>>,
    open_entered: Arc<Notify>,
    open_dropped: Arc<AtomicUsize>,
    open_count: AtomicUsize,
    handles: Mutex<HashMap<String, Arc<MockHandle>>>,
    handle_notify: Notify,
    auto_final: Arc<AtomicBool>,
    block_on_auto_final: Arc<AtomicBool>,
    emit_consumed_on_append: Arc<AtomicBool>,
}

impl MockBackend {
    fn new(caps: NativeRealtimeCapabilities) -> Arc<Self> {
        Arc::new(Self {
            caps,
            ready: AtomicBool::new(true),
            open_gate: None,
            open_gates_by_id: Mutex::new(HashMap::new()),
            open_entered: Arc::new(Notify::new()),
            open_dropped: Arc::new(AtomicUsize::new(0)),
            open_count: AtomicUsize::new(0),
            handles: Mutex::new(HashMap::new()),
            handle_notify: Notify::new(),
            auto_final: Arc::new(AtomicBool::new(false)),
            block_on_auto_final: Arc::new(AtomicBool::new(false)),
            emit_consumed_on_append: Arc::new(AtomicBool::new(false)),
        })
    }

    fn with_open_gate(caps: NativeRealtimeCapabilities, gate: Arc<Notify>) -> Arc<Self> {
        Arc::new(Self {
            open_gate: Some(gate),
            ..Arc::try_unwrap(Self::new(caps)).ok().expect("unique")
        })
    }

    async fn wait_handle(&self, session_id: &str) -> Arc<MockHandle> {
        loop {
            let notified = self.handle_notify.notified();
            if let Some(handle) = lock(&self.handles).get(session_id).cloned() {
                return handle;
            }
            notified.await;
        }
    }
}

struct DropCounter(Arc<AtomicUsize>);
impl Drop for DropCounter {
    fn drop(&mut self) {
        self.0.fetch_add(1, Ordering::AcqRel);
    }
}

impl RealtimeSessionBackend for MockBackend {
    fn capabilities(&self) -> NativeRealtimeCapabilities {
        self.caps.clone()
    }

    fn is_ready(&self) -> bool {
        self.ready.load(Ordering::Acquire)
    }

    fn open_session(
        &self,
        request: RealtimeOpenRequest,
        events: mpsc::Sender<RealtimeBackendEvent>,
    ) -> BoxFuture<'_, Result<Arc<dyn RealtimeSessionHandle>, RealtimeBackendError>> {
        Box::pin(async move {
            let _drop_counter = DropCounter(Arc::clone(&self.open_dropped));
            self.open_count.fetch_add(1, Ordering::AcqRel);
            self.open_entered.notify_waiters();
            if let Some(gate) = &self.open_gate {
                gate.notified().await;
            }
            let id_gate = lock(&self.open_gates_by_id)
                .get(&request.session_id)
                .cloned();
            if let Some(gate) = id_gate {
                gate.notified().await;
            }
            let handle = Arc::new(MockHandle {
                events: Mutex::new(Some(events)),
                audio_credits: request.audio_credits,
                record: Arc::new(Mutex::new(SessionRecord::default())),
                activity: Arc::new(Notify::new()),
                auto_final: Arc::clone(&self.auto_final),
                block_on_auto_final: Arc::clone(&self.block_on_auto_final),
                emit_consumed_on_append: Arc::clone(&self.emit_consumed_on_append),
                append_gate: Arc::new(Mutex::new(None)),
                append_gates_by_gen: Arc::new(Mutex::new(HashMap::new())),
                append_entered: Arc::new(Notify::new()),
                append_live_futures: Arc::new(AtomicUsize::new(0)),
                cancel_observed_live_appends: Arc::new(AtomicUsize::new(0)),
                close_observed_live_appends: Arc::new(AtomicUsize::new(0)),
                commit_gate: Arc::new(Mutex::new(None)),
                commit_entered: Arc::new(Notify::new()),
                cancel_gate: Arc::new(Mutex::new(None)),
                cancel_entered: Arc::new(Notify::new()),
                fail_clear: Arc::new(Mutex::new(None)),
                fail_cancel: Arc::new(Mutex::new(None)),
                offload: request.offload,
            });
            lock(&self.handles).insert(request.session_id, Arc::clone(&handle));
            self.handle_notify.notify_waiters();
            Ok(handle as Arc<dyn RealtimeSessionHandle>)
        })
    }
}

struct MpscInbound(mpsc::Receiver<Result<ClientFrame, Status>>);

impl Stream for MpscInbound {
    type Item = Result<ClientFrame, Status>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        self.0.poll_recv(cx)
    }
}

struct LocalSession {
    tx: Option<mpsc::Sender<Result<ClientFrame, Status>>>,
    rx: RealtimeSessionStream,
    next_send_seq: u64,
    expected_recv_seq: u64,
}

impl LocalSession {
    fn start(driver: &RealtimeDriver) -> Self {
        Self::start_at(driver, 1)
    }

    fn start_at(driver: &RealtimeDriver, initial_gen: u64) -> Self {
        let (tx, in_rx) = mpsc::channel(64);
        let rx = if initial_gen == 1 {
            driver.start_session_stream(MpscInbound(in_rx), None)
        } else {
            driver.start_session_stream_at_gen(MpscInbound(in_rx), initial_gen)
        };
        Self {
            tx: Some(tx),
            rx,
            next_send_seq: 1,
            expected_recv_seq: 1,
        }
    }

    async fn send_payload(&mut self, payload: client_frame::Payload) {
        let seq = self.next_send_seq;
        self.next_send_seq += 1;
        self.send_raw(Ok(ClientFrame {
            seq,
            payload: Some(payload),
        }))
        .await;
    }

    async fn send_raw(&self, item: Result<ClientFrame, Status>) {
        self.tx
            .as_ref()
            .expect("sender open")
            .send(item)
            .await
            .expect("send inbound");
    }

    fn half_close(&mut self) {
        self.tx.take();
    }

    async fn recv_frame(&mut self) -> Option<ServerFrame> {
        let item = self.rx.next().await?;
        let frame = item.expect("expected Ok(ServerFrame)");
        assert_eq!(
            frame.seq, self.expected_recv_seq,
            "server seq must be strictly consecutive"
        );
        self.expected_recv_seq += 1;
        Some(frame)
    }

    async fn recv_raw(&mut self) -> Option<Result<ServerFrame, Status>> {
        self.rx.next().await
    }

    async fn open(&mut self, session_id: &str) -> smg_grpc_client::realtime_proto::OpenAck {
        self.send_payload(client_frame::Payload::Open(open_msg(session_id)))
            .await;
        match self.recv_frame().await.expect("open frame").payload {
            Some(server_frame::Payload::OpenAck(ack)) => ack,
            other => panic!("expected OpenAck, got {other:?}"),
        }
    }
}

struct DriverHarness {
    driver: RealtimeDriver,
    backend: Arc<MockBackend>,
    registry: Arc<RequestRegistry>,
    metrics: Arc<ServicerMetrics>,
    ready: Arc<AtomicBool>,
}

impl DriverHarness {
    fn new(backend: Arc<MockBackend>, config: RealtimeDriverConfig) -> Self {
        let caps = backend.capabilities();
        let registry = Arc::new(RequestRegistry::default());
        let metrics = ServicerMetrics::new(
            &Identity {
                model: caps.model_id,
                wire: "vllm",
                ranks: 1,
                max_model_len: 1024,
                matches_string_stops: false,
                processes_media: false,
                reports_cache_hits: false,
                serves_realtime: true,
            },
            true,
        )
        .expect("metrics");
        let ready = Arc::new(AtomicBool::new(true));
        let ready_flag = Arc::clone(&ready);
        let driver = RealtimeDriver::with_parts(
            Arc::clone(&backend) as Arc<dyn RealtimeSessionBackend>,
            config,
            Arc::clone(&registry),
            Arc::clone(&metrics),
            LoadSignal::default(),
            Arc::new(move || ready_flag.load(Ordering::Acquire)),
        )
        .expect("driver");
        Self {
            driver,
            backend,
            registry,
            metrics,
            ready,
        }
    }
}

async fn wait_until(mut predicate: impl FnMut() -> bool) {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    while !predicate() {
        assert!(
            tokio::time::Instant::now() < deadline,
            "condition did not become true within 5s"
        );
        tokio::task::yield_now().await;
        tokio::time::sleep(Duration::from_millis(2)).await;
    }
}

async fn wait_zero(accounting: &RealtimeAccounting) {
    wait_until(|| accounting.snapshot().is_zero()).await;
}

fn find_load_value(batch: &common::KvEventBatch, name: &str) -> Option<f64> {
    batch
        .load
        .as_ref()?
        .values
        .iter()
        .find(|v| v.name == name)
        .map(|v| v.value)
}

#[test]
fn config_and_capability_validation_rejects_zero_and_invalid_bounds() {
    let backend = MockBackend::new(default_caps(2));
    assert!(RealtimeDriver::new(
        Arc::clone(&backend) as Arc<dyn RealtimeSessionBackend>,
        RealtimeDriverConfig {
            outbound_capacity: 0,
            ..Default::default()
        },
    )
    .is_err());
    assert!(RealtimeDriver::new(
        Arc::clone(&backend) as Arc<dyn RealtimeSessionBackend>,
        RealtimeDriverConfig {
            outbound_control_capacity: 1,
            ..Default::default()
        },
    )
    .is_err());
    assert!(RealtimeDriver::new(
        Arc::clone(&backend) as Arc<dyn RealtimeSessionBackend>,
        RealtimeDriverConfig {
            backend_event_capacity: 0,
            ..Default::default()
        },
    )
    .is_err());
    assert!(RealtimeDriver::new(
        Arc::clone(&backend) as Arc<dyn RealtimeSessionBackend>,
        RealtimeDriverConfig {
            max_pending_commits: 0,
            ..Default::default()
        },
    )
    .is_err());
    assert!(RealtimeDriver::new(
        Arc::clone(&backend) as Arc<dyn RealtimeSessionBackend>,
        RealtimeDriverConfig {
            max_aggregate_buffered_bytes: Some(0),
            ..Default::default()
        },
    )
    .is_err());
    assert!(RealtimeDriver::new(
        backend,
        RealtimeDriverConfig {
            backend_io_timeout: Duration::ZERO,
            ..Default::default()
        },
    )
    .is_err());

    let mut bad_caps = default_caps(1);
    bad_caps.max_sessions = 0;
    assert!(
        RealtimeDriver::new(MockBackend::new(bad_caps), RealtimeDriverConfig::default()).is_err()
    );

    let dir = tempfile::tempdir().expect("tempdir");
    let hs = handshake_address(dir.path());
    let encode_res = TokenSpeedServicerServer::start_with_realtime(
        TokenSpeedServicerConfig {
            servicer: servicer_config(dir.path(), &hs),
            model: TokenSpeedModelInfo {
                model_path: MODEL.to_string(),
                server_args_json: r#"{"disaggregation_mode":"encode","encode_bootstrap_host":"127.0.0.1","disaggregation_bootstrap_port":8998}"#.to_string(),
                ..Default::default()
            },
        },
        None,
        RealtimeMount::new(MockBackend::new(default_caps(1))),
    );
    assert!(
        encode_res.is_err(),
        "encode role must reject realtime mount"
    );
}

#[tokio::test]
async fn unsupported_default_remains_intact_on_all_four_servicers() {
    let dir = tempfile::tempdir().expect("tempdir");
    let cfg = |name: &str| {
        ServicerConfig::new(
            "127.0.0.1:0",
            format!("ipc://{}", dir.path().join(name).display()),
            format!("ipc://{}", dir.path().join(format!("{name}.hs")).display()),
        )
    };
    let vllm = VllmServicerServer::start(VllmServicerConfig {
        servicer: cfg("vllm"),
        model: VllmModelInfo {
            model_path: MODEL.to_string(),
            ..Default::default()
        },
        parallel_config: BTreeMap::new(),
        media_processor: None,
    })
    .expect("vllm");
    let sglang = SglangServicerServer::start(SglangServicerConfig {
        servicer: cfg("sglang"),
        model: SglangModelInfo {
            model_path: MODEL.to_string(),
            ..Default::default()
        },
        encode_dispatcher: None,
        media_processor: None,
    })
    .expect("sglang");
    let trtllm = TrtllmServicerServer::start(TrtllmServicerConfig {
        servicer: cfg("trtllm"),
        model: TrtllmModelInfo {
            model_path: MODEL.to_string(),
            ..Default::default()
        },
    })
    .expect("trtllm");
    let tokenspeed = TokenSpeedServicerServer::start(TokenSpeedServicerConfig {
        servicer: cfg("tokenspeed"),
        model: TokenSpeedModelInfo {
            model_path: MODEL.to_string(),
            ..Default::default()
        },
    })
    .expect("tokenspeed");
    assert!(vllm.realtime_accounting().is_none());
    assert!(sglang.realtime_accounting().is_none());
    assert!(trtllm.realtime_accounting().is_none());
    assert!(tokenspeed.realtime_accounting().is_none());

    for (engine, addr) in [
        ("vllm", vllm.address()),
        ("sglang", sglang.address()),
        ("trtllm", trtllm.address()),
        ("tokenspeed", tokenspeed.address()),
    ] {
        let client = RealtimeClient::connect(&format!("grpc://{addr}"))
            .bounded()
            .await
            .expect("connect");
        let caps = client.get_capabilities().bounded().await.expect("caps");
        assert!(!caps.supported, "{engine}");
        assert_eq!(caps.engine, engine);
        let status = client.open_raw_session(2).bounded().await.unwrap_err();
        assert_eq!(status.code(), Code::Unimplemented, "{engine}");
    }
    let _ = vllm.stop(Duration::from_secs(2));
    let _ = sglang.stop(Duration::from_secs(2));
    let _ = trtllm.stop(Duration::from_secs(2));
    let _ = tokenspeed.stop(Duration::from_secs(2));
}

#[tokio::test]
async fn open_ack_populates_all_negotiated_fields_and_defaults_dp_rank_to_zero_when_empty() {
    let mut caps = default_caps(3);
    caps.available_dp_ranks.clear();
    let harness = DriverHarness::new(
        MockBackend::new(caps.clone()),
        RealtimeDriverConfig::default(),
    );

    let mut session = LocalSession::start(&harness.driver);
    let ack = session.open("sess-ack-1").bounded().await;
    assert_eq!(ack.session_id, "sess-ack-1");
    assert_eq!(ack.protocol_version, PROTOCOL_VERSION);
    assert_eq!(ack.model_id, MODEL);
    assert_eq!(ack.model_revision, "rev-test");
    assert_eq!(ack.engine, "vllm");
    assert_eq!(ack.dp_rank, 0, "empty available_dp_ranks defaults to [0]");
    assert_eq!(ack.accepted_input_format, Some(proto_pcm16k()));
    assert_eq!(ack.initial_generation, 1);
    let limits = ack.limits.expect("limits populated");
    assert_eq!(limits.max_frame_bytes, caps.limits.max_frame_bytes);
    assert_eq!(
        limits.max_audio_chunk_bytes,
        caps.limits.max_audio_chunk_bytes
    );
    assert_eq!(limits.max_buffered_bytes, caps.limits.max_buffered_bytes);
    assert_eq!(
        limits.max_buffered_audio_ms,
        caps.limits.max_buffered_audio_ms
    );
    assert_eq!(ack.active_sessions, 1);
    assert_eq!(ack.max_sessions, 3);
    assert_eq!(
        (harness.registry.active(), harness.registry.len()),
        (0, 0),
        "idle open realtime session must not inflate unary request counts"
    );
    drop(session);
    wait_zero(harness.driver.accounting()).await;

    let mut bad_rank = LocalSession::start(&harness.driver);
    let mut req = open_msg("sess-bad-rank");
    req.dp_rank = Some(1);
    bad_rank
        .send_payload(client_frame::Payload::Open(req))
        .await;
    let err = match bad_rank.recv_frame().bounded().await.unwrap().payload {
        Some(server_frame::Payload::Error(e)) => e,
        other => panic!("expected Error, got {other:?}"),
    };
    assert_eq!(err.code, ErrorCode::RankUnavailable as i32);
    assert!(!err.retryable);
    wait_zero(harness.driver.accounting()).await;
}

#[tokio::test]
async fn atomic_last_slot_race_admits_exactly_one_and_returns_to_zero() {
    let harness = DriverHarness::new(
        MockBackend::new(default_caps(1)),
        RealtimeDriverConfig::default(),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind");
    let addr = listener.local_addr().expect("addr");
    let driver = harness.driver.clone();
    #[expect(clippy::disallowed_methods, reason = "aborted at the end of the test")]
    let server = tokio::spawn(
        tonic::transport::Server::builder()
            .add_service(driver.into_server())
            .serve_with_incoming(tokio_stream::wrappers::TcpListenerStream::new(listener)),
    );

    let contenders = 24usize;
    let barrier = Arc::new(tokio::sync::Barrier::new(contenders));
    let mut tasks = Vec::with_capacity(contenders);
    for idx in 0..contenders {
        let barrier = Arc::clone(&barrier);
        let endpoint = format!("grpc://{addr}");
        #[expect(
            clippy::disallowed_methods,
            reason = "all contender tasks are awaited below"
        )]
        tasks.push(tokio::spawn(async move {
            let client = RealtimeClient::connect(&endpoint).await.expect("connect");
            barrier.wait().await;
            client
                .open_session(open_msg(&format!("race-{idx}")), 4)
                .await
                .expect("rpc ok")
        }));
    }

    let mut winner = None;
    let mut rejected = 0usize;
    for task in tasks {
        match task.bounded().await.expect("join") {
            OpenOutcome::Opened { ack, session } => {
                assert_eq!(ack.active_sessions, 1);
                assert_eq!(ack.max_sessions, 1);
                assert!(
                    winner.is_none(),
                    "at most one contender may win the sole slot"
                );
                winner = Some(session);
            }
            OpenOutcome::Rejected(err) => {
                assert_eq!(err.code, ErrorCode::CapacityExhausted as i32);
                assert!(err.fatal);
                assert!(err.retryable);
                assert!(err.retry_after_ms.is_some());
                rejected += 1;
            }
            OpenOutcome::Closed(closed) => panic!("unexpected close: {closed:?}"),
        }
    }
    assert_eq!(rejected, contenders - 1);
    assert!(winner.is_some());
    assert_eq!(harness.backend.open_count.load(Ordering::Acquire), 1);
    assert_eq!(harness.driver.accounting().snapshot().open_slots, 1);

    let mut session = winner.expect("winner");
    session
        .sender
        .close(CloseReason::ClientRequested, "done")
        .bounded()
        .await
        .expect("close");
    let _ = session.receiver.next_frame().bounded().await;
    drop(session);
    wait_zero(harness.driver.accounting()).await;

    let client = RealtimeClient::connect(&format!("grpc://{addr}"))
        .bounded()
        .await
        .expect("connect");
    let reopen = client
        .open_session(open_msg("after-release"), 4)
        .bounded()
        .await
        .expect("reopen");
    assert!(matches!(reopen, OpenOutcome::Opened { .. }));
    drop(reopen);
    wait_zero(harness.driver.accounting()).await;
    server.abort();
}

#[tokio::test]
async fn peer_drop_during_open_before_and_after_open_ack_releases_slot_and_pending() {
    let gate = Arc::new(Notify::new());
    let backend = MockBackend::with_open_gate(default_caps(1), Arc::clone(&gate));
    let harness = DriverHarness::new(backend, RealtimeDriverConfig::default());

    // Case A: drop before sending OpenSession.
    let pre = LocalSession::start(&harness.driver);
    wait_until(|| harness.driver.accounting().snapshot().pending_opens == 1).await;
    drop(pre);
    wait_zero(harness.driver.accounting()).await;

    // Case B: drop while backend.open_session is blocked (before OpenAck).
    let during = LocalSession::start(&harness.driver);
    let entered = harness.backend.open_entered.notified();
    during
        .send_raw(Ok(ClientFrame {
            seq: 1,
            payload: Some(client_frame::Payload::Open(open_msg("sess-drop"))),
        }))
        .await;
    entered.bounded().await;
    let snap = harness.driver.accounting().snapshot();
    assert_eq!((snap.pending_opens, snap.open_slots), (1, 1));
    drop(during);
    wait_zero(harness.driver.accounting()).await;
    assert_eq!(harness.backend.open_dropped.load(Ordering::Acquire), 1);

    // Case C: same session_id succeeds once previous attempt released, then drop after OpenAck
    // with an in-flight committed utterance.
    let after_backend = MockBackend::new(default_caps(1));
    let after_harness = DriverHarness::new(after_backend, RealtimeDriverConfig::default());
    let mut after = LocalSession::start(&after_harness.driver);
    after.open("sess-drop").bounded().await;
    let handle = after_harness
        .backend
        .wait_handle("sess-drop")
        .bounded()
        .await;
    after
        .send_payload(client_frame::Payload::Append(AudioAppend {
            utterance_generation: 1,
            pcm: Bytes::from(vec![0u8; PCM_16K_20MS_BYTES]),
            sample_offset: 0,
        }))
        .await;
    after
        .send_payload(client_frame::Payload::Commit(CommitUtterance {
            utterance_generation: 1,
            item_id: "i1".to_string(),
            total_samples: PCM_16K_20MS_SAMPLES,
        }))
        .await;
    let _committed = after.recv_frame().bounded().await.unwrap();
    let snap = after_harness.driver.accounting().snapshot();
    assert_eq!(
        (
            snap.open_slots,
            snap.pending_opens,
            snap.processing_utterances,
            snap.backlog_ms,
            snap.buffered_bytes
        ),
        (1, 0, 1, 20, PCM_16K_20MS_BYTES as u64)
    );
    drop(after);
    wait_zero(after_harness.driver.accounting()).await;
    let (_, _, _, cancelled, closed) = handle.snapshot();
    assert_eq!(cancelled, vec![1]);
    assert_eq!(closed, Some(CloseReason::Cancelled));
}

#[tokio::test]
async fn open_rejects_incompatible_inputs_duplicates_warmup_not_ready_and_drain() {
    let harness = DriverHarness::new(
        MockBackend::new(default_caps(4)),
        RealtimeDriverConfig::default(),
    );

    let expect_reject =
        |driver: &RealtimeDriver, req: OpenSession, code: ErrorCode, retryable: bool| {
            let driver = driver.clone();
            async move {
                let mut s = LocalSession::start(&driver);
                s.send_payload(client_frame::Payload::Open(req)).await;
                let err = match s.recv_frame().bounded().await.unwrap().payload {
                    Some(server_frame::Payload::Error(e)) => e,
                    other => panic!("expected Error({code:?}), got {other:?}"),
                };
                assert_eq!(err.code, code as i32, "unexpected error: {err:?}");
                assert!(err.fatal);
                assert_eq!(err.retryable, retryable, "{code:?}");
                assert_eq!(err.retry_after_ms.is_some(), retryable, "{code:?}");
                let closed = s.recv_frame().bounded().await.unwrap().payload;
                assert!(matches!(closed, Some(server_frame::Payload::Closed(_))));
                assert!(s.recv_frame().bounded().await.is_none());
            }
        };

    expect_reject(
        &harness.driver,
        open_msg(""),
        ErrorCode::InvalidFrame,
        false,
    )
    .await;
    expect_reject(
        &harness.driver,
        open_msg("bad id"),
        ErrorCode::InvalidFrame,
        false,
    )
    .await;

    let mut bad_ver = open_msg("v");
    bad_ver.protocol_version = 99;
    expect_reject(
        &harness.driver,
        bad_ver,
        ErrorCode::UnsupportedVersion,
        false,
    )
    .await;

    let mut bad_model = open_msg("m");
    bad_model.model_id = "other".to_string();
    expect_reject(
        &harness.driver,
        bad_model,
        ErrorCode::UnsupportedModel,
        false,
    )
    .await;

    let mut bad_op = open_msg("op");
    bad_op.operation = ProtoOperation::Unspecified as i32;
    expect_reject(
        &harness.driver,
        bad_op,
        ErrorCode::UnsupportedOperation,
        false,
    )
    .await;

    let mut bad_td = open_msg("td");
    bad_td.turn_detection = TurnDetectionMode::Unspecified as i32;
    expect_reject(
        &harness.driver,
        bad_td,
        ErrorCode::UnsupportedOperation,
        false,
    )
    .await;

    let mut missing_fmt = open_msg("mf");
    missing_fmt.input_format = None;
    expect_reject(
        &harness.driver,
        missing_fmt,
        ErrorCode::UnsupportedAudioFormat,
        false,
    )
    .await;

    let mut bad_fmt = open_msg("bf");
    bad_fmt.input_format = Some(ProtoAudioFormat {
        encoding: AudioEncoding::PcmS16le as i32,
        sample_rate_hz: 48_000,
        channels: 1,
    });
    expect_reject(
        &harness.driver,
        bad_fmt,
        ErrorCode::UnsupportedAudioFormat,
        false,
    )
    .await;

    let mut bad_rank = open_msg("rk");
    bad_rank.dp_rank = Some(2);
    expect_reject(&harness.driver, bad_rank, ErrorCode::RankUnavailable, false).await;

    // Non-Open first frame.
    let mut not_open = LocalSession::start(&harness.driver);
    not_open
        .send_payload(client_frame::Payload::Clear(ClearUtterance {
            utterance_generation: 1,
        }))
        .await;
    assert!(matches!(
        not_open.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Error(e)) if e.code == ErrorCode::NotOpen as i32 && !e.retryable
    ));
    drop(not_open);

    // Duplicate session_id across streams and duplicate OpenSession on the same stream.
    let mut live = LocalSession::start(&harness.driver);
    live.open("dup-id").bounded().await;
    expect_reject(
        &harness.driver,
        open_msg("dup-id"),
        ErrorCode::DuplicateOpen,
        false,
    )
    .await;
    live.send_payload(client_frame::Payload::Open(open_msg("dup-id-2")))
        .await;
    assert!(matches!(
        live.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Error(e)) if e.code == ErrorCode::DuplicateOpen as i32
    ));
    drop(live);

    // Warm-up, not-ready (servicer and backend), drain.
    assert!(harness.driver.capabilities_response().ready);
    harness.registry.set_warming(true);
    assert!(!harness.driver.capabilities_response().ready);
    expect_reject(&harness.driver, open_msg("wu"), ErrorCode::WarmingUp, true).await;
    harness.registry.set_warming(false);
    assert!(harness.driver.capabilities_response().ready);

    harness.ready.store(false, Ordering::Release);
    assert!(!harness.driver.capabilities_response().ready);
    expect_reject(&harness.driver, open_msg("nr1"), ErrorCode::NotReady, true).await;
    harness.ready.store(true, Ordering::Release);
    assert!(harness.driver.capabilities_response().ready);

    harness.backend.ready.store(false, Ordering::Release);
    assert!(!harness.driver.capabilities_response().ready);
    expect_reject(&harness.driver, open_msg("nr2"), ErrorCode::NotReady, true).await;
    harness.backend.ready.store(true, Ordering::Release);
    assert!(harness.driver.capabilities_response().ready);

    harness.registry.set_accepting(false);
    assert!(!harness.driver.capabilities_response().ready);
    expect_reject(&harness.driver, open_msg("dr"), ErrorCode::Draining, true).await;
    harness.registry.set_accepting(true);
    assert!(harness.driver.capabilities_response().ready);

    wait_zero(harness.driver.accounting()).await;
}

#[tokio::test]
async fn sequence_numbers_and_frame_size_and_generation_overflow_are_enforced() {
    let mut caps = default_caps(2);
    caps.limits.max_frame_bytes = 256;
    caps.limits.max_audio_chunk_bytes = 256;
    let harness = DriverHarness::new(MockBackend::new(caps), RealtimeDriverConfig::default());

    for bad_seq in [0u64, 2] {
        let mut s = LocalSession::start(&harness.driver);
        s.send_raw(Ok(ClientFrame {
            seq: bad_seq,
            payload: Some(client_frame::Payload::Open(open_msg("seq"))),
        }))
        .await;
        assert!(matches!(
            s.recv_frame().bounded().await.unwrap().payload,
            Some(server_frame::Payload::Error(e)) if e.code == ErrorCode::ProtocolViolation as i32
        ));
    }

    // Oversized frame encoded_len() > max_frame_bytes.
    let mut s = LocalSession::start(&harness.driver);
    s.open("big-frame").bounded().await;
    let big = ClientFrame {
        seq: 2,
        payload: Some(client_frame::Payload::Append(AudioAppend {
            utterance_generation: 1,
            pcm: Bytes::from(vec![0u8; 256]), // Plus protobuf framing > 256 bytes.
            sample_offset: 0,
        })),
    };
    assert!(big.encoded_len() > 256);
    s.send_raw(Ok(big)).await;
    assert!(matches!(
        s.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Error(e)) if e.code == ErrorCode::FrameTooLarge as i32
    ));
    drop(s);

    // Generation overflow via checked_add(1) on Commit, Clear, and Cancel.
    for op in ["commit", "clear", "cancel"] {
        let mut s = LocalSession::start_at(&harness.driver, u64::MAX);
        let ack = s.open(&format!("ovf-{op}")).bounded().await;
        assert_eq!(ack.initial_generation, u64::MAX);
        if op == "commit" {
            s.send_payload(client_frame::Payload::Append(AudioAppend {
                utterance_generation: u64::MAX,
                pcm: Bytes::from(vec![0u8; 32]),
                sample_offset: 0,
            }))
            .await;
            s.send_payload(client_frame::Payload::Commit(CommitUtterance {
                utterance_generation: u64::MAX,
                item_id: "i".to_string(),
                total_samples: 16,
            }))
            .await;
        } else if op == "clear" {
            s.send_payload(client_frame::Payload::Clear(ClearUtterance {
                utterance_generation: u64::MAX,
            }))
            .await;
        } else {
            s.send_payload(client_frame::Payload::Cancel(CancelUtterance {
                utterance_generation: u64::MAX,
                reason: "stop".to_string(),
            }))
            .await;
        }
        assert!(matches!(
            s.recv_frame().bounded().await.unwrap().payload,
            Some(server_frame::Payload::Error(e)) if e.code == ErrorCode::ProtocolViolation as i32 && e.fatal
        ));
    }
    wait_zero(harness.driver.accounting()).await;
}

#[tokio::test]
async fn multi_utterance_session_filters_provisional_and_tracks_audio_consumed() {
    let harness = DriverHarness::new(
        MockBackend::new(default_caps(1)),
        RealtimeDriverConfig::default(),
    );
    let mut s = LocalSession::start(&harness.driver);
    s.open("multi").bounded().await;
    let handle = harness.backend.wait_handle("multi").bounded().await;

    // Empty commit is non-fatal and keeps generation 1.
    s.send_payload(client_frame::Payload::Commit(CommitUtterance {
        utterance_generation: 1,
        item_id: "empty".to_string(),
        total_samples: 0,
    }))
    .await;
    assert!(matches!(
        s.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Error(e)) if e.code == ErrorCode::EmptyCommit as i32 && !e.fatal
    ));

    // Utterance 1: two 20 ms chunks, AudioConsumed releases the first, pre-commit provisional is
    // filtered, stable partial gets partial_seq = 1, post-commit stable gets partial_seq = 2.
    s.send_payload(client_frame::Payload::Append(AudioAppend {
        utterance_generation: 1,
        pcm: Bytes::from(vec![0u8; PCM_16K_20MS_BYTES]),
        sample_offset: 0,
    }))
    .await;
    s.send_payload(client_frame::Payload::Append(AudioAppend {
        utterance_generation: 1,
        pcm: Bytes::from(vec![0u8; PCM_16K_20MS_BYTES]),
        sample_offset: PCM_16K_20MS_SAMPLES,
    }))
    .await;
    wait_until(|| harness.driver.accounting().snapshot().backlog_ms == 40).await;
    handle
        .emit(RealtimeBackendEvent::AudioConsumed {
            utterance_generation: 1,
            bytes: PCM_16K_20MS_BYTES as u64,
            audio_ms: 20,
        })
        .await;
    wait_until(|| harness.driver.accounting().snapshot().backlog_ms == 20).await;

    handle
        .emit(RealtimeBackendEvent::Partial(RealtimePartialEvent {
            utterance_generation: 1,
            kind: PartialKind::ProvisionalDelta,
            text: "hidden".to_string(),
            engine_request_id: "e1".to_string(),
            submission_ordinal: 1,
            audio_end_ms: 20,
            token_count: 1,
        }))
        .await;
    handle
        .emit(RealtimeBackendEvent::Partial(RealtimePartialEvent {
            utterance_generation: 1,
            kind: PartialKind::StableDelta,
            text: "hel".to_string(),
            engine_request_id: "e1".to_string(),
            submission_ordinal: 1,
            audio_end_ms: 20,
            token_count: 1,
        }))
        .await;
    let p1 = match s.recv_frame().bounded().await.unwrap().payload {
        Some(server_frame::Payload::Partial(p)) => p,
        other => panic!("expected Partial, got {other:?}"),
    };
    assert_eq!((p1.partial_seq, p1.text.as_str()), (1, "hel"));

    s.send_payload(client_frame::Payload::Commit(CommitUtterance {
        utterance_generation: 1,
        item_id: "item-1".to_string(),
        total_samples: PCM_16K_20MS_SAMPLES * 2,
    }))
    .await;
    assert!(matches!(
        s.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Committed(c)) if c.utterance_generation == 1 && c.audio_duration_ms == 40
    ));
    handle
        .emit(RealtimeBackendEvent::Partial(RealtimePartialEvent {
            utterance_generation: 1,
            kind: PartialKind::StableDelta,
            text: "lo".to_string(),
            engine_request_id: "e1".to_string(),
            submission_ordinal: 2,
            audio_end_ms: 40,
            token_count: 1,
        }))
        .await;
    handle
        .emit(RealtimeBackendEvent::Final(RealtimeFinalEvent {
            utterance_generation: 1,
            item_id: String::new(), // Echoed by driver from CommitUtterance.
            text: "hello".to_string(),
            engine_request_id: "e1".to_string(),
            submission_ordinal: 2,
            usage: TranscriptUsage::default(),
            detected_language: Some("en".to_string()),
        }))
        .await;
    let p2 = match s.recv_frame().bounded().await.unwrap().payload {
        Some(server_frame::Payload::Partial(p)) => p,
        other => panic!("expected Partial, got {other:?}"),
    };
    assert_eq!((p2.partial_seq, p2.text.as_str()), (2, "lo"));
    let f1 = match s.recv_frame().bounded().await.unwrap().payload {
        Some(server_frame::Payload::Final(f)) => f,
        other => panic!("expected Final, got {other:?}"),
    };
    assert_eq!(f1.item_id, "item-1");
    assert_eq!(f1.usage.unwrap().input_audio_ms, 40);

    // Utterance 2 on the same session.
    harness.backend.auto_final.store(true, Ordering::Release);
    s.send_payload(client_frame::Payload::Append(AudioAppend {
        utterance_generation: 2,
        pcm: Bytes::from(vec![0u8; PCM_16K_20MS_BYTES]),
        sample_offset: 0,
    }))
    .await;
    s.send_payload(client_frame::Payload::Commit(CommitUtterance {
        utterance_generation: 2,
        item_id: "item-2".to_string(),
        total_samples: PCM_16K_20MS_SAMPLES,
    }))
    .await;
    let _ = s.recv_frame().bounded().await.unwrap();
    let f2 = match s.recv_frame().bounded().await.unwrap().payload {
        Some(server_frame::Payload::Final(f)) => f,
        other => panic!("expected Final, got {other:?}"),
    };
    assert_eq!((f2.utterance_generation, f2.text.as_str()), (2, "gen-2"));

    s.send_payload(client_frame::Payload::Close(CloseSession {
        reason: CloseReason::ClientRequested as i32,
        message: "bye".to_string(),
    }))
    .await;
    assert!(matches!(
        s.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Closed(c))
            if c.reason == CloseReason::ClientRequested as i32 && c.last_completed_generation == Some(2)
    ));
    wait_zero(harness.driver.accounting()).await;
}

#[tokio::test]
async fn clear_and_cancel_fence_stale_events_and_preserve_next_gen_audio() {
    let harness = DriverHarness::new(
        MockBackend::new(default_caps(1)),
        RealtimeDriverConfig::default(),
    );
    let mut s = LocalSession::start(&harness.driver);
    s.open("fence").bounded().await;
    let handle = harness.backend.wait_handle("fence").bounded().await;

    // Commit gen 1 (stays in flight) and append gen 2 audio while gen 1 runs.
    s.send_payload(client_frame::Payload::Append(AudioAppend {
        utterance_generation: 1,
        pcm: Bytes::from(vec![0u8; PCM_16K_20MS_BYTES]),
        sample_offset: 0,
    }))
    .await;
    s.send_payload(client_frame::Payload::Commit(CommitUtterance {
        utterance_generation: 1,
        item_id: "i1".to_string(),
        total_samples: PCM_16K_20MS_SAMPLES,
    }))
    .await;
    let _ = s.recv_frame().bounded().await.unwrap();

    s.send_payload(client_frame::Payload::Append(AudioAppend {
        utterance_generation: 2,
        pcm: Bytes::from(vec![1u8; PCM_16K_20MS_BYTES]),
        sample_offset: 0,
    }))
    .await;
    wait_until(|| harness.driver.accounting().snapshot().backlog_ms == 40).await;

    // Stale/future Cancel & Clear return non-fatal StaleGeneration and leave both intact.
    for (is_clear, gen) in [(false, 0u64), (false, 99), (true, 0), (true, 99)] {
        if is_clear {
            s.send_payload(client_frame::Payload::Clear(ClearUtterance {
                utterance_generation: gen,
            }))
            .await;
        } else {
            s.send_payload(client_frame::Payload::Cancel(CancelUtterance {
                utterance_generation: gen,
                reason: "noop".to_string(),
            }))
            .await;
        }
        assert!(matches!(
            s.recv_frame().bounded().await.unwrap().payload,
            Some(server_frame::Payload::Error(e))
                if e.code == ErrorCode::StaleGeneration as i32 && !e.fatal
        ));
    }
    assert_eq!(harness.driver.accounting().snapshot().backlog_ms, 40);

    // Cancel gen 1: cancels backend gen 1, preserves gen 2 audio, drops late gen 1 events.
    s.send_payload(client_frame::Payload::Cancel(CancelUtterance {
        utterance_generation: 1,
        reason: "barge-in".to_string(),
    }))
    .await;
    assert!(matches!(
        s.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Error(e))
            if e.code == ErrorCode::Cancelled as i32 && !e.fatal && e.utterance_generation == Some(1)
    ));
    let snap = harness.driver.accounting().snapshot();
    assert_eq!((snap.processing_utterances, snap.backlog_ms), (0, 20));
    handle
        .emit(RealtimeBackendEvent::Partial(RealtimePartialEvent {
            utterance_generation: 1,
            kind: PartialKind::StableDelta,
            text: "late".to_string(),
            engine_request_id: "e1".to_string(),
            submission_ordinal: 1,
            audio_end_ms: 20,
            token_count: 1,
        }))
        .await;
    handle
        .emit(RealtimeBackendEvent::Final(RealtimeFinalEvent {
            utterance_generation: 1,
            item_id: "i1".to_string(),
            text: "late-final".to_string(),
            engine_request_id: "e1".to_string(),
            submission_ordinal: 1,
            usage: TranscriptUsage::default(),
            detected_language: None,
        }))
        .await;

    // Commit preserved gen 2, then Clear(2) while in flight and verify late gen 2 Final is dropped.
    s.send_payload(client_frame::Payload::Commit(CommitUtterance {
        utterance_generation: 2,
        item_id: "i2".to_string(),
        total_samples: PCM_16K_20MS_SAMPLES,
    }))
    .await;
    assert!(matches!(
        s.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Committed(c)) if c.utterance_generation == 2
    ));
    s.send_payload(client_frame::Payload::Clear(ClearUtterance {
        utterance_generation: 2,
    }))
    .await;
    assert!(matches!(
        s.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Cleared(c))
            if c.utterance_generation == 2
                && c.next_generation == 3
                && c.discarded_samples == PCM_16K_20MS_SAMPLES
    ));
    handle
        .emit(RealtimeBackendEvent::Final(RealtimeFinalEvent {
            utterance_generation: 2,
            item_id: "i2".to_string(),
            text: "late-gen-2".to_string(),
            engine_request_id: "e2".to_string(),
            submission_ordinal: 1,
            usage: TranscriptUsage::default(),
            detected_language: None,
        }))
        .await;

    // Append gen 3, send stale Cancel(2) -> preserves gen 3 audio, which then completes.
    s.send_payload(client_frame::Payload::Append(AudioAppend {
        utterance_generation: 3,
        pcm: Bytes::from(vec![2u8; PCM_16K_20MS_BYTES]),
        sample_offset: 0,
    }))
    .await;
    s.send_payload(client_frame::Payload::Cancel(CancelUtterance {
        utterance_generation: 2,
        reason: "late-cancel".to_string(),
    }))
    .await;
    assert!(matches!(
        s.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Error(e))
            if e.code == ErrorCode::StaleGeneration as i32 && !e.fatal
    ));
    harness.backend.auto_final.store(true, Ordering::Release);
    s.send_payload(client_frame::Payload::Commit(CommitUtterance {
        utterance_generation: 3,
        item_id: "i3".to_string(),
        total_samples: PCM_16K_20MS_SAMPLES,
    }))
    .await;
    assert!(matches!(
        s.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Committed(c)) if c.utterance_generation == 3
    ));
    assert!(matches!(
        s.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Final(f)) if f.utterance_generation == 3 && f.text == "gen-3"
    ));

    let (_, _, cleared, cancelled, _) = handle.snapshot();
    assert_eq!(cleared, vec![2]);
    assert_eq!(cancelled, vec![1]);
    drop(s);
    wait_zero(harness.driver.accounting()).await;

    let body = harness.metrics.render(Snapshot {
        active: 0,
        state: Some(ServicerState::Serving),
        realtime: Some(harness.driver.accounting().snapshot()),
    });
    assert!(
        body.contains(&format!(
            "{}{{model=\"{MODEL}\",wire=\"vllm\"}} 3",
            names::REALTIME_STALE_EVENTS_DROPPED_TOTAL
        )),
        "expected 3 dropped stale events:\n{body}"
    );
}

#[tokio::test]
async fn stalled_consumer_does_not_block_cancel_close_or_disconnect() {
    let config = RealtimeDriverConfig {
        outbound_capacity: 1,
        outbound_control_capacity: 4,
        backend_event_capacity: 4,
        close_flush_timeout: Duration::from_millis(30),
        ..Default::default()
    };
    let harness = DriverHarness::new(MockBackend::new(default_caps(2)), config);

    let mut s = LocalSession::start(&harness.driver);
    s.open("stall-1").bounded().await;
    let handle = harness.backend.wait_handle("stall-1").bounded().await;
    s.send_payload(client_frame::Payload::Append(AudioAppend {
        utterance_generation: 1,
        pcm: Bytes::from(vec![0u8; PCM_16K_20MS_BYTES]),
        sample_offset: 0,
    }))
    .await;
    // Commit fills the sole outbound channel slot (capacity = 1) because we stop reading.
    s.send_payload(client_frame::Payload::Commit(CommitUtterance {
        utterance_generation: 1,
        item_id: "i1".to_string(),
        total_samples: PCM_16K_20MS_SAMPLES,
    }))
    .await;
    wait_until(|| harness.driver.accounting().snapshot().processing_utterances == 1).await;

    // Emit a partial while the consumer is stalled; driver must pause backend event reads.
    assert!(
        handle.try_emit(RealtimeBackendEvent::Partial(RealtimePartialEvent {
            utterance_generation: 1,
            kind: PartialKind::StableDelta,
            text: "queued".to_string(),
            engine_request_id: "e1".to_string(),
            submission_ordinal: 1,
            audio_end_ms: 20,
            token_count: 1,
        })),
        "backend channel has room"
    );

    // Cancel must reach the backend immediately without draining the stalled receiver.
    s.send_payload(client_frame::Payload::Cancel(CancelUtterance {
        utterance_generation: 1,
        reason: "abort-stalled".to_string(),
    }))
    .await;
    wait_until(|| {
        handle.snapshot().3 == vec![1]
            && harness.driver.accounting().snapshot().processing_utterances == 0
    })
    .await;

    // Now resume reading: seq stays strictly consecutive (2 = Committed, 3 = Cancelled), and the
    // queued stale partial was drained and dropped.
    assert!(matches!(
        s.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Committed(_))
    ));
    assert!(matches!(
        s.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Error(e)) if e.code == ErrorCode::Cancelled as i32
    ));

    // Fill outbound again and send Close without reading: task exits promptly within flush timeout.
    s.send_payload(client_frame::Payload::Clear(ClearUtterance {
        utterance_generation: 2,
    }))
    .await;
    tokio::time::sleep(Duration::from_millis(10)).await;
    s.send_payload(client_frame::Payload::Close(CloseSession {
        reason: CloseReason::ClientRequested as i32,
        message: "bye".to_string(),
    }))
    .await;
    wait_zero(harness.driver.accounting()).await;
    drop(s);

    // Fill outbound and drop receiver directly: task aborts and calls cancel + close.
    let mut s2 = LocalSession::start(&harness.driver);
    s2.open("stall-2").bounded().await;
    let h2 = harness.backend.wait_handle("stall-2").bounded().await;
    s2.send_payload(client_frame::Payload::Append(AudioAppend {
        utterance_generation: 1,
        pcm: Bytes::from(vec![0u8; PCM_16K_20MS_BYTES]),
        sample_offset: 0,
    }))
    .await;
    s2.send_payload(client_frame::Payload::Commit(CommitUtterance {
        utterance_generation: 1,
        item_id: "i2".to_string(),
        total_samples: PCM_16K_20MS_SAMPLES,
    }))
    .await;
    wait_until(|| harness.driver.accounting().snapshot().processing_utterances == 1).await;
    drop(s2);
    wait_zero(harness.driver.accounting()).await;
    assert_eq!(h2.snapshot().3, vec![1]);
    assert_eq!(h2.snapshot().4, Some(CloseReason::Cancelled));
}

#[tokio::test]
async fn half_close_drains_committed_discards_uncommitted_and_forwards_inbound_error() {
    let harness = DriverHarness::new(
        MockBackend::new(default_caps(2)),
        RealtimeDriverConfig::default(),
    );

    // Uncommitted audio only -> discarded without commit.
    let mut s1 = LocalSession::start(&harness.driver);
    s1.open("hc-1").bounded().await;
    let h1 = harness.backend.wait_handle("hc-1").bounded().await;
    s1.send_payload(client_frame::Payload::Append(AudioAppend {
        utterance_generation: 1,
        pcm: Bytes::from(vec![0u8; PCM_16K_20MS_BYTES]),
        sample_offset: 0,
    }))
    .await;
    s1.half_close();
    assert!(matches!(
        s1.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Closed(c))
            if c.reason == CloseReason::ClientHalfClose as i32 && c.last_completed_generation.is_none()
    ));
    assert_eq!(
        h1.snapshot().1,
        0,
        "uncommitted audio must not be committed"
    );

    // Committed gen 1 + uncommitted gen 2 -> cancels gen 2, drains gen 1 Final, then closes.
    let mut s2 = LocalSession::start(&harness.driver);
    s2.open("hc-2").bounded().await;
    let h2 = harness.backend.wait_handle("hc-2").bounded().await;
    s2.send_payload(client_frame::Payload::Append(AudioAppend {
        utterance_generation: 1,
        pcm: Bytes::from(vec![0u8; PCM_16K_20MS_BYTES]),
        sample_offset: 0,
    }))
    .await;
    s2.send_payload(client_frame::Payload::Commit(CommitUtterance {
        utterance_generation: 1,
        item_id: "i1".to_string(),
        total_samples: PCM_16K_20MS_SAMPLES,
    }))
    .await;
    let _ = s2.recv_frame().bounded().await.unwrap();
    s2.send_payload(client_frame::Payload::Append(AudioAppend {
        utterance_generation: 2,
        pcm: Bytes::from(vec![0u8; PCM_16K_20MS_BYTES]),
        sample_offset: 0,
    }))
    .await;
    s2.half_close();
    wait_until(|| h2.snapshot().3 == vec![2]).await;
    h2.emit(RealtimeBackendEvent::Final(RealtimeFinalEvent {
        utterance_generation: 1,
        item_id: "i1".to_string(),
        text: "drained".to_string(),
        engine_request_id: "e1".to_string(),
        submission_ordinal: 1,
        usage: TranscriptUsage::default(),
        detected_language: None,
    }))
    .await;
    assert!(matches!(
        s2.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Final(f)) if f.text == "drained"
    ));
    assert!(matches!(
        s2.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Closed(c))
            if c.reason == CloseReason::ClientHalfClose as i32 && c.last_completed_generation == Some(1)
    ));

    // Inbound gRPC Err(status) is forwarded rather than dropped silently.
    let mut s3 = LocalSession::start(&harness.driver);
    s3.open("err-in").bounded().await;
    let h3 = harness.backend.wait_handle("err-in").bounded().await;
    s3.send_raw(Err(Status::unavailable("transport reset")))
        .await;
    let forwarded = s3
        .recv_raw()
        .bounded()
        .await
        .expect("stream item")
        .expect_err("inbound status forwarded");
    assert_eq!(forwarded.code(), Code::Unavailable);
    assert_eq!(forwarded.message(), "transport reset");
    assert_eq!(h3.snapshot().4, Some(CloseReason::Cancelled));
    wait_zero(harness.driver.accounting()).await;
}

#[tokio::test]
async fn bounds_enforce_aggregate_memory_cap_and_exact_max_utterance_duration() {
    let mut caps = default_caps(2);
    caps.limits.max_buffered_bytes = 2_000;
    caps.limits.max_buffered_audio_ms = 5_000;
    caps.limits.max_utterance_duration_ms = 20; // Exactly 320 samples (640 bytes) at 16 kHz.
    let config = RealtimeDriverConfig {
        max_aggregate_buffered_bytes: Some(1_000),
        ..Default::default()
    };
    let harness = DriverHarness::new(MockBackend::new(caps), config);

    let mut s1 = LocalSession::start(&harness.driver);
    s1.open("b1").bounded().await;
    // Exactly 20 ms fits; 1 more sample (2 bytes) exceeds max_utterance_duration_ms even though
    // integer division rounds 321 * 1000 / 16000 down to 20.
    s1.send_payload(client_frame::Payload::Append(AudioAppend {
        utterance_generation: 1,
        pcm: Bytes::from(vec![0u8; 640]),
        sample_offset: 0,
    }))
    .await;
    wait_until(|| harness.driver.accounting().snapshot().buffered_bytes == 640).await;
    s1.send_payload(client_frame::Payload::Append(AudioAppend {
        utterance_generation: 1,
        pcm: Bytes::from(vec![0u8; 2]),
        sample_offset: 320,
    }))
    .await;
    assert!(matches!(
        s1.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Error(e)) if e.code == ErrorCode::UtteranceTooLong as i32
    ));
    drop(s1);
    wait_zero(harness.driver.accounting()).await;

    // Aggregate cap across two sessions (600 + 400 = 1000 ok; +2 fails with BufferExceeded).
    let mut a = LocalSession::start(&harness.driver);
    let mut b = LocalSession::start(&harness.driver);
    a.open("agg-a").bounded().await;
    b.open("agg-b").bounded().await;
    a.send_payload(client_frame::Payload::Append(AudioAppend {
        utterance_generation: 1,
        pcm: Bytes::from(vec![0u8; 600]),
        sample_offset: 0,
    }))
    .await;
    b.send_payload(client_frame::Payload::Append(AudioAppend {
        utterance_generation: 1,
        pcm: Bytes::from(vec![0u8; 400]),
        sample_offset: 0,
    }))
    .await;
    wait_until(|| harness.driver.accounting().snapshot().buffered_bytes == 1_000).await;
    b.send_payload(client_frame::Payload::Append(AudioAppend {
        utterance_generation: 1,
        pcm: Bytes::from(vec![0u8; 2]),
        sample_offset: 200,
    }))
    .await;
    assert!(matches!(
        b.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Error(e)) if e.code == ErrorCode::BufferExceeded as i32
    ));
    assert!(matches!(
        b.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Closed(c)) if c.reason == CloseReason::SessionLimitExceeded as i32
    ));
    drop(b);
    wait_until(|| harness.driver.accounting().snapshot().buffered_bytes == 600).await;
    drop(a);
    wait_zero(harness.driver.accounting()).await;
}

#[tokio::test(start_paused = true)]
async fn setup_timeout_and_idle_timeout_pause_during_inflight_utterance() {
    let mut caps = default_caps(2);
    caps.limits.setup_timeout_ms = 500;
    caps.limits.idle_timeout_ms = 1_000;
    let harness = DriverHarness::new(MockBackend::new(caps), RealtimeDriverConfig::default());

    let mut slow_open = LocalSession::start(&harness.driver);
    tokio::task::yield_now().await;
    assert_eq!(harness.driver.accounting().snapshot().pending_opens, 1);
    tokio::time::advance(Duration::from_millis(500)).await;
    assert!(matches!(
        slow_open.recv_frame().await.unwrap().payload,
        Some(server_frame::Payload::Closed(c)) if c.reason == CloseReason::SetupTimeout as i32
    ));
    assert!(harness.driver.accounting().snapshot().is_zero());

    let mut s = LocalSession::start(&harness.driver);
    s.open("idle-test").await;
    let handle = harness.backend.wait_handle("idle-test").await;
    s.send_payload(client_frame::Payload::Append(AudioAppend {
        utterance_generation: 1,
        pcm: Bytes::from(vec![0u8; PCM_16K_20MS_BYTES]),
        sample_offset: 0,
    }))
    .await;
    s.send_payload(client_frame::Payload::Commit(CommitUtterance {
        utterance_generation: 1,
        item_id: "i1".to_string(),
        total_samples: PCM_16K_20MS_SAMPLES,
    }))
    .await;
    let _ = s.recv_frame().await.unwrap();

    // Idle timeout must NOT fire while gen 1 is processing.
    tokio::time::advance(Duration::from_secs(5)).await;
    tokio::task::yield_now().await;
    assert_eq!(harness.driver.accounting().snapshot().open_slots, 1);

    handle
        .emit(RealtimeBackendEvent::Final(RealtimeFinalEvent {
            utterance_generation: 1,
            item_id: "i1".to_string(),
            text: "ok".to_string(),
            engine_request_id: "e1".to_string(),
            submission_ordinal: 1,
            usage: TranscriptUsage::default(),
            detected_language: None,
        }))
        .await;
    let _ = s.recv_frame().await.unwrap();

    // Advancing past idle_timeout_ms closes the now-idle session.
    tokio::time::advance(Duration::from_millis(900)).await;
    tokio::task::yield_now().await;
    assert_eq!(harness.driver.accounting().snapshot().open_slots, 1);
    tokio::time::advance(Duration::from_millis(100)).await;
    assert!(matches!(
        s.recv_frame().await.unwrap().payload,
        Some(server_frame::Payload::Closed(c)) if c.reason == CloseReason::IdleTimeout as i32
    ));
    assert!(harness.driver.accounting().snapshot().is_zero());
}

#[tokio::test]
async fn offload_runs_blocking_work_off_the_runtime_and_logs_redact_secrets() {
    let harness = DriverHarness::new(
        MockBackend::new(default_caps(1)),
        RealtimeDriverConfig {
            max_concurrent_preprocess: 1,
            ..Default::default()
        },
    );
    let mut s = LocalSession::start(&harness.driver);
    let mut open = open_msg("privacy");
    open.prompt = Some("SECRET_PROMPT_SENTINEL".to_string());
    s.send_payload(client_frame::Payload::Open(open)).await;
    let _ = s.recv_frame().bounded().await.unwrap();
    let handle = harness.backend.wait_handle("privacy").bounded().await;

    let rt_thread: ThreadId = std::thread::current().id();
    let worker_thread = handle
        .offload
        .run(move || Ok::<_, RealtimeBackendError>(std::thread::current().id()))
        .bounded()
        .await
        .expect("offload");
    assert_ne!(
        worker_thread, rt_thread,
        "preprocessing must run on a Tokio blocking thread"
    );

    let free_thread =
        run_blocking(move || Ok::<_, RealtimeBackendError>(std::thread::current().id()))
            .bounded()
            .await
            .expect("run_blocking");
    assert_ne!(free_thread, rt_thread);

    let open_req = RealtimeOpenRequest {
        session_id: "privacy".to_string(),
        protocol_version: 1,
        model_id: MODEL.to_string(),
        operation: RealtimeOperation::Transcription,
        input_format: pcm16k_format(),
        turn_detection: RealtimeTurnDetection::Manual,
        dp_rank: 0,
        language: Some("en".to_string()),
        prompt: Some("SECRET_PROMPT_SENTINEL".to_string()),
        include_provisional_partials: false,
        trace_headers: None,
        limits: RealtimeSessionLimits::default(),
        offload: handle.offload.clone(),
        audio_credits: RealtimeAudioCredits::new(8),
    };
    let chunk = RealtimeAudioChunk {
        utterance_generation: 1,
        pcm: Bytes::from_static(b"RAW_PCM_SECRET_BYTES"),
        sample_offset: 0,
        sample_count: 10,
    };
    let partial = RealtimePartialEvent {
        utterance_generation: 1,
        kind: PartialKind::StableDelta,
        text: "SECRET_PARTIAL_SENTINEL".to_string(),
        engine_request_id: "e1".to_string(),
        submission_ordinal: 1,
        audio_end_ms: 1,
        token_count: 1,
    };
    let final_ev = RealtimeFinalEvent {
        utterance_generation: 1,
        item_id: "i1".to_string(),
        text: "SECRET_FINAL_SENTINEL".to_string(),
        engine_request_id: "e1".to_string(),
        submission_ordinal: 1,
        usage: TranscriptUsage::default(),
        detected_language: Some("en".to_string()),
    };
    let debug_dump = format!("{open_req:?}\n{chunk:?}\n{partial:?}\n{final_ev:?}");
    for secret in [
        "SECRET_PROMPT_SENTINEL",
        "RAW_PCM_SECRET_BYTES",
        "SECRET_PARTIAL_SENTINEL",
        "SECRET_FINAL_SENTINEL",
    ] {
        assert!(!debug_dump.contains(secret), "Debug leaked {secret}");
    }

    let (logs, _guard) = thread_logs(tracing::Level::TRACE);
    s.send_payload(client_frame::Payload::Append(AudioAppend {
        utterance_generation: 1,
        pcm: Bytes::from_static(b"RAW_PCM_SECRET_BYTES"),
        sample_offset: 0,
    }))
    .await;
    s.send_payload(client_frame::Payload::Commit(CommitUtterance {
        utterance_generation: 1,
        item_id: "i1".to_string(),
        total_samples: 10,
    }))
    .await;
    let _ = s.recv_frame().bounded().await.unwrap();
    handle.emit(RealtimeBackendEvent::Final(final_ev)).await;
    let _ = s.recv_frame().bounded().await.unwrap();
    drop(s);
    wait_zero(harness.driver.accounting()).await;

    for secret in ["SECRET_PROMPT_SENTINEL", "SECRET_FINAL_SENTINEL", "RAW_PCM"] {
        assert!(
            logs.lines_containing(secret).is_empty(),
            "TRACE logs leaked {secret}"
        );
    }

    let scrape = harness.metrics.render(Snapshot {
        active: 0,
        state: Some(ServicerState::Serving),
        realtime: Some(harness.driver.accounting().snapshot()),
    });
    assert!(scrape.contains(&format!(
        "{}_count",
        names::REALTIME_PREPROCESS_DURATION_SECONDS
    )));
}

#[tokio::test(start_paused = true)]
async fn unary_only_load_stream_omits_realtime_values_and_realtime_stream_wakes_on_transitions() {
    struct StaticRank {
        accounting: Option<RealtimeAccounting>,
    }

    impl RankedLoads for StaticRank {
        fn rank_ids(&self, ranks: &mut Vec<i32>) {
            ranks.push(0);
        }

        fn rank_record(&self, _rank: i32) -> Option<common::EngineLoad> {
            let mut record = common::EngineLoad::default();
            if let Some(accounting) = &self.accounting {
                append_load_values(&mut record.values, &accounting.snapshot());
            }
            Some(record)
        }
    }

    let mut unary = load_records(
        Arc::new(StaticRank { accounting: None }),
        Some(LoadSignal::default()),
        Cadence::default(),
    );
    let unary_batch = unary.next().await.unwrap().unwrap();
    assert!(unary_batch.load.unwrap().values.is_empty());

    let harness = DriverHarness::new(
        MockBackend::new(default_caps(2)),
        RealtimeDriverConfig::default(),
    );
    let mut rt_stream = load_records(
        Arc::new(StaticRank {
            accounting: Some(harness.driver.accounting().clone()),
        }),
        Some(harness.driver.accounting().load_signal().clone()),
        Cadence::default(),
    );
    let initial = rt_stream.next().await.unwrap().unwrap();
    assert_eq!(find_load_value(&initial, LOAD_VALUE_OPEN_SLOTS), Some(0.0));
    assert_eq!(initial.load.as_ref().unwrap().running_requests, 0);

    tokio::time::advance(Duration::from_millis(25)).await;
    let mut s = LocalSession::start(&harness.driver);
    s.open("ls-1").await;
    let handle = harness.backend.wait_handle("ls-1").await;
    let mut latest = rt_stream.next().await.unwrap().unwrap();
    while find_load_value(&latest, LOAD_VALUE_OPEN_SLOTS) != Some(1.0)
        || find_load_value(&latest, LOAD_VALUE_PENDING_OPENS) != Some(0.0)
    {
        latest = rt_stream.next().await.unwrap().unwrap();
    }
    assert_eq!(latest.load.as_ref().unwrap().running_requests, 0);

    s.send_payload(client_frame::Payload::Append(AudioAppend {
        utterance_generation: 1,
        pcm: Bytes::from(vec![0u8; PCM_16K_20MS_BYTES]),
        sample_offset: 0,
    }))
    .await;
    s.send_payload(client_frame::Payload::Commit(CommitUtterance {
        utterance_generation: 1,
        item_id: "i1".to_string(),
        total_samples: PCM_16K_20MS_SAMPLES,
    }))
    .await;
    let _ = s.recv_frame().await.unwrap();
    loop {
        let batch = rt_stream.next().await.unwrap().unwrap();
        if find_load_value(&batch, LOAD_VALUE_PROCESSING_UTTERANCES) == Some(1.0) {
            assert_eq!(find_load_value(&batch, LOAD_VALUE_BACKLOG_MS), Some(20.0));
            break;
        }
    }

    handle
        .emit(RealtimeBackendEvent::Final(RealtimeFinalEvent {
            utterance_generation: 1,
            item_id: "i1".to_string(),
            text: "done".to_string(),
            engine_request_id: "e1".to_string(),
            submission_ordinal: 1,
            usage: TranscriptUsage::default(),
            detected_language: None,
        }))
        .await;
    let _ = s.recv_frame().await.unwrap();
    loop {
        let batch = rt_stream.next().await.unwrap().unwrap();
        if find_load_value(&batch, LOAD_VALUE_PROCESSING_UTTERANCES) == Some(0.0)
            && find_load_value(&batch, LOAD_VALUE_BACKLOG_MS) == Some(0.0)
        {
            break;
        }
    }
    drop(s);
    loop {
        let batch = rt_stream.next().await.unwrap().unwrap();
        if find_load_value(&batch, LOAD_VALUE_OPEN_SLOTS) == Some(0.0) {
            break;
        }
    }
}

#[tokio::test]
async fn vllm_servicer_reports_load_stream_without_kv_events_drains_and_stops_cleanly() {
    let dir = tempfile::tempdir().expect("tempdir");
    let hs = handshake_address(dir.path());
    let mut svc_cfg = servicer_config(dir.path(), &hs);
    svc_cfg.metrics_bind_address = Some("127.0.0.1:0".to_string());
    let backend = MockBackend::new(default_caps(2));
    backend.auto_final.store(true, Ordering::Release);
    let server = Arc::new(
        VllmServicerServer::start_with_realtime(
            VllmServicerConfig {
                servicer: svc_cfg,
                model: VllmModelInfo {
                    model_path: MODEL.to_string(),
                    served_model_name: MODEL.to_string(),
                    // KV events disabled: load_stream must still deliver realtime load updates.
                    kv_events_endpoint: String::new(),
                    ..Default::default()
                },
                parallel_config: BTreeMap::new(),
                media_processor: None,
            },
            None,
            RealtimeMount::new(Arc::clone(&backend) as Arc<dyn RealtimeSessionBackend>),
        )
        .expect("start vllm with realtime"),
    );

    let _engine = connect_to_frontend(
        &hs,
        EngineId::from_engine_index(0),
        default_ready_response(),
    )
    .bounded()
    .await
    .expect("mock engine handshake");
    wait_until(|| server.engine_ready()).await;

    let channel = grpc_channel(server.address()).await;
    let mut vllm_client = VllmEngineClient::new(channel);
    let mut load_stream = vllm_client
        .subscribe_kv_events(common::SubscribeKvEventsRequest {
            loads_only: true,
            ..Default::default()
        })
        .bounded()
        .await
        .expect("subscribe loads_only")
        .into_inner();
    let first = load_stream.message().bounded().await.unwrap().unwrap();
    assert_eq!(find_load_value(&first, LOAD_VALUE_OPEN_SLOTS), Some(0.0));

    let rt_client = RealtimeClient::connect(&format!("grpc://{}", server.address()))
        .bounded()
        .await
        .expect("rt connect");
    let OpenOutcome::Opened { mut session, ack } = rt_client
        .open_session(open_msg("svc-1"), 4)
        .bounded()
        .await
        .expect("open svc-1")
    else {
        panic!("expected Opened");
    };
    assert_eq!(ack.dp_rank, 0);
    assert_eq!(server.active_requests(), 0);
    let info = vllm_client
        .get_server_info(vllm::GetServerInfoRequest {})
        .bounded()
        .await
        .expect("server info")
        .into_inner();
    assert_eq!(
        info.active_requests, 0,
        "GetServerInfo.active_requests must exclude idle realtime sessions"
    );

    loop {
        let batch = load_stream.message().bounded().await.unwrap().unwrap();
        if find_load_value(&batch, LOAD_VALUE_OPEN_SLOTS) == Some(1.0)
            && find_load_value(&batch, LOAD_VALUE_PENDING_OPENS) == Some(0.0)
        {
            assert_eq!(batch.load.unwrap().running_requests, 0);
            break;
        }
    }

    let metrics_addr: std::net::SocketAddr = server
        .metrics_address()
        .expect("metrics addr")
        .parse()
        .expect("socket addr");
    let (status, body) = http_get(metrics_addr, "/metrics");
    assert_eq!(status, 200);
    assert!(body.contains("# HELP smg_servicer_realtime_open_slots "));
    assert!(body.contains("smg_servicer_realtime_open_slots{"));
    assert!(
        !body.contains("svc-1"),
        "metrics must not include session_id"
    );

    // Drain rejects new opens with retryable DRAINING while letting svc-1 finish an utterance.
    server.set_serving(false);
    let drained = rt_client
        .open_session(open_msg("svc-rejected"), 4)
        .bounded()
        .await
        .expect("drain rpc");
    assert!(matches!(
        drained,
        OpenOutcome::Rejected(e) if e.code == ErrorCode::Draining as i32 && e.retryable
    ));

    session
        .sender
        .append(1, Bytes::from(vec![0u8; PCM_16K_20MS_BYTES]), 0)
        .bounded()
        .await
        .expect("append");
    session
        .sender
        .commit(1, "i1", PCM_16K_20MS_SAMPLES)
        .bounded()
        .await
        .expect("commit");
    let _ = session
        .receiver
        .next_frame()
        .bounded()
        .await
        .unwrap()
        .unwrap();
    assert!(matches!(
        session.receiver.next_frame().bounded().await.unwrap().unwrap().payload,
        Some(server_frame::Payload::Final(f)) if f.text == "gen-1"
    ));

    // Also open a raw pre-open stream and verify stop() terminates both open and pending streams.
    let (_raw_tx, mut raw_rx) = rt_client
        .open_raw_session(2)
        .bounded()
        .await
        .expect("raw open");
    wait_until(|| server.realtime_accounting().unwrap().pending_opens == 1).await;

    let stop_server = Arc::clone(&server);
    let stop_task = tokio::task::spawn_blocking(move || stop_server.stop(Duration::from_secs(5)));
    let closed_open = session
        .receiver
        .next_frame()
        .bounded()
        .await
        .unwrap()
        .unwrap();
    assert!(matches!(
        closed_open.payload,
        Some(server_frame::Payload::Closed(c)) if c.reason == CloseReason::ServerShutdown as i32
    ));
    let closed_pending = raw_rx.message().bounded().await.unwrap().unwrap();
    assert!(matches!(
        closed_pending.payload,
        Some(server_frame::Payload::Closed(c)) if c.reason == CloseReason::ServerShutdown as i32
    ));
    drop((
        session,
        raw_rx,
        _raw_tx,
        load_stream,
        vllm_client,
        rt_client,
    ));
    stop_task.bounded().await.expect("join").expect("stop ok");
    assert!(server.realtime_accounting().unwrap().is_zero());
}

#[tokio::test]
async fn grpc_capabilities_ready_and_open_ack_rank_pin_pass_client_validation() {
    let mut caps = default_caps(2);
    caps.data_parallel_size = 2;
    caps.available_dp_ranks = vec![0, 1];
    let harness = DriverHarness::new(MockBackend::new(caps), RealtimeDriverConfig::default());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind");
    let addr = listener.local_addr().expect("addr");
    let driver = harness.driver.clone();
    #[expect(clippy::disallowed_methods, reason = "aborted at the end of the test")]
    let server = tokio::spawn(
        tonic::transport::Server::builder()
            .add_service(driver.into_server())
            .serve_with_incoming(tokio_stream::wrappers::TcpListenerStream::new(listener)),
    );

    let client = RealtimeClient::connect(&format!("grpc://{addr}"))
        .bounded()
        .await
        .expect("connect");
    let wire_caps = client.get_capabilities().bounded().await.expect("caps");
    assert!(wire_caps.supported && wire_caps.ready);

    harness.registry.set_warming(true);
    assert!(!client.get_capabilities().bounded().await.unwrap().ready);
    harness.registry.set_warming(false);

    harness.ready.store(false, Ordering::Release);
    assert!(!client.get_capabilities().bounded().await.unwrap().ready);
    harness.ready.store(true, Ordering::Release);

    harness.backend.ready.store(false, Ordering::Release);
    assert!(!client.get_capabilities().bounded().await.unwrap().ready);
    harness.backend.ready.store(true, Ordering::Release);

    harness.registry.set_accepting(false);
    assert!(!client.get_capabilities().bounded().await.unwrap().ready);
    harness.registry.set_accepting(true);
    assert!(client.get_capabilities().bounded().await.unwrap().ready);

    let mut req = open_msg("pinned-1");
    req.dp_rank = Some(1);
    let OpenOutcome::Opened { ack, session } = client
        .open_session(req, 4)
        .bounded()
        .await
        .expect("strict client OpenAck validation must pass")
    else {
        panic!("expected Opened");
    };
    assert_eq!(ack.dp_rank, 1);
    assert_eq!(ack.initial_generation, 1);
    assert_eq!((ack.active_sessions, ack.max_sessions), (1, 2));
    drop(session);
    wait_zero(harness.driver.accounting()).await;
    server.abort();
}

#[tokio::test]
async fn half_close_preserves_final_when_control_frame_was_pending() {
    let config = RealtimeDriverConfig {
        outbound_capacity: 1,
        outbound_control_capacity: 2,
        backend_event_capacity: 4,
        close_flush_timeout: Duration::from_millis(50),
        backend_close_timeout: Duration::from_secs(2),
        ..Default::default()
    };
    let harness = DriverHarness::new(MockBackend::new(default_caps(1)), config);
    let mut s = LocalSession::start(&harness.driver);
    s.open("hc-pending").bounded().await;
    let handle = harness.backend.wait_handle("hc-pending").bounded().await;

    s.send_payload(client_frame::Payload::Append(AudioAppend {
        utterance_generation: 1,
        pcm: Bytes::from(vec![1u8; PCM_16K_20MS_BYTES]),
        sample_offset: 0,
    }))
    .await;
    wait_until(|| handle.snapshot().0 == 1).await;

    // Fill the sole outbound slot with a pre-commit partial so Committed(1) sits in pending.
    handle
        .emit(RealtimeBackendEvent::Partial(RealtimePartialEvent {
            utterance_generation: 1,
            kind: PartialKind::StableDelta,
            text: "pre".to_string(),
            engine_request_id: "e1".to_string(),
            submission_ordinal: 1,
            audio_end_ms: 20,
            token_count: 1,
        }))
        .await;
    tokio::time::sleep(Duration::from_millis(10)).await;

    s.send_payload(client_frame::Payload::Commit(CommitUtterance {
        utterance_generation: 1,
        item_id: "i1".to_string(),
        total_samples: PCM_16K_20MS_SAMPLES,
    }))
    .await;
    wait_until(|| handle.snapshot().1 == 1).await;

    // Buffer gen 2, gate cancel_utterance(2), then half-close while Final(1) arrives and one slot
    // is drained before cancel_utterance(2) returns.
    let cancel_gate = Arc::new(Notify::new());
    *lock(&handle.cancel_gate) = Some(Arc::clone(&cancel_gate));
    s.send_payload(client_frame::Payload::Append(AudioAppend {
        utterance_generation: 2,
        pcm: Bytes::from(vec![2u8; PCM_16K_20MS_BYTES]),
        sample_offset: 0,
    }))
    .await;
    wait_until(|| handle.snapshot().0 == 2).await;
    s.half_close();
    wait_until(|| handle.snapshot().3 == vec![2]).await;

    handle
        .emit(RealtimeBackendEvent::Final(RealtimeFinalEvent {
            utterance_generation: 1,
            item_id: "i1".to_string(),
            text: "must-not-drop".to_string(),
            engine_request_id: "e1".to_string(),
            submission_ordinal: 1,
            usage: TranscriptUsage::default(),
            detected_language: None,
        }))
        .await;
    assert!(matches!(
        s.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Partial(p)) if p.text == "pre"
    ));
    cancel_gate.notify_waiters();

    assert!(matches!(
        s.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Committed(c)) if c.utterance_generation == 1
    ));
    assert!(matches!(
        s.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Final(f))
            if f.utterance_generation == 1 && f.text == "must-not-drop"
    ));
    assert!(matches!(
        s.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Closed(c))
            if c.reason == CloseReason::ClientHalfClose as i32
                && c.last_completed_generation == Some(1)
    ));
    assert!(s.recv_raw().bounded().await.is_none());
    wait_zero(harness.driver.accounting()).await;
}

#[tokio::test]
async fn offload_retains_permit_after_caller_cancel_until_blocking_work_exits() {
    let config = RealtimeDriverConfig {
        max_concurrent_preprocess: 1,
        ..Default::default()
    };
    let harness = DriverHarness::new(MockBackend::new(default_caps(1)), config);
    let mut s = LocalSession::start(&harness.driver);
    s.open("offload-1").bounded().await;
    let handle = harness.backend.wait_handle("offload-1").bounded().await;

    let entered_first = Arc::new(AtomicBool::new(false));
    let release_first = Arc::new(std::sync::Barrier::new(2));
    let entered_flag = Arc::clone(&entered_first);
    let release_worker = Arc::clone(&release_first);
    let offload_first = handle.offload.clone();

    #[expect(
        clippy::disallowed_methods,
        reason = "aborted to test permit retention"
    )]
    let first_task = tokio::spawn(async move {
        offload_first
            .run(move || {
                entered_flag.store(true, Ordering::Release);
                release_worker.wait();
                Ok::<_, RealtimeBackendError>(1u32)
            })
            .await
    });
    wait_until(|| entered_first.load(Ordering::Acquire)).await;
    first_task.abort();
    let _ = first_task.await;

    let entered_second = Arc::new(AtomicBool::new(false));
    let second_flag = Arc::clone(&entered_second);
    let offload_second = handle.offload.clone();
    #[expect(clippy::disallowed_methods, reason = "joined before test returns")]
    let second_task = tokio::spawn(async move {
        offload_second
            .run(move || {
                second_flag.store(true, Ordering::Release);
                Ok::<_, RealtimeBackendError>(2u32)
            })
            .await
    });
    tokio::time::sleep(Duration::from_millis(30)).await;
    assert!(
        !entered_second.load(Ordering::Acquire),
        "second blocking job must wait until cancelled first blocking closure finishes"
    );

    release_first.wait();
    assert_eq!(second_task.bounded().await.unwrap().unwrap(), 2);
    drop(s);
    wait_zero(harness.driver.accounting()).await;
}

#[tokio::test]
async fn blocking_commit_on_full_event_and_outbound_channels_does_not_deadlock() {
    let config = RealtimeDriverConfig {
        outbound_capacity: 1,
        outbound_control_capacity: 4,
        backend_event_capacity: 1,
        ..Default::default()
    };
    let harness = DriverHarness::new(MockBackend::new(default_caps(1)), config);
    harness
        .backend
        .block_on_auto_final
        .store(true, Ordering::Release);
    let mut s = LocalSession::start(&harness.driver);
    s.open("no-deadlock").bounded().await;
    let handle = harness.backend.wait_handle("no-deadlock").bounded().await;

    s.send_payload(client_frame::Payload::Append(AudioAppend {
        utterance_generation: 1,
        pcm: Bytes::from(vec![0u8; PCM_16K_20MS_BYTES]),
        sample_offset: 0,
    }))
    .await;
    wait_until(|| handle.snapshot().0 == 1).await;

    // Fill outbound (cap 1) with p1, then fill backend event channel (cap 1) with p2.
    handle
        .emit(RealtimeBackendEvent::Partial(RealtimePartialEvent {
            utterance_generation: 1,
            kind: PartialKind::StableDelta,
            text: "p1".to_string(),
            engine_request_id: "e1".to_string(),
            submission_ordinal: 1,
            audio_end_ms: 10,
            token_count: 1,
        }))
        .await;
    wait_until(|| {
        handle.try_emit(RealtimeBackendEvent::Partial(RealtimePartialEvent {
            utterance_generation: 1,
            kind: PartialKind::StableDelta,
            text: "p2".to_string(),
            engine_request_id: "e1".to_string(),
            submission_ordinal: 2,
            audio_end_ms: 20,
            token_count: 1,
        }))
    })
    .await;
    // Wait until driver pulled p1 into outbound and p2 remains queued or fills event channel.
    tokio::time::sleep(Duration::from_millis(10)).await;
    let _ = handle.try_emit(RealtimeBackendEvent::Partial(RealtimePartialEvent {
        utterance_generation: 1,
        kind: PartialKind::StableDelta,
        text: "p3".to_string(),
        engine_request_id: "e1".to_string(),
        submission_ordinal: 3,
        audio_end_ms: 20,
        token_count: 1,
    }));

    s.send_payload(client_frame::Payload::Commit(CommitUtterance {
        utterance_generation: 1,
        item_id: "i1".to_string(),
        total_samples: PCM_16K_20MS_SAMPLES,
    }))
    .await;

    let mut saw_committed = false;
    let mut saw_final = false;
    while !saw_final {
        let frame = s.recv_frame().bounded().await.expect("stream frame");
        match frame.payload {
            Some(server_frame::Payload::Committed(c)) if c.utterance_generation == 1 => {
                assert!(!saw_final, "Committed must precede Final");
                saw_committed = true;
            }
            Some(server_frame::Payload::Final(f)) if f.utterance_generation == 1 => {
                assert!(saw_committed, "Committed must precede Final");
                assert_eq!(f.text, "gen-1");
                saw_final = true;
            }
            Some(server_frame::Payload::Partial(_)) => {}
            other => panic!("unexpected frame: {other:?}"),
        }
    }
    drop(s);
    wait_zero(harness.driver.accounting()).await;
}

#[tokio::test]
async fn blocking_commit_and_append_are_interruptible_by_cancel_and_close() {
    let harness = DriverHarness::new(
        MockBackend::new(default_caps(2)),
        RealtimeDriverConfig::default(),
    );
    let mut s = LocalSession::start(&harness.driver);
    s.open("int-1").bounded().await;
    let handle = harness.backend.wait_handle("int-1").bounded().await;

    let append_gate = Arc::new(Notify::new());
    *lock(&handle.append_gate) = Some(Arc::clone(&append_gate));
    let entered = handle.append_entered.notified();
    s.send_payload(client_frame::Payload::Append(AudioAppend {
        utterance_generation: 1,
        pcm: Bytes::from(vec![1u8; PCM_16K_20MS_BYTES]),
        sample_offset: 0,
    }))
    .await;
    entered.bounded().await;
    s.send_payload(client_frame::Payload::Cancel(CancelUtterance {
        utterance_generation: 1,
        reason: "cancel-append".to_string(),
    }))
    .await;
    assert!(matches!(
        s.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Error(e))
            if e.code == ErrorCode::Cancelled as i32 && e.utterance_generation == Some(1)
    ));
    *lock(&handle.append_gate) = None;

    s.send_payload(client_frame::Payload::Append(AudioAppend {
        utterance_generation: 2,
        pcm: Bytes::from(vec![2u8; PCM_16K_20MS_BYTES]),
        sample_offset: 0,
    }))
    .await;
    let commit_gate = Arc::new(Notify::new());
    *lock(&handle.commit_gate) = Some(Arc::clone(&commit_gate));
    let commit_entered = handle.commit_entered.notified();
    s.send_payload(client_frame::Payload::Commit(CommitUtterance {
        utterance_generation: 2,
        item_id: "i2".to_string(),
        total_samples: PCM_16K_20MS_SAMPLES,
    }))
    .await;
    commit_entered.bounded().await;
    s.send_payload(client_frame::Payload::Close(CloseSession {
        reason: CloseReason::ClientRequested as i32,
        message: "stop".to_string(),
    }))
    .await;
    assert!(matches!(
        s.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Committed(c)) if c.utterance_generation == 2
    ));
    assert!(matches!(
        s.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Closed(c)) if c.reason == CloseReason::ClientRequested as i32
    ));
    assert_eq!(handle.snapshot().3, vec![1, 2]);
    wait_zero(harness.driver.accounting()).await;
}

#[tokio::test]
async fn cancel_all_before_first_poll_closes_pre_open_stream_without_setup_timeout() {
    let mut caps = default_caps(1);
    caps.limits.setup_timeout_ms = 0;
    let harness = DriverHarness::new(MockBackend::new(caps), RealtimeDriverConfig::default());

    let mut s = LocalSession::start(&harness.driver);
    harness.registry.cancel_all().expect("cancel_all");
    let frame = s.recv_frame().bounded().await.expect("closed frame");
    assert!(matches!(
        frame.payload,
        Some(server_frame::Payload::Closed(c)) if c.reason == CloseReason::ServerShutdown as i32
    ));
    assert!(s.recv_raw().bounded().await.is_none());

    // A stream created after `cancel_all` also closes immediately via latched shutdown state.
    let mut s2 = LocalSession::start(&harness.driver);
    let frame2 = s2.recv_frame().bounded().await.expect("closed frame 2");
    assert!(matches!(
        frame2.payload,
        Some(server_frame::Payload::Closed(c)) if c.reason == CloseReason::ServerShutdown as i32
    ));
    wait_zero(harness.driver.accounting()).await;
}

#[tokio::test]
async fn open_ack_reports_live_open_slots_after_backend_open() {
    let backend = MockBackend::new(default_caps(4));
    let gate_a = Arc::new(Notify::new());
    lock(&backend.open_gates_by_id).insert("live-a".to_string(), Arc::clone(&gate_a));
    let harness = DriverHarness::new(backend, RealtimeDriverConfig::default());

    let mut sa = LocalSession::start(&harness.driver);
    let entered = harness.backend.open_entered.notified();
    sa.send_payload(client_frame::Payload::Open(open_msg("live-a")))
        .await;
    entered.bounded().await;

    let mut sb = LocalSession::start(&harness.driver);
    let ack_b = sb.open("live-b").bounded().await;
    assert_eq!(ack_b.active_sessions, 2);

    gate_a.notify_waiters();
    let ack_a = match sa.recv_frame().bounded().await.unwrap().payload {
        Some(server_frame::Payload::OpenAck(ack)) => ack,
        other => panic!("expected OpenAck, got {other:?}"),
    };
    assert_eq!(ack_a.active_sessions, 2);
    drop((sa, sb));
    wait_zero(harness.driver.accounting()).await;
}

#[tokio::test]
async fn stalled_reader_past_close_flush_timeout_receives_fatal_frames_and_status() {
    let config = RealtimeDriverConfig {
        outbound_capacity: 1,
        outbound_control_capacity: 2,
        close_flush_timeout: Duration::from_millis(20),
        ..Default::default()
    };
    let harness = DriverHarness::new(MockBackend::new(default_caps(2)), config);

    // Case 1: fatal SessionError + SessionClosed preserved in terminal tail after driver exits.
    let mut s1 = LocalSession::start(&harness.driver);
    s1.open("tail-1").bounded().await;
    s1.send_payload(client_frame::Payload::Clear(ClearUtterance {
        utterance_generation: 1,
    }))
    .await;
    tokio::time::sleep(Duration::from_millis(10)).await;
    s1.send_raw(Ok(ClientFrame {
        seq: 99,
        payload: Some(client_frame::Payload::Clear(ClearUtterance {
            utterance_generation: 2,
        })),
    }))
    .await;
    wait_zero(harness.driver.accounting()).await;
    tokio::time::sleep(Duration::from_millis(30)).await;

    let mut frames = Vec::new();
    while let Some(item) = s1.recv_raw().bounded().await {
        frames.push(item.expect("Ok frame"));
    }
    assert!(
        frames.iter().any(|f| matches!(
            &f.payload,
            Some(server_frame::Payload::Error(e))
                if e.fatal && e.code == ErrorCode::ProtocolViolation as i32
        )),
        "expected fatal SessionError, got {frames:?}"
    );
    assert!(matches!(
        frames.last().and_then(|f| f.payload.as_ref()),
        Some(server_frame::Payload::Closed(_))
    ));
    for (idx, frame) in frames.iter().enumerate() {
        assert_eq!(frame.seq, 2 + idx as u64, "seq must stay contiguous");
    }

    // Case 2: inbound Err(Status) preserved in terminal tail after driver exits.
    let mut s2 = LocalSession::start(&harness.driver);
    s2.open("tail-2").bounded().await;
    s2.send_payload(client_frame::Payload::Clear(ClearUtterance {
        utterance_generation: 1,
    }))
    .await;
    tokio::time::sleep(Duration::from_millis(10)).await;
    s2.send_raw(Err(Status::unavailable("transport reset")))
        .await;
    wait_zero(harness.driver.accounting()).await;
    tokio::time::sleep(Duration::from_millis(30)).await;

    let mut saw_status = false;
    while let Some(item) = s2.recv_raw().bounded().await {
        if let Err(status) = item {
            assert_eq!(status.code(), Code::Unavailable);
            saw_status = true;
        }
    }
    assert!(saw_status, "expected terminal Status error");
}

#[tokio::test]
async fn consecutive_appends_credit_ready_audio_consumed_before_buffer_check() {
    let mut caps = default_caps(1);
    caps.limits.max_buffered_bytes = PCM_16K_20MS_BYTES as u64;
    let config = RealtimeDriverConfig {
        outbound_capacity: 1,
        backend_event_capacity: 4,
        ..Default::default()
    };
    let harness = DriverHarness::new(MockBackend::new(caps), config);
    harness
        .backend
        .emit_consumed_on_append
        .store(true, Ordering::Release);
    let mut s = LocalSession::start(&harness.driver);
    s.open("credit-1").bounded().await;
    let handle = harness.backend.wait_handle("credit-1").bounded().await;

    // Fill outbound so the main select loop pauses event reads; AudioConsumed must still credit.
    handle
        .emit(RealtimeBackendEvent::Partial(RealtimePartialEvent {
            utterance_generation: 1,
            kind: PartialKind::StableDelta,
            text: "hold".to_string(),
            engine_request_id: "e1".to_string(),
            submission_ordinal: 1,
            audio_end_ms: 0,
            token_count: 1,
        }))
        .await;
    tokio::time::sleep(Duration::from_millis(10)).await;

    s.send_payload(client_frame::Payload::Append(AudioAppend {
        utterance_generation: 1,
        pcm: Bytes::from(vec![1u8; PCM_16K_20MS_BYTES]),
        sample_offset: 0,
    }))
    .await;
    s.send_payload(client_frame::Payload::Append(AudioAppend {
        utterance_generation: 1,
        pcm: Bytes::from(vec![2u8; PCM_16K_20MS_BYTES]),
        sample_offset: PCM_16K_20MS_SAMPLES,
    }))
    .await;
    s.send_payload(client_frame::Payload::Commit(CommitUtterance {
        utterance_generation: 1,
        item_id: "i1".to_string(),
        total_samples: PCM_16K_20MS_SAMPLES * 2,
    }))
    .await;

    assert!(matches!(
        s.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Partial(p)) if p.text == "hold"
    ));
    assert!(matches!(
        s.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Committed(c))
            if c.utterance_generation == 1 && c.total_samples == PCM_16K_20MS_SAMPLES * 2
    ));
    drop(s);
    wait_zero(harness.driver.accounting()).await;
}

#[tokio::test]
async fn clear_and_cancel_backend_failure_terminates_session_fatally() {
    let config = RealtimeDriverConfig {
        backend_close_timeout: Duration::from_millis(40),
        ..Default::default()
    };
    let harness = DriverHarness::new(MockBackend::new(default_caps(2)), config);

    // Non-fatal error from clear_utterance must still terminate fatally.
    let mut s1 = LocalSession::start(&harness.driver);
    s1.open("fail-clear").bounded().await;
    let h1 = harness.backend.wait_handle("fail-clear").bounded().await;
    *lock(&h1.fail_clear) = Some((
        ErrorCode::EngineFailure,
        "clear rejected".to_string(),
        false,
    ));
    s1.send_payload(client_frame::Payload::Append(AudioAppend {
        utterance_generation: 1,
        pcm: Bytes::from(vec![1u8; PCM_16K_20MS_BYTES]),
        sample_offset: 0,
    }))
    .await;
    s1.send_payload(client_frame::Payload::Clear(ClearUtterance {
        utterance_generation: 1,
    }))
    .await;
    assert!(matches!(
        s1.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Error(e)) if e.fatal && e.code == ErrorCode::EngineFailure as i32
    ));
    assert!(matches!(
        s1.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Closed(_))
    ));

    // Non-fatal error from cancel_utterance holds reservation until failure, then terminates.
    let mut s2 = LocalSession::start(&harness.driver);
    s2.open("fail-cancel").bounded().await;
    let h2 = harness.backend.wait_handle("fail-cancel").bounded().await;
    let gate = Arc::new(Notify::new());
    *lock(&h2.cancel_gate) = Some(Arc::clone(&gate));
    *lock(&h2.fail_cancel) = Some((
        ErrorCode::EngineFailure,
        "cancel rejected".to_string(),
        false,
    ));
    s2.send_payload(client_frame::Payload::Append(AudioAppend {
        utterance_generation: 1,
        pcm: Bytes::from(vec![1u8; PCM_16K_20MS_BYTES]),
        sample_offset: 0,
    }))
    .await;
    s2.send_payload(client_frame::Payload::Commit(CommitUtterance {
        utterance_generation: 1,
        item_id: "i1".to_string(),
        total_samples: PCM_16K_20MS_SAMPLES,
    }))
    .await;
    let _ = s2.recv_frame().bounded().await.unwrap();
    let entered = h2.cancel_entered.notified();
    s2.send_payload(client_frame::Payload::Cancel(CancelUtterance {
        utterance_generation: 1,
        reason: "try-cancel".to_string(),
    }))
    .await;
    entered.bounded().await;
    assert_eq!(
        harness.driver.accounting().snapshot().processing_utterances,
        1
    );
    assert_eq!(
        harness.driver.accounting().snapshot().buffered_bytes,
        PCM_16K_20MS_BYTES as u64
    );
    *lock(&h2.cancel_gate) = None;
    gate.notify_waiters();
    assert!(matches!(
        s2.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Error(e)) if e.fatal && e.code == ErrorCode::EngineFailure as i32
    ));
    assert!(matches!(
        s2.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Closed(_))
    ));
    wait_zero(harness.driver.accounting()).await;
}

#[tokio::test]
async fn disconnect_after_uncommitted_append_cancels_even_after_audio_consumed() {
    let harness = DriverHarness::new(
        MockBackend::new(default_caps(2)),
        RealtimeDriverConfig::default(),
    );

    // Reservation still held.
    let mut s1 = LocalSession::start(&harness.driver);
    s1.open("disc-1").bounded().await;
    let h1 = harness.backend.wait_handle("disc-1").bounded().await;
    s1.send_payload(client_frame::Payload::Append(AudioAppend {
        utterance_generation: 1,
        pcm: Bytes::from(vec![1u8; PCM_16K_20MS_BYTES]),
        sample_offset: 0,
    }))
    .await;
    wait_until(|| h1.snapshot().0 == 1).await;
    drop(s1);
    wait_zero(harness.driver.accounting()).await;
    assert_eq!(h1.snapshot().3, vec![1]);

    // Reservation already freed by AudioConsumed.
    harness
        .backend
        .emit_consumed_on_append
        .store(true, Ordering::Release);
    let mut s2 = LocalSession::start(&harness.driver);
    s2.open("disc-2").bounded().await;
    let h2 = harness.backend.wait_handle("disc-2").bounded().await;
    s2.send_payload(client_frame::Payload::Append(AudioAppend {
        utterance_generation: 1,
        pcm: Bytes::from(vec![2u8; PCM_16K_20MS_BYTES]),
        sample_offset: 0,
    }))
    .await;
    wait_until(|| {
        h2.snapshot().0 == 1 && harness.driver.accounting().snapshot().buffered_bytes == 0
    })
    .await;
    drop(s2);
    wait_zero(harness.driver.accounting()).await;
    assert_eq!(h2.snapshot().3, vec![1]);
}

#[tokio::test]
async fn half_close_terminates_fatally_when_uncommitted_cancel_fails_or_times_out() {
    let config = RealtimeDriverConfig {
        backend_close_timeout: Duration::from_millis(25),
        ..Default::default()
    };
    let harness = DriverHarness::new(MockBackend::new(default_caps(2)), config);

    // Case 1: cancel_utterance(2) returns error during half-close -> fatal + cancels gen 1.
    let mut s1 = LocalSession::start(&harness.driver);
    s1.open("hc-err").bounded().await;
    let h1 = harness.backend.wait_handle("hc-err").bounded().await;
    s1.send_payload(client_frame::Payload::Append(AudioAppend {
        utterance_generation: 1,
        pcm: Bytes::from(vec![1u8; PCM_16K_20MS_BYTES]),
        sample_offset: 0,
    }))
    .await;
    s1.send_payload(client_frame::Payload::Commit(CommitUtterance {
        utterance_generation: 1,
        item_id: "i1".to_string(),
        total_samples: PCM_16K_20MS_SAMPLES,
    }))
    .await;
    let _ = s1.recv_frame().bounded().await.unwrap();
    s1.send_payload(client_frame::Payload::Append(AudioAppend {
        utterance_generation: 2,
        pcm: Bytes::from(vec![2u8; PCM_16K_20MS_BYTES]),
        sample_offset: 0,
    }))
    .await;
    wait_until(|| h1.snapshot().0 == 2).await;
    *lock(&h1.fail_cancel) = Some((ErrorCode::EngineFailure, "cancel failed".to_string(), false));
    s1.half_close();
    assert!(matches!(
        s1.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Error(e)) if e.fatal
    ));
    assert!(matches!(
        s1.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Closed(_))
    ));
    wait_zero(harness.driver.accounting()).await;
    assert_eq!(h1.snapshot().3, vec![2, 1]);

    // Case 2: cancel_utterance(2) times out during half-close -> fatal + cancels gen 1.
    let mut s2 = LocalSession::start(&harness.driver);
    s2.open("hc-timeout").bounded().await;
    let h2 = harness.backend.wait_handle("hc-timeout").bounded().await;
    s2.send_payload(client_frame::Payload::Append(AudioAppend {
        utterance_generation: 1,
        pcm: Bytes::from(vec![1u8; PCM_16K_20MS_BYTES]),
        sample_offset: 0,
    }))
    .await;
    s2.send_payload(client_frame::Payload::Commit(CommitUtterance {
        utterance_generation: 1,
        item_id: "i1".to_string(),
        total_samples: PCM_16K_20MS_SAMPLES,
    }))
    .await;
    let _ = s2.recv_frame().bounded().await.unwrap();
    s2.send_payload(client_frame::Payload::Append(AudioAppend {
        utterance_generation: 2,
        pcm: Bytes::from(vec![2u8; PCM_16K_20MS_BYTES]),
        sample_offset: 0,
    }))
    .await;
    wait_until(|| h2.snapshot().0 == 2).await;
    *lock(&h2.cancel_gate) = Some(Arc::new(Notify::new()));
    s2.half_close();
    assert!(matches!(
        s2.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Error(e)) if e.fatal
    ));
    assert!(matches!(
        s2.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Closed(_))
    ));
    wait_zero(harness.driver.accounting()).await;
    assert_eq!(h2.snapshot().3, vec![2, 1]);
}

#[tokio::test]
async fn queued_commits_dispatch_serially_cap_queue_and_clear_reports_active_gen() {
    let config = RealtimeDriverConfig {
        max_pending_commits: 1,
        ..Default::default()
    };
    let harness = DriverHarness::new(MockBackend::new(default_caps(1)), config);
    let mut s = LocalSession::start(&harness.driver);
    s.open("queued-1").bounded().await;
    let handle = harness.backend.wait_handle("queued-1").bounded().await;

    for (gen, item) in [(1, "i1"), (2, "i2")] {
        s.send_payload(client_frame::Payload::Append(AudioAppend {
            utterance_generation: gen,
            pcm: Bytes::from(vec![gen as u8; PCM_16K_20MS_BYTES]),
            sample_offset: 0,
        }))
        .await;
        s.send_payload(client_frame::Payload::Commit(CommitUtterance {
            utterance_generation: gen,
            item_id: item.to_string(),
            total_samples: PCM_16K_20MS_SAMPLES,
        }))
        .await;
        assert!(matches!(
            s.recv_frame().bounded().await.unwrap().payload,
            Some(server_frame::Payload::Committed(c)) if c.utterance_generation == gen
        ));
    }
    assert_eq!(handle.committed_generations(), vec![1]);
    assert_eq!(
        harness.driver.accounting().snapshot().processing_utterances,
        1
    );

    // Third commit while gen 1 is in flight and gen 2 fills max_pending_commits=1 fails without
    // advancing active_gen (stays 3).
    s.send_payload(client_frame::Payload::Append(AudioAppend {
        utterance_generation: 3,
        pcm: Bytes::from(vec![3u8; PCM_16K_20MS_BYTES]),
        sample_offset: 0,
    }))
    .await;
    s.send_payload(client_frame::Payload::Commit(CommitUtterance {
        utterance_generation: 3,
        item_id: "i3".to_string(),
        total_samples: PCM_16K_20MS_SAMPLES,
    }))
    .await;
    assert!(matches!(
        s.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Error(e))
            if !e.fatal && e.code == ErrorCode::InvalidState as i32
    ));

    // Clear(1) reports next_generation == 3 (active_gen) and dispatches queued gen 2.
    s.send_payload(client_frame::Payload::Clear(ClearUtterance {
        utterance_generation: 1,
    }))
    .await;
    assert!(matches!(
        s.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Cleared(c))
            if c.utterance_generation == 1
                && c.next_generation == 3
                && c.discarded_samples == PCM_16K_20MS_SAMPLES
    ));
    wait_until(|| handle.committed_generations() == vec![1, 2]).await;

    // Gen 3 is still active and now fits into the pending queue; half-close drains both 2 and 3.
    s.send_payload(client_frame::Payload::Commit(CommitUtterance {
        utterance_generation: 3,
        item_id: "i3".to_string(),
        total_samples: PCM_16K_20MS_SAMPLES,
    }))
    .await;
    assert!(matches!(
        s.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Committed(c)) if c.utterance_generation == 3
    ));
    s.half_close();

    handle
        .emit(RealtimeBackendEvent::Final(RealtimeFinalEvent {
            utterance_generation: 2,
            item_id: "i2".to_string(),
            text: "gen-2".to_string(),
            engine_request_id: "e2".to_string(),
            submission_ordinal: 1,
            usage: TranscriptUsage::default(),
            detected_language: None,
        }))
        .await;
    assert!(matches!(
        s.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Final(f)) if f.utterance_generation == 2 && f.text == "gen-2"
    ));
    wait_until(|| handle.committed_generations() == vec![1, 2, 3]).await;
    handle
        .emit(RealtimeBackendEvent::Final(RealtimeFinalEvent {
            utterance_generation: 3,
            item_id: "i3".to_string(),
            text: "gen-3".to_string(),
            engine_request_id: "e3".to_string(),
            submission_ordinal: 1,
            usage: TranscriptUsage::default(),
            detected_language: None,
        }))
        .await;
    assert!(matches!(
        s.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Final(f)) if f.utterance_generation == 3 && f.text == "gen-3"
    ));
    assert!(matches!(
        s.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Closed(c))
            if c.reason == CloseReason::ClientHalfClose as i32
                && c.last_completed_generation == Some(3)
    ));
    wait_zero(harness.driver.accounting()).await;
}

#[test]
fn load_deadband_suppresses_small_audio_deltas_and_preserves_zero_and_count_edges() {
    let nv = |name: &str, value: f64| common::NamedValue {
        name: name.to_string(),
        unit: String::new(),
        value,
        age_ms: None,
    };

    // Identical zeros and small non-zero deltas below the 8 KiB / 250 ms floor stay suppressed.
    assert!(!values_changed(
        &[
            nv(LOAD_VALUE_BUFFERED_BYTES, 0.0),
            nv(LOAD_VALUE_BACKLOG_MS, 0.0)
        ],
        &[
            nv(LOAD_VALUE_BUFFERED_BYTES, 0.0),
            nv(LOAD_VALUE_BACKLOG_MS, 0.0)
        ],
    ));
    assert!(!values_changed(
        &[
            nv(LOAD_VALUE_BUFFERED_BYTES, 640.0),
            nv(LOAD_VALUE_BACKLOG_MS, 20.0),
        ],
        &[
            nv(LOAD_VALUE_BUFFERED_BYTES, 1_280.0),
            nv(LOAD_VALUE_BACKLOG_MS, 40.0),
        ],
    ));
    assert!(!values_changed(
        &[
            nv(LOAD_VALUE_BUFFERED_BYTES, 20_000.0),
            nv(LOAD_VALUE_BACKLOG_MS, 2_000.0),
        ],
        &[
            nv(LOAD_VALUE_BUFFERED_BYTES, 22_500.0),
            nv(LOAD_VALUE_BACKLOG_MS, 2_020.0),
        ],
    ));

    // Zero crossings, floor steps, >= 10% relative changes, >= absolute steps, and count gauges
    // always fire.
    assert!(values_changed(
        &[nv(LOAD_VALUE_BUFFERED_BYTES, 0.0)],
        &[nv(LOAD_VALUE_BUFFERED_BYTES, 640.0)],
    ));
    assert!(values_changed(
        &[nv(LOAD_VALUE_BUFFERED_BYTES, 640.0)],
        &[nv(LOAD_VALUE_BUFFERED_BYTES, 0.0)],
    ));
    assert!(values_changed(
        &[nv(LOAD_VALUE_BUFFERED_BYTES, 640.0)],
        &[nv(LOAD_VALUE_BUFFERED_BYTES, 640.0 + 8_192.0)],
    ));
    assert!(values_changed(
        &[nv(LOAD_VALUE_BACKLOG_MS, 20.0)],
        &[nv(LOAD_VALUE_BACKLOG_MS, 270.0)],
    ));
    assert!(values_changed(
        &[nv(LOAD_VALUE_BUFFERED_BYTES, 100_000.0)],
        &[nv(LOAD_VALUE_BUFFERED_BYTES, 112_000.0)],
    ));
    assert!(values_changed(
        &[nv(LOAD_VALUE_BUFFERED_BYTES, 1_000_000.0)],
        &[nv(LOAD_VALUE_BUFFERED_BYTES, 1_032_768.0)],
    ));
    assert!(values_changed(
        &[nv(LOAD_VALUE_BACKLOG_MS, 50_000.0)],
        &[nv(LOAD_VALUE_BACKLOG_MS, 51_000.0)],
    ));
    assert!(values_changed(
        &[nv(LOAD_VALUE_OPEN_SLOTS, 1.0)],
        &[nv(LOAD_VALUE_OPEN_SLOTS, 2.0)],
    ));

    // RealtimeAccounting LoadSignal matches the same floor and zero-edge behavior.
    let signal = LoadSignal::default();
    let accounting = RealtimeAccounting::new(4, 1_000_000, signal.clone());
    let mut res = accounting.empty_audio_reservation();
    let v0 = signal.version();
    assert!(res.try_reserve(640, 20));
    let v1 = signal.version();
    assert!(v1 > v0, "0 -> >0 must bump LoadSignal");

    assert!(res.try_reserve(640, 20));
    assert_eq!(
        signal.version(),
        v1,
        "640 -> 1280 delta below floor must not bump LoadSignal"
    );
    res.release(640, 20);
    assert_eq!(
        signal.version(),
        v1,
        "1280 -> 640 release below floor must not bump LoadSignal"
    );

    let slot = accounting.try_acquire_slot().expect("slot");
    let v2 = signal.version();
    assert!(v2 > v1, "slot count transition must always bump LoadSignal");

    res.release_all();
    assert!(signal.version() > v2, ">0 -> 0 must bump LoadSignal");
    drop(slot);
}

#[tokio::test]
async fn pipelined_append_does_not_block_close_or_cancel_during_io_and_timeout_fires() {
    let harness = DriverHarness::new(
        MockBackend::new(default_caps(3)),
        RealtimeDriverConfig::default(),
    );

    // (a) Blocked commit_utterance(1) interrupted by pipelined Append(2) + Close without releasing.
    let mut s1 = LocalSession::start(&harness.driver);
    s1.open("pipe-commit").bounded().await;
    let h1 = harness.backend.wait_handle("pipe-commit").bounded().await;
    s1.send_payload(client_frame::Payload::Append(AudioAppend {
        utterance_generation: 1,
        pcm: Bytes::from(vec![1u8; PCM_16K_20MS_BYTES]),
        sample_offset: 0,
    }))
    .await;
    let commit_gate = Arc::new(Notify::new());
    *lock(&h1.commit_gate) = Some(commit_gate);
    let entered = h1.commit_entered.notified();
    s1.send_payload(client_frame::Payload::Commit(CommitUtterance {
        utterance_generation: 1,
        item_id: "i1".to_string(),
        total_samples: PCM_16K_20MS_SAMPLES,
    }))
    .await;
    entered.bounded().await;
    s1.send_payload(client_frame::Payload::Append(AudioAppend {
        utterance_generation: 2,
        pcm: Bytes::from(vec![2u8; PCM_16K_20MS_BYTES]),
        sample_offset: 0,
    }))
    .await;
    s1.send_payload(client_frame::Payload::Close(CloseSession {
        reason: CloseReason::ClientRequested as i32,
        message: "bye".to_string(),
    }))
    .await;
    assert!(matches!(
        s1.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Committed(c)) if c.utterance_generation == 1
    ));
    assert!(matches!(
        s1.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Closed(c)) if c.reason == CloseReason::ClientRequested as i32
    ));
    assert_eq!(h1.snapshot().3, vec![1]);

    // (b) Blocked append_audio interrupted by pipelined Append + Cancel and pipelined Append + Close.
    let mut s2 = LocalSession::start(&harness.driver);
    s2.open("pipe-append").bounded().await;
    let h2 = harness.backend.wait_handle("pipe-append").bounded().await;
    let append_gate = Arc::new(Notify::new());
    *lock(&h2.append_gate) = Some(append_gate);
    let entered_a1 = h2.append_entered.notified();
    s2.send_payload(client_frame::Payload::Append(AudioAppend {
        utterance_generation: 1,
        pcm: Bytes::from(vec![1u8; PCM_16K_20MS_BYTES]),
        sample_offset: 0,
    }))
    .await;
    entered_a1.bounded().await;
    s2.send_payload(client_frame::Payload::Append(AudioAppend {
        utterance_generation: 1,
        pcm: Bytes::from(vec![1u8; PCM_16K_20MS_BYTES]),
        sample_offset: PCM_16K_20MS_SAMPLES,
    }))
    .await;
    s2.send_payload(client_frame::Payload::Cancel(CancelUtterance {
        utterance_generation: 1,
        reason: "barge-in".to_string(),
    }))
    .await;
    assert!(matches!(
        s2.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Error(e))
            if !e.fatal && e.code == ErrorCode::Cancelled as i32 && e.utterance_generation == Some(1)
    ));

    let entered_a2 = h2.append_entered.notified();
    s2.send_payload(client_frame::Payload::Append(AudioAppend {
        utterance_generation: 2,
        pcm: Bytes::from(vec![2u8; PCM_16K_20MS_BYTES]),
        sample_offset: 0,
    }))
    .await;
    entered_a2.bounded().await;
    s2.send_payload(client_frame::Payload::Append(AudioAppend {
        utterance_generation: 2,
        pcm: Bytes::from(vec![2u8; PCM_16K_20MS_BYTES]),
        sample_offset: PCM_16K_20MS_SAMPLES,
    }))
    .await;
    s2.send_payload(client_frame::Payload::Close(CloseSession {
        reason: CloseReason::ClientRequested as i32,
        message: "done".to_string(),
    }))
    .await;
    assert!(matches!(
        s2.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Closed(c)) if c.reason == CloseReason::ClientRequested as i32
    ));
    assert_eq!(h2.snapshot().3, vec![1, 2]);

    // (c) backend_io_timeout terminates a permanently stuck append_audio hook.
    let timeout_harness = DriverHarness::new(
        MockBackend::new(default_caps(1)),
        RealtimeDriverConfig {
            backend_io_timeout: Duration::from_millis(30),
            ..Default::default()
        },
    );
    let mut s3 = LocalSession::start(&timeout_harness.driver);
    s3.open("io-timeout").bounded().await;
    let h3 = timeout_harness
        .backend
        .wait_handle("io-timeout")
        .bounded()
        .await;
    *lock(&h3.append_gate) = Some(Arc::new(Notify::new()));
    s3.send_payload(client_frame::Payload::Append(AudioAppend {
        utterance_generation: 1,
        pcm: Bytes::from(vec![1u8; PCM_16K_20MS_BYTES]),
        sample_offset: 0,
    }))
    .await;
    assert!(matches!(
        s3.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Error(e)) if e.fatal && e.code == ErrorCode::EngineFailure as i32
    ));
    assert!(matches!(
        s3.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Closed(_))
    ));
    wait_zero(harness.driver.accounting()).await;
    wait_zero(timeout_harness.driver.accounting()).await;
}

#[tokio::test]
async fn final_does_not_overtake_already_read_cancel_during_blocked_append() {
    let harness = DriverHarness::new(
        MockBackend::new(default_caps(1)),
        RealtimeDriverConfig::default(),
    );
    let mut s = LocalSession::start(&harness.driver);
    s.open("fence-peek").bounded().await;
    let handle = harness.backend.wait_handle("fence-peek").bounded().await;

    s.send_payload(client_frame::Payload::Append(AudioAppend {
        utterance_generation: 1,
        pcm: Bytes::from(vec![1u8; PCM_16K_20MS_BYTES]),
        sample_offset: 0,
    }))
    .await;
    s.send_payload(client_frame::Payload::Commit(CommitUtterance {
        utterance_generation: 1,
        item_id: "i1".to_string(),
        total_samples: PCM_16K_20MS_SAMPLES,
    }))
    .await;
    assert!(matches!(
        s.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Committed(c)) if c.utterance_generation == 1
    ));

    let append_gate = Arc::new(Notify::new());
    *lock(&handle.append_gate) = Some(Arc::clone(&append_gate));
    let entered = handle.append_entered.notified();
    s.send_payload(client_frame::Payload::Append(AudioAppend {
        utterance_generation: 2,
        pcm: Bytes::from(vec![2u8; PCM_16K_20MS_BYTES]),
        sample_offset: 0,
    }))
    .await;
    entered.bounded().await;

    s.send_payload(client_frame::Payload::Cancel(CancelUtterance {
        utterance_generation: 1,
        reason: "cancel-before-final".to_string(),
    }))
    .await;
    tokio::time::sleep(Duration::from_millis(15)).await;
    handle
        .emit(RealtimeBackendEvent::Final(RealtimeFinalEvent {
            utterance_generation: 1,
            item_id: "i1".to_string(),
            text: "late-final".to_string(),
            engine_request_id: "e1".to_string(),
            submission_ordinal: 1,
            usage: TranscriptUsage::default(),
            detected_language: None,
        }))
        .await;
    tokio::time::sleep(Duration::from_millis(15)).await;
    assert_eq!(
        harness.driver.accounting().snapshot().processing_utterances,
        1,
        "Final(1) must wait while Cancel(1) is already buffered"
    );

    *lock(&handle.append_gate) = None;
    append_gate.notify_waiters();
    assert!(matches!(
        s.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Error(e))
            if !e.fatal && e.code == ErrorCode::Cancelled as i32 && e.utterance_generation == Some(1)
    ));
    drop(s);
    wait_zero(harness.driver.accounting()).await;
}

#[tokio::test]
async fn drive_select_flags_and_half_close_never_strand_stashed_final() {
    // Even if `tx_capacity` grew to 1 after `can_accept` was false, `has_stashed` arms reserve.
    assert_eq!(
        driver::drive_select_flags(false, false, true, false, false, 1),
        (true, false)
    );
    assert_eq!(
        driver::drive_select_flags(false, false, true, true, false, 0),
        (true, false)
    );
    assert_eq!(
        driver::drive_select_flags(false, false, false, false, true, 1),
        (false, true)
    );

    // End-to-end: release cancel_utterance(2) while outbound is still full and Final(1) is stashed,
    // then drain the reader afterwards.
    let harness = DriverHarness::new(
        MockBackend::new(default_caps(1)),
        RealtimeDriverConfig {
            outbound_capacity: 1,
            outbound_control_capacity: 2,
            backend_event_capacity: 4,
            backend_close_timeout: Duration::from_secs(2),
            ..Default::default()
        },
    );
    let mut s = LocalSession::start(&harness.driver);
    s.open("strand-1").bounded().await;
    let handle = harness.backend.wait_handle("strand-1").bounded().await;
    s.send_payload(client_frame::Payload::Append(AudioAppend {
        utterance_generation: 1,
        pcm: Bytes::from(vec![1u8; PCM_16K_20MS_BYTES]),
        sample_offset: 0,
    }))
    .await;
    wait_until(|| handle.snapshot().0 == 1).await;
    handle
        .emit(RealtimeBackendEvent::Partial(RealtimePartialEvent {
            utterance_generation: 1,
            kind: PartialKind::StableDelta,
            text: "hold".to_string(),
            engine_request_id: "e1".to_string(),
            submission_ordinal: 1,
            audio_end_ms: 10,
            token_count: 1,
        }))
        .await;
    tokio::time::sleep(Duration::from_millis(10)).await;
    s.send_payload(client_frame::Payload::Commit(CommitUtterance {
        utterance_generation: 1,
        item_id: "i1".to_string(),
        total_samples: PCM_16K_20MS_SAMPLES,
    }))
    .await;
    wait_until(|| handle.snapshot().1 == 1).await;

    let cancel_gate = Arc::new(Notify::new());
    *lock(&handle.cancel_gate) = Some(Arc::clone(&cancel_gate));
    s.send_payload(client_frame::Payload::Append(AudioAppend {
        utterance_generation: 2,
        pcm: Bytes::from(vec![2u8; PCM_16K_20MS_BYTES]),
        sample_offset: 0,
    }))
    .await;
    wait_until(|| handle.snapshot().0 == 2).await;
    s.half_close();
    wait_until(|| handle.snapshot().3 == vec![2]).await;
    handle
        .emit(RealtimeBackendEvent::Final(RealtimeFinalEvent {
            utterance_generation: 1,
            item_id: "i1".to_string(),
            text: "delivered".to_string(),
            engine_request_id: "e1".to_string(),
            submission_ordinal: 1,
            usage: TranscriptUsage::default(),
            detected_language: None,
        }))
        .await;
    cancel_gate.notify_waiters();
    tokio::time::sleep(Duration::from_millis(20)).await;

    assert!(matches!(
        s.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Partial(p)) if p.text == "hold"
    ));
    assert!(matches!(
        s.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Committed(c)) if c.utterance_generation == 1
    ));
    assert!(matches!(
        s.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Final(f)) if f.text == "delivered"
    ));
    assert!(matches!(
        s.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Closed(c)) if c.reason == CloseReason::ClientHalfClose as i32
    ));
    wait_zero(harness.driver.accounting()).await;
}

#[tokio::test]
async fn half_close_propagates_stashed_fatal_error_and_closed_event_stream() {
    let harness = DriverHarness::new(
        MockBackend::new(default_caps(2)),
        RealtimeDriverConfig {
            backend_close_timeout: Duration::from_secs(2),
            ..Default::default()
        },
    );

    // (a) Fatal backend error arrives during uncommitted cancel on half-close.
    let mut s1 = LocalSession::start(&harness.driver);
    s1.open("hc-fatal").bounded().await;
    let h1 = harness.backend.wait_handle("hc-fatal").bounded().await;
    let gate1 = Arc::new(Notify::new());
    *lock(&h1.cancel_gate) = Some(Arc::clone(&gate1));
    s1.send_payload(client_frame::Payload::Append(AudioAppend {
        utterance_generation: 1,
        pcm: Bytes::from(vec![1u8; PCM_16K_20MS_BYTES]),
        sample_offset: 0,
    }))
    .await;
    wait_until(|| h1.snapshot().0 == 1).await;
    s1.half_close();
    wait_until(|| h1.snapshot().3 == vec![1]).await;
    h1.emit(RealtimeBackendEvent::Error(RealtimeBackendError::fatal(
        ErrorCode::EngineFailure,
        "engine crashed",
    )))
    .await;
    tokio::time::sleep(Duration::from_millis(10)).await;
    gate1.notify_waiters();
    assert!(matches!(
        s1.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Error(e)) if e.fatal && e.code == ErrorCode::EngineFailure as i32
    ));
    assert!(matches!(
        s1.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Closed(c)) if c.reason == CloseReason::EngineError as i32
    ));

    // (b) Backend event stream closes during uncommitted cancel on half-close.
    let mut s2 = LocalSession::start(&harness.driver);
    s2.open("hc-closed-rx").bounded().await;
    let h2 = harness.backend.wait_handle("hc-closed-rx").bounded().await;
    let gate2 = Arc::new(Notify::new());
    *lock(&h2.cancel_gate) = Some(Arc::clone(&gate2));
    s2.send_payload(client_frame::Payload::Append(AudioAppend {
        utterance_generation: 1,
        pcm: Bytes::from(vec![1u8; PCM_16K_20MS_BYTES]),
        sample_offset: 0,
    }))
    .await;
    wait_until(|| h2.snapshot().0 == 1).await;
    s2.half_close();
    wait_until(|| h2.snapshot().3 == vec![1]).await;
    h2.close_events();
    tokio::time::sleep(Duration::from_millis(10)).await;
    gate2.notify_waiters();
    assert!(matches!(
        s2.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Error(e)) if e.fatal && e.code == ErrorCode::EngineFailure as i32
    ));
    assert!(matches!(
        s2.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Closed(c)) if c.reason == CloseReason::EngineError as i32
    ));
    wait_zero(harness.driver.accounting()).await;
}

#[tokio::test]
async fn stashed_generation_error_skips_failed_pending_commit_and_records_duration() {
    let harness = DriverHarness::new(
        MockBackend::new(default_caps(1)),
        RealtimeDriverConfig {
            max_pending_commits: 2,
            backend_close_timeout: Duration::from_secs(2),
            ..Default::default()
        },
    );
    let mut s = LocalSession::start(&harness.driver);
    s.open("skip-failed").bounded().await;
    let handle = harness.backend.wait_handle("skip-failed").bounded().await;

    for (gen, item) in [(1, "i1"), (2, "i2"), (3, "i3")] {
        s.send_payload(client_frame::Payload::Append(AudioAppend {
            utterance_generation: gen,
            pcm: Bytes::from(vec![gen as u8; PCM_16K_20MS_BYTES]),
            sample_offset: 0,
        }))
        .await;
        s.send_payload(client_frame::Payload::Commit(CommitUtterance {
            utterance_generation: gen,
            item_id: item.to_string(),
            total_samples: PCM_16K_20MS_SAMPLES,
        }))
        .await;
        assert!(matches!(
            s.recv_frame().bounded().await.unwrap().payload,
            Some(server_frame::Payload::Committed(c)) if c.utterance_generation == gen
        ));
    }
    assert_eq!(handle.committed_generations(), vec![1]);

    let cancel_gate = Arc::new(Notify::new());
    *lock(&handle.cancel_gate) = Some(Arc::clone(&cancel_gate));
    s.send_payload(client_frame::Payload::Cancel(CancelUtterance {
        utterance_generation: 1,
        reason: "cancel-1".to_string(),
    }))
    .await;
    wait_until(|| handle.snapshot().3 == vec![1]).await;
    handle
        .emit(RealtimeBackendEvent::Error(
            RealtimeBackendError::non_fatal(ErrorCode::EngineFailure, "gen 2 failed", Some(2)),
        ))
        .await;
    tokio::time::sleep(Duration::from_millis(15)).await;
    cancel_gate.notify_waiters();

    assert!(matches!(
        s.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Error(e))
            if !e.fatal && e.code == ErrorCode::Cancelled as i32 && e.utterance_generation == Some(1)
    ));
    assert!(matches!(
        s.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Error(e))
            if !e.fatal
                && e.code == ErrorCode::EngineFailure as i32
                && e.utterance_generation == Some(2)
    ));
    wait_until(|| handle.committed_generations() == vec![1, 3]).await;
    handle
        .emit(RealtimeBackendEvent::Final(RealtimeFinalEvent {
            utterance_generation: 3,
            item_id: "i3".to_string(),
            text: "gen-3".to_string(),
            engine_request_id: "e3".to_string(),
            submission_ordinal: 1,
            usage: TranscriptUsage::default(),
            detected_language: None,
        }))
        .await;
    assert!(matches!(
        s.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Final(f)) if f.utterance_generation == 3
    ));
    drop(s);
    wait_zero(harness.driver.accounting()).await;

    let body = harness.metrics.render(Snapshot {
        active: 0,
        state: Some(ServicerState::Serving),
        realtime: Some(harness.driver.accounting().snapshot()),
    });
    assert!(
        body.contains(&format!(
            "{}_count{{model=\"{MODEL}\",wire=\"vllm\"}} 3",
            names::REALTIME_UTTERANCE_DURATION_SECONDS
        )),
        "all 3 committed utterances (including queued gen 2 failure) must record duration:\n{body}"
    );
}

#[tokio::test]
async fn non_fatal_backend_error_does_not_extend_idle_deadline() {
    let mut caps = default_caps(1);
    caps.limits.idle_timeout_ms = 80;
    let harness = DriverHarness::new(MockBackend::new(caps), RealtimeDriverConfig::default());
    let mut s = LocalSession::start(&harness.driver);
    s.open("idle-err").bounded().await;
    let handle = harness.backend.wait_handle("idle-err").bounded().await;

    let started = tokio::time::Instant::now();
    let mut interval = tokio::time::interval(Duration::from_millis(25));
    let deadline = tokio::time::Instant::now() + Duration::from_millis(400);
    loop {
        tokio::select! {
            _ = interval.tick() => {
                let _ = handle.try_emit(RealtimeBackendEvent::Error(
                    RealtimeBackendError::non_fatal(ErrorCode::EngineFailure, "notice", None),
                ));
            }
            frame = s.recv_frame() => {
                match frame.expect("frame").payload {
                    Some(server_frame::Payload::Closed(c))
                        if c.reason == CloseReason::IdleTimeout as i32 => break,
                    Some(server_frame::Payload::Error(e)) if !e.fatal => {}
                    other => panic!("unexpected frame: {other:?}"),
                }
            }
            () = tokio::time::sleep_until(deadline) => {
                panic!("idle timeout was extended past 400ms by non-fatal backend errors");
            }
        }
    }
    assert!(started.elapsed() < Duration::from_millis(350));
    wait_zero(harness.driver.accounting()).await;
}

#[tokio::test]
async fn teardown_continues_cancelling_remaining_generations_after_non_timeout_error() {
    let harness = DriverHarness::new(
        MockBackend::new(default_caps(1)),
        RealtimeDriverConfig::default(),
    );
    let mut s = LocalSession::start(&harness.driver);
    s.open("teardown-cont").bounded().await;
    let handle = harness.backend.wait_handle("teardown-cont").bounded().await;

    for (gen, item) in [(1, "i1"), (2, "i2")] {
        s.send_payload(client_frame::Payload::Append(AudioAppend {
            utterance_generation: gen,
            pcm: Bytes::from(vec![gen as u8; PCM_16K_20MS_BYTES]),
            sample_offset: 0,
        }))
        .await;
        s.send_payload(client_frame::Payload::Commit(CommitUtterance {
            utterance_generation: gen,
            item_id: item.to_string(),
            total_samples: PCM_16K_20MS_SAMPLES,
        }))
        .await;
        let _ = s.recv_frame().bounded().await.unwrap();
    }
    *lock(&handle.fail_cancel) = Some((ErrorCode::EngineFailure, "rejected".to_string(), false));
    s.send_payload(client_frame::Payload::Close(CloseSession {
        reason: CloseReason::ClientRequested as i32,
        message: "bye".to_string(),
    }))
    .await;
    assert!(matches!(
        s.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Closed(c)) if c.reason == CloseReason::ClientRequested as i32
    ));
    wait_zero(harness.driver.accounting()).await;
    assert_eq!(handle.snapshot().3, vec![1, 2]);
    assert_eq!(handle.snapshot().4, Some(CloseReason::ClientRequested));
}

#[tokio::test]
async fn audio_credits_sideband_frees_buffer_when_transcript_stash_is_full() {
    let credits = RealtimeAudioCredits::new(2);
    assert!(credits.record(1, 100, 10));
    assert!(credits.record(1, 200, 20));
    assert!(credits.record(2, 50, 5));
    assert!(
        !credits.record(3, 10, 1),
        "distinct generations are bounded"
    );
    assert_eq!(credits.drain(), vec![(1, 300, 30), (2, 50, 5)]);

    let mut caps = default_caps(1);
    caps.limits.max_buffered_bytes = PCM_16K_20MS_BYTES as u64;
    let harness = DriverHarness::new(
        MockBackend::new(caps),
        RealtimeDriverConfig {
            outbound_capacity: 1,
            backend_event_capacity: 1,
            ..Default::default()
        },
    );
    let mut s = LocalSession::start(&harness.driver);
    s.open("sideband-1").bounded().await;
    let handle = harness.backend.wait_handle("sideband-1").bounded().await;

    let append_gate = Arc::new(Notify::new());
    *lock(&handle.append_gate) = Some(Arc::clone(&append_gate));
    let entered = handle.append_entered.notified();
    s.send_payload(client_frame::Payload::Append(AudioAppend {
        utterance_generation: 1,
        pcm: Bytes::from(vec![1u8; PCM_16K_20MS_BYTES]),
        sample_offset: 0,
    }))
    .await;
    entered.bounded().await;

    // Fill outbound (1), stashed_events (4), and event_rx (1) with partials.
    for seq in 1..=6u64 {
        handle
            .emit(RealtimeBackendEvent::Partial(RealtimePartialEvent {
                utterance_generation: 1,
                kind: PartialKind::StableDelta,
                text: format!("p{seq}"),
                engine_request_id: "e1".to_string(),
                submission_ordinal: seq,
                audio_end_ms: 10,
                token_count: 1,
            }))
            .bounded()
            .await;
    }
    tokio::time::sleep(Duration::from_millis(15)).await;
    assert!(
        !handle.try_emit(RealtimeBackendEvent::AudioConsumed {
            utterance_generation: 1,
            bytes: PCM_16K_20MS_BYTES as u64,
            audio_ms: 20,
        }),
        "event channel and stash must both be full"
    );

    *lock(&handle.append_gate) = None;
    append_gate.notify_waiters();
    tokio::time::sleep(Duration::from_millis(10)).await;

    assert!(handle
        .audio_credits
        .record(1, PCM_16K_20MS_BYTES as u64, 20));
    s.send_payload(client_frame::Payload::Append(AudioAppend {
        utterance_generation: 1,
        pcm: Bytes::from(vec![2u8; PCM_16K_20MS_BYTES]),
        sample_offset: PCM_16K_20MS_SAMPLES,
    }))
    .await;
    s.send_payload(client_frame::Payload::Commit(CommitUtterance {
        utterance_generation: 1,
        item_id: "i1".to_string(),
        total_samples: PCM_16K_20MS_SAMPLES * 2,
    }))
    .await;

    let mut saw_committed = false;
    while !saw_committed {
        match s.recv_frame().bounded().await.unwrap().payload {
            Some(server_frame::Payload::Committed(c))
                if c.utterance_generation == 1 && c.total_samples == PCM_16K_20MS_SAMPLES * 2 =>
            {
                saw_committed = true;
            }
            Some(server_frame::Payload::Partial(_)) => {}
            other => panic!("unexpected frame: {other:?}"),
        }
    }
    drop(s);
    wait_zero(harness.driver.accounting()).await;
}

#[tokio::test]
async fn fatal_error_and_closed_event_stream_interrupt_pending_backend_io() {
    let harness = DriverHarness::new(
        MockBackend::new(default_caps(2)),
        RealtimeDriverConfig::default(),
    );

    // (a) Fatal backend error interrupts blocked append_audio.
    let mut s1 = LocalSession::start(&harness.driver);
    s1.open("io-fatal").bounded().await;
    let h1 = harness.backend.wait_handle("io-fatal").bounded().await;
    *lock(&h1.append_gate) = Some(Arc::new(Notify::new()));
    let entered1 = h1.append_entered.notified();
    s1.send_payload(client_frame::Payload::Append(AudioAppend {
        utterance_generation: 1,
        pcm: Bytes::from(vec![1u8; PCM_16K_20MS_BYTES]),
        sample_offset: 0,
    }))
    .await;
    entered1.bounded().await;
    h1.emit(RealtimeBackendEvent::Error(RealtimeBackendError::fatal(
        ErrorCode::EngineFailure,
        "fatal during append",
    )))
    .await;
    assert!(matches!(
        s1.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Error(e)) if e.fatal && e.code == ErrorCode::EngineFailure as i32
    ));
    assert!(matches!(
        s1.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Closed(c)) if c.reason == CloseReason::EngineError as i32
    ));

    // (b) Closed event channel interrupts blocked commit_utterance.
    let mut s2 = LocalSession::start(&harness.driver);
    s2.open("io-closed").bounded().await;
    let h2 = harness.backend.wait_handle("io-closed").bounded().await;
    s2.send_payload(client_frame::Payload::Append(AudioAppend {
        utterance_generation: 1,
        pcm: Bytes::from(vec![1u8; PCM_16K_20MS_BYTES]),
        sample_offset: 0,
    }))
    .await;
    *lock(&h2.commit_gate) = Some(Arc::new(Notify::new()));
    let entered2 = h2.commit_entered.notified();
    s2.send_payload(client_frame::Payload::Commit(CommitUtterance {
        utterance_generation: 1,
        item_id: "i1".to_string(),
        total_samples: PCM_16K_20MS_SAMPLES,
    }))
    .await;
    entered2.bounded().await;
    h2.close_events();
    assert!(matches!(
        s2.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Committed(c)) if c.utterance_generation == 1
    ));
    assert!(matches!(
        s2.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Error(e)) if e.fatal && e.code == ErrorCode::EngineFailure as i32
    ));
    assert!(matches!(
        s2.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Closed(c)) if c.reason == CloseReason::EngineError as i32
    ));
    wait_zero(harness.driver.accounting()).await;
}

#[tokio::test]
async fn audio_credits_notify_wakes_idle_and_io_blocked_session_under_shared_cap() {
    let harness = DriverHarness::new(
        MockBackend::new(default_caps(2)),
        RealtimeDriverConfig {
            outbound_capacity: 1,
            max_aggregate_buffered_bytes: Some(PCM_16K_20MS_BYTES as u64),
            ..Default::default()
        },
    );
    let mut sa = LocalSession::start(&harness.driver);
    sa.open("wake-a").bounded().await;
    let ha = harness.backend.wait_handle("wake-a").bounded().await;
    let mut sb = LocalSession::start(&harness.driver);
    sb.open("wake-b").bounded().await;

    sa.send_payload(client_frame::Payload::Append(AudioAppend {
        utterance_generation: 1,
        pcm: Bytes::from(vec![1u8; PCM_16K_20MS_BYTES]),
        sample_offset: 0,
    }))
    .await;
    wait_until(|| {
        harness.driver.accounting().snapshot().buffered_bytes == PCM_16K_20MS_BYTES as u64
    })
    .await;

    // Fill session A's outbound channel so `poll_events` is off while A sleeps idle.
    ha.emit(RealtimeBackendEvent::Partial(RealtimePartialEvent {
        utterance_generation: 1,
        kind: PartialKind::StableDelta,
        text: "hold".to_string(),
        engine_request_id: "e1".to_string(),
        submission_ordinal: 1,
        audio_end_ms: 10,
        token_count: 1,
    }))
    .await;
    tokio::time::sleep(Duration::from_millis(15)).await;

    // Zero-byte record is a no-op; non-zero credit must wake A and release the shared cap for B.
    assert!(ha.audio_credits.record(1, 0, 0));
    assert_eq!(
        harness.driver.accounting().snapshot().buffered_bytes,
        PCM_16K_20MS_BYTES as u64
    );
    assert!(ha.audio_credits.record(1, PCM_16K_20MS_BYTES as u64, 20));
    wait_until(|| harness.driver.accounting().snapshot().buffered_bytes == 0).await;

    sb.send_payload(client_frame::Payload::Append(AudioAppend {
        utterance_generation: 1,
        pcm: Bytes::from(vec![2u8; PCM_16K_20MS_BYTES]),
        sample_offset: 0,
    }))
    .await;
    sb.send_payload(client_frame::Payload::Commit(CommitUtterance {
        utterance_generation: 1,
        item_id: "ib".to_string(),
        total_samples: PCM_16K_20MS_SAMPLES,
    }))
    .await;
    assert!(matches!(
        sb.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Committed(c)) if c.item_id == "ib"
    ));

    // Also verify `call_backend_io` wakes on `audio_credits.record` while `append_audio` is stuck.
    drop((sa, sb));
    wait_zero(harness.driver.accounting()).await;

    let io_harness = DriverHarness::new(
        MockBackend::new(default_caps(1)),
        RealtimeDriverConfig {
            max_aggregate_buffered_bytes: Some(PCM_16K_20MS_BYTES as u64),
            ..Default::default()
        },
    );
    let mut sc = LocalSession::start(&io_harness.driver);
    sc.open("wake-c").bounded().await;
    let hc = io_harness.backend.wait_handle("wake-c").bounded().await;
    let gate = Arc::new(Notify::new());
    *lock(&hc.append_gate) = Some(Arc::clone(&gate));
    let entered = hc.append_entered.notified();
    sc.send_payload(client_frame::Payload::Append(AudioAppend {
        utterance_generation: 1,
        pcm: Bytes::from(vec![3u8; PCM_16K_20MS_BYTES]),
        sample_offset: 0,
    }))
    .await;
    entered.bounded().await;
    assert_eq!(
        io_harness.driver.accounting().snapshot().buffered_bytes,
        PCM_16K_20MS_BYTES as u64
    );
    assert!(hc.audio_credits.record(1, PCM_16K_20MS_BYTES as u64, 20));
    wait_until(|| io_harness.driver.accounting().snapshot().buffered_bytes == 0).await;
    drop(sc);
    wait_zero(io_harness.driver.accounting()).await;
}

#[tokio::test]
async fn parked_read_ahead_append_enforces_budgets_transfers_and_releases_on_discard() {
    // (a) Per-session cap rejects an over-budget read-ahead Append without releasing the gate.
    let mut tight_caps = default_caps(2);
    tight_caps.limits.max_buffered_bytes = PCM_16K_20MS_BYTES as u64;
    let tight = DriverHarness::new(
        MockBackend::new(tight_caps),
        RealtimeDriverConfig::default(),
    );
    let mut s1 = LocalSession::start(&tight.driver);
    s1.open("park-sess").bounded().await;
    let h1 = tight.backend.wait_handle("park-sess").bounded().await;
    *lock(&h1.append_gate) = Some(Arc::new(Notify::new()));
    let entered1 = h1.append_entered.notified();
    s1.send_payload(client_frame::Payload::Append(AudioAppend {
        utterance_generation: 1,
        pcm: Bytes::from(vec![1u8; PCM_16K_20MS_BYTES]),
        sample_offset: 0,
    }))
    .await;
    entered1.bounded().await;
    s1.send_payload(client_frame::Payload::Append(AudioAppend {
        utterance_generation: 1,
        pcm: Bytes::from(vec![2u8; PCM_16K_20MS_BYTES]),
        sample_offset: PCM_16K_20MS_SAMPLES,
    }))
    .await;
    assert!(matches!(
        s1.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Error(e)) if e.fatal && e.code == ErrorCode::BufferExceeded as i32
    ));
    assert!(matches!(
        s1.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Closed(c)) if c.reason == CloseReason::ProtocolError as i32
    ));
    wait_zero(tight.driver.accounting()).await;

    // (b) Validation ordering stays ahead of BufferExceeded (stale generation & bad sample_offset).
    for (bad_gen, bad_offset, expected_code) in [
        (99, 0, ErrorCode::StaleGeneration),
        (1, 999, ErrorCode::InvalidAudioData),
    ] {
        let mut s = LocalSession::start(&tight.driver);
        let sid = format!("park-val-{bad_gen}-{bad_offset}");
        s.open(&sid).bounded().await;
        let h = tight.backend.wait_handle(&sid).bounded().await;
        *lock(&h.append_gate) = Some(Arc::new(Notify::new()));
        let entered = h.append_entered.notified();
        s.send_payload(client_frame::Payload::Append(AudioAppend {
            utterance_generation: 1,
            pcm: Bytes::from(vec![1u8; PCM_16K_20MS_BYTES]),
            sample_offset: 0,
        }))
        .await;
        entered.bounded().await;
        s.send_payload(client_frame::Payload::Append(AudioAppend {
            utterance_generation: bad_gen,
            pcm: Bytes::from(vec![2u8; PCM_16K_20MS_BYTES]),
            sample_offset: bad_offset,
        }))
        .await;
        assert!(matches!(
            s.recv_frame().bounded().await.unwrap().payload,
            Some(server_frame::Payload::Error(e)) if e.fatal && e.code == expected_code as i32
        ));
        drop(s);
        wait_zero(tight.driver.accounting()).await;
    }

    // (c) Aggregate cap counts parked PCM, transfers without double-charge, and releases on cancel.
    let shared = DriverHarness::new(
        MockBackend::new(default_caps(2)),
        RealtimeDriverConfig {
            max_aggregate_buffered_bytes: Some((PCM_16K_20MS_BYTES * 2) as u64),
            ..Default::default()
        },
    );
    let mut sa = LocalSession::start(&shared.driver);
    sa.open("park-a").bounded().await;
    let ha = shared.backend.wait_handle("park-a").bounded().await;
    let gate_a = Arc::new(Notify::new());
    *lock(&ha.append_gate) = Some(Arc::clone(&gate_a));
    let entered_a = ha.append_entered.notified();
    sa.send_payload(client_frame::Payload::Append(AudioAppend {
        utterance_generation: 1,
        pcm: Bytes::from(vec![1u8; PCM_16K_20MS_BYTES]),
        sample_offset: 0,
    }))
    .await;
    entered_a.bounded().await;
    sa.send_payload(client_frame::Payload::Append(AudioAppend {
        utterance_generation: 1,
        pcm: Bytes::from(vec![2u8; PCM_16K_20MS_BYTES]),
        sample_offset: PCM_16K_20MS_SAMPLES,
    }))
    .await;
    wait_until(|| {
        shared.driver.accounting().snapshot().buffered_bytes == (PCM_16K_20MS_BYTES * 2) as u64
    })
    .await;

    let mut sb = LocalSession::start(&shared.driver);
    sb.open("park-b").bounded().await;
    sb.send_payload(client_frame::Payload::Append(AudioAppend {
        utterance_generation: 1,
        pcm: Bytes::from(vec![3u8; PCM_16K_20MS_BYTES]),
        sample_offset: 0,
    }))
    .await;
    assert!(matches!(
        sb.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Error(e)) if e.fatal && e.code == ErrorCode::BufferExceeded as i32
    ));
    assert!(matches!(
        sb.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Closed(c))
            if c.reason == CloseReason::SessionLimitExceeded as i32
    ));
    drop(sb);

    // Releasing A replays the parked append and transfers its reservation (no double-charge).
    *lock(&ha.append_gate) = None;
    gate_a.notify_waiters();
    wait_until(|| ha.snapshot().0 == 2).await;
    assert_eq!(
        shared.driver.accounting().snapshot().buffered_bytes,
        (PCM_16K_20MS_BYTES * 2) as u64
    );

    // Cancel frees everything, and superseding a parked append also frees its reservation.
    sa.send_payload(client_frame::Payload::Cancel(CancelUtterance {
        utterance_generation: 1,
        reason: "reset".to_string(),
    }))
    .await;
    let _ = sa.recv_frame().bounded().await.unwrap();
    wait_until(|| shared.driver.accounting().snapshot().buffered_bytes == 0).await;

    let gate_a2 = Arc::new(Notify::new());
    *lock(&ha.append_gate) = Some(gate_a2);
    let entered_a2 = ha.append_entered.notified();
    sa.send_payload(client_frame::Payload::Append(AudioAppend {
        utterance_generation: 2,
        pcm: Bytes::from(vec![4u8; PCM_16K_20MS_BYTES]),
        sample_offset: 0,
    }))
    .await;
    entered_a2.bounded().await;
    sa.send_payload(client_frame::Payload::Append(AudioAppend {
        utterance_generation: 2,
        pcm: Bytes::from(vec![5u8; PCM_16K_20MS_BYTES]),
        sample_offset: PCM_16K_20MS_SAMPLES,
    }))
    .await;
    wait_until(|| {
        shared.driver.accounting().snapshot().buffered_bytes == (PCM_16K_20MS_BYTES * 2) as u64
    })
    .await;
    sa.send_payload(client_frame::Payload::Cancel(CancelUtterance {
        utterance_generation: 2,
        reason: "drop-parked".to_string(),
    }))
    .await;
    assert!(matches!(
        sa.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Error(e))
            if !e.fatal && e.code == ErrorCode::Cancelled as i32 && e.utterance_generation == Some(2)
    ));
    assert_eq!(shared.driver.accounting().snapshot().buffered_bytes, 0);
    drop(sa);
    wait_zero(shared.driver.accounting()).await;
}

#[tokio::test]
async fn half_close_after_parked_commit_waits_for_append_and_preserves_commit() {
    let harness = DriverHarness::new(
        MockBackend::new(default_caps(2)),
        RealtimeDriverConfig::default(),
    );

    // (a) Append(1) blocked + Commit(1) + EOF must NOT discard Commit(1).
    let mut s1 = LocalSession::start(&harness.driver);
    s1.open("eof-commit-1").bounded().await;
    let h1 = harness.backend.wait_handle("eof-commit-1").bounded().await;
    let gate1 = Arc::new(Notify::new());
    *lock(&h1.append_gate) = Some(Arc::clone(&gate1));
    let entered1 = h1.append_entered.notified();
    s1.send_payload(client_frame::Payload::Append(AudioAppend {
        utterance_generation: 1,
        pcm: Bytes::from(vec![1u8; PCM_16K_20MS_BYTES]),
        sample_offset: 0,
    }))
    .await;
    entered1.bounded().await;
    s1.send_payload(client_frame::Payload::Commit(CommitUtterance {
        utterance_generation: 1,
        item_id: "i1".to_string(),
        total_samples: PCM_16K_20MS_SAMPLES,
    }))
    .await;
    s1.half_close();
    tokio::time::sleep(Duration::from_millis(25)).await;
    assert!(
        h1.snapshot().3.is_empty(),
        "EOF must wait behind buffered Commit(1)"
    );
    assert_eq!(harness.driver.accounting().snapshot().open_slots, 1);

    *lock(&h1.append_gate) = None;
    gate1.notify_waiters();
    assert!(matches!(
        s1.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Committed(c)) if c.utterance_generation == 1
    ));
    h1.emit(RealtimeBackendEvent::Final(RealtimeFinalEvent {
        utterance_generation: 1,
        item_id: "i1".to_string(),
        text: "kept".to_string(),
        engine_request_id: "e1".to_string(),
        submission_ordinal: 1,
        usage: TranscriptUsage::default(),
        detected_language: None,
    }))
    .await;
    assert!(matches!(
        s1.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Final(f)) if f.text == "kept"
    ));
    assert!(matches!(
        s1.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Closed(c))
            if c.reason == CloseReason::ClientHalfClose as i32
                && c.last_completed_generation == Some(1)
    ));

    // (b) Append(1) blocked + Commit(1) + Append(2) + EOF preserves gen 1 and cancels gen 2.
    let mut s2 = LocalSession::start(&harness.driver);
    s2.open("eof-commit-2").bounded().await;
    let h2 = harness.backend.wait_handle("eof-commit-2").bounded().await;
    let gate2 = Arc::new(Notify::new());
    *lock(&h2.append_gate) = Some(Arc::clone(&gate2));
    let entered2 = h2.append_entered.notified();
    s2.send_payload(client_frame::Payload::Append(AudioAppend {
        utterance_generation: 1,
        pcm: Bytes::from(vec![1u8; PCM_16K_20MS_BYTES]),
        sample_offset: 0,
    }))
    .await;
    entered2.bounded().await;
    s2.send_payload(client_frame::Payload::Commit(CommitUtterance {
        utterance_generation: 1,
        item_id: "i1".to_string(),
        total_samples: PCM_16K_20MS_SAMPLES,
    }))
    .await;
    s2.send_payload(client_frame::Payload::Append(AudioAppend {
        utterance_generation: 2,
        pcm: Bytes::from(vec![2u8; PCM_16K_20MS_BYTES]),
        sample_offset: 0,
    }))
    .await;
    s2.half_close();
    tokio::time::sleep(Duration::from_millis(20)).await;
    assert!(h2.snapshot().3.is_empty());

    *lock(&h2.append_gate) = None;
    gate2.notify_waiters();
    assert!(matches!(
        s2.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Committed(c)) if c.utterance_generation == 1
    ));
    wait_until(|| h2.snapshot().3 == vec![2]).await;
    h2.emit(RealtimeBackendEvent::Final(RealtimeFinalEvent {
        utterance_generation: 1,
        item_id: "i1".to_string(),
        text: "kept-2".to_string(),
        engine_request_id: "e1".to_string(),
        submission_ordinal: 1,
        usage: TranscriptUsage::default(),
        detected_language: None,
    }))
    .await;
    assert!(matches!(
        s2.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Final(f)) if f.text == "kept-2"
    ));
    assert!(matches!(
        s2.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Closed(c)) if c.reason == CloseReason::ClientHalfClose as i32
    ));
    wait_zero(harness.driver.accounting()).await;
}

#[tokio::test]
async fn superseded_commit_preserves_generation_transition_for_later_frames() {
    let harness = DriverHarness::new(
        MockBackend::new(default_caps(4)),
        RealtimeDriverConfig::default(),
    );

    // (a) Append(1) blocked + [Commit(1), Append(2), Cancel(1)] -> Cancelled(1), no Committed(1),
    // and Append(2) + Commit(2) succeed without STALE_GENERATION (gen 1 gate stays locked).
    let mut s1 = LocalSession::start(&harness.driver);
    s1.open("sup-cancel-1").bounded().await;
    let h1 = harness.backend.wait_handle("sup-cancel-1").bounded().await;
    lock(&h1.append_gates_by_gen).insert(1, Arc::new(Notify::new()));
    let entered1 = h1.append_entered.notified();
    s1.send_payload(client_frame::Payload::Append(AudioAppend {
        utterance_generation: 1,
        pcm: Bytes::from(vec![1u8; PCM_16K_20MS_BYTES]),
        sample_offset: 0,
    }))
    .await;
    entered1.bounded().await;
    s1.send_payload(client_frame::Payload::Commit(CommitUtterance {
        utterance_generation: 1,
        item_id: "i1".to_string(),
        total_samples: PCM_16K_20MS_SAMPLES,
    }))
    .await;
    s1.send_payload(client_frame::Payload::Append(AudioAppend {
        utterance_generation: 2,
        pcm: Bytes::from(vec![2u8; PCM_16K_20MS_BYTES]),
        sample_offset: 0,
    }))
    .await;
    s1.send_payload(client_frame::Payload::Cancel(CancelUtterance {
        utterance_generation: 1,
        reason: "drop-gen-1".to_string(),
    }))
    .await;
    assert!(matches!(
        s1.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Error(e))
            if !e.fatal && e.code == ErrorCode::Cancelled as i32 && e.utterance_generation == Some(1)
    ));
    s1.send_payload(client_frame::Payload::Commit(CommitUtterance {
        utterance_generation: 2,
        item_id: "i2".to_string(),
        total_samples: PCM_16K_20MS_SAMPLES,
    }))
    .await;
    assert!(matches!(
        s1.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Committed(c)) if c.utterance_generation == 2
    ));
    assert_eq!(h1.committed_generations(), vec![2]);

    // (b) Append(1) blocked + [Commit(1), Append(2), Commit(2), Cancel(1)] keeps wire order:
    // Committed(2) precedes Cancelled(1), with no spurious Committed(1).
    let mut s2 = LocalSession::start(&harness.driver);
    s2.open("sup-cancel-2").bounded().await;
    let h2 = harness.backend.wait_handle("sup-cancel-2").bounded().await;
    lock(&h2.append_gates_by_gen).insert(1, Arc::new(Notify::new()));
    let entered2 = h2.append_entered.notified();
    s2.send_payload(client_frame::Payload::Append(AudioAppend {
        utterance_generation: 1,
        pcm: Bytes::from(vec![1u8; PCM_16K_20MS_BYTES]),
        sample_offset: 0,
    }))
    .await;
    entered2.bounded().await;
    s2.send_payload(client_frame::Payload::Commit(CommitUtterance {
        utterance_generation: 1,
        item_id: "i1".to_string(),
        total_samples: PCM_16K_20MS_SAMPLES,
    }))
    .await;
    s2.send_payload(client_frame::Payload::Append(AudioAppend {
        utterance_generation: 2,
        pcm: Bytes::from(vec![2u8; PCM_16K_20MS_BYTES]),
        sample_offset: 0,
    }))
    .await;
    s2.send_payload(client_frame::Payload::Commit(CommitUtterance {
        utterance_generation: 2,
        item_id: "i2".to_string(),
        total_samples: PCM_16K_20MS_SAMPLES,
    }))
    .await;
    s2.send_payload(client_frame::Payload::Cancel(CancelUtterance {
        utterance_generation: 1,
        reason: "drop-1".to_string(),
    }))
    .await;
    assert!(matches!(
        s2.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Committed(c)) if c.utterance_generation == 2
    ));
    assert!(matches!(
        s2.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Error(e))
            if !e.fatal && e.code == ErrorCode::Cancelled as i32 && e.utterance_generation == Some(1)
    ));
    assert_eq!(h2.committed_generations(), vec![2]);

    // (c) Append(1) blocked + [Commit(1), Append(2), Clear(1)] -> Cleared(1, next=2), gen 2 kept.
    let mut s3 = LocalSession::start(&harness.driver);
    s3.open("sup-clear-1").bounded().await;
    let h3 = harness.backend.wait_handle("sup-clear-1").bounded().await;
    lock(&h3.append_gates_by_gen).insert(1, Arc::new(Notify::new()));
    let entered3 = h3.append_entered.notified();
    s3.send_payload(client_frame::Payload::Append(AudioAppend {
        utterance_generation: 1,
        pcm: Bytes::from(vec![1u8; PCM_16K_20MS_BYTES]),
        sample_offset: 0,
    }))
    .await;
    entered3.bounded().await;
    s3.send_payload(client_frame::Payload::Commit(CommitUtterance {
        utterance_generation: 1,
        item_id: "i1".to_string(),
        total_samples: PCM_16K_20MS_SAMPLES,
    }))
    .await;
    s3.send_payload(client_frame::Payload::Append(AudioAppend {
        utterance_generation: 2,
        pcm: Bytes::from(vec![2u8; PCM_16K_20MS_BYTES]),
        sample_offset: 0,
    }))
    .await;
    s3.send_payload(client_frame::Payload::Clear(ClearUtterance {
        utterance_generation: 1,
    }))
    .await;
    assert!(matches!(
        s3.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Cleared(c))
            if c.utterance_generation == 1 && c.next_generation == 2
    ));
    s3.send_payload(client_frame::Payload::Commit(CommitUtterance {
        utterance_generation: 2,
        item_id: "i2".to_string(),
        total_samples: PCM_16K_20MS_SAMPLES,
    }))
    .await;
    assert!(matches!(
        s3.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Committed(c)) if c.utterance_generation == 2
    ));

    // (d) Append(1) blocked + [Commit(1), Append(2), Clear(2)] -> Cleared(2, next=3), gen 3 works.
    let mut s4 = LocalSession::start(&harness.driver);
    s4.open("sup-clear-2").bounded().await;
    let h4 = harness.backend.wait_handle("sup-clear-2").bounded().await;
    let gate4 = Arc::new(Notify::new());
    *lock(&h4.append_gate) = Some(gate4);
    let entered4 = h4.append_entered.notified();
    s4.send_payload(client_frame::Payload::Append(AudioAppend {
        utterance_generation: 1,
        pcm: Bytes::from(vec![1u8; PCM_16K_20MS_BYTES]),
        sample_offset: 0,
    }))
    .await;
    entered4.bounded().await;
    s4.send_payload(client_frame::Payload::Commit(CommitUtterance {
        utterance_generation: 1,
        item_id: "i1".to_string(),
        total_samples: PCM_16K_20MS_SAMPLES,
    }))
    .await;
    s4.send_payload(client_frame::Payload::Append(AudioAppend {
        utterance_generation: 2,
        pcm: Bytes::from(vec![2u8; PCM_16K_20MS_BYTES]),
        sample_offset: 0,
    }))
    .await;
    s4.send_payload(client_frame::Payload::Clear(ClearUtterance {
        utterance_generation: 2,
    }))
    .await;
    assert!(matches!(
        s4.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Cleared(c))
            if c.utterance_generation == 2 && c.next_generation == 3
    ));
    *lock(&h4.append_gate) = None;
    s4.send_payload(client_frame::Payload::Append(AudioAppend {
        utterance_generation: 3,
        pcm: Bytes::from(vec![3u8; PCM_16K_20MS_BYTES]),
        sample_offset: 0,
    }))
    .await;
    s4.send_payload(client_frame::Payload::Commit(CommitUtterance {
        utterance_generation: 3,
        item_id: "i3".to_string(),
        total_samples: PCM_16K_20MS_SAMPLES,
    }))
    .await;
    assert!(matches!(
        s4.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Committed(c)) if c.utterance_generation == 3
    ));
    drop((s1, s2, s3, s4));
    wait_zero(harness.driver.accounting()).await;
}

#[tokio::test]
async fn already_buffered_cancel_interrupts_subsequent_blocked_append_without_timeout() {
    let harness = DriverHarness::new(
        MockBackend::new(default_caps(1)),
        RealtimeDriverConfig {
            backend_io_timeout: Duration::from_millis(80),
            ..Default::default()
        },
    );
    let mut s = LocalSession::start(&harness.driver);
    s.open("buffered-cancel").bounded().await;
    let handle = harness
        .backend
        .wait_handle("buffered-cancel")
        .bounded()
        .await;

    s.send_payload(client_frame::Payload::Append(AudioAppend {
        utterance_generation: 1,
        pcm: Bytes::from(vec![1u8; PCM_16K_20MS_BYTES]),
        sample_offset: 0,
    }))
    .await;
    let commit_gate = Arc::new(Notify::new());
    *lock(&handle.commit_gate) = Some(Arc::clone(&commit_gate));
    let commit_entered = handle.commit_entered.notified();
    s.send_payload(client_frame::Payload::Commit(CommitUtterance {
        utterance_generation: 1,
        item_id: "i1".to_string(),
        total_samples: PCM_16K_20MS_SAMPLES,
    }))
    .await;
    commit_entered.bounded().await;
    assert!(matches!(
        s.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Committed(c)) if c.utterance_generation == 1
    ));

    // Park Append(2) and Cancel(2) while commit_utterance(1) is blocked; keep append_gate locked.
    let append_gate = Arc::new(Notify::new());
    *lock(&handle.append_gate) = Some(append_gate);
    s.send_payload(client_frame::Payload::Append(AudioAppend {
        utterance_generation: 2,
        pcm: Bytes::from(vec![2u8; PCM_16K_20MS_BYTES]),
        sample_offset: 0,
    }))
    .await;
    s.send_payload(client_frame::Payload::Cancel(CancelUtterance {
        utterance_generation: 2,
        reason: "already-queued".to_string(),
    }))
    .await;
    wait_until(|| {
        harness.driver.accounting().snapshot().buffered_bytes == (PCM_16K_20MS_BYTES * 2) as u64
    })
    .await;

    *lock(&handle.commit_gate) = None;
    commit_gate.notify_waiters();
    assert!(matches!(
        s.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Error(e))
            if !e.fatal && e.code == ErrorCode::Cancelled as i32 && e.utterance_generation == Some(2)
    ));
    assert_eq!(
        harness.driver.accounting().snapshot().processing_utterances,
        1
    );
    assert_eq!(
        harness.driver.accounting().snapshot().buffered_bytes,
        PCM_16K_20MS_BYTES as u64
    );

    handle
        .emit(RealtimeBackendEvent::Final(RealtimeFinalEvent {
            utterance_generation: 1,
            item_id: "i1".to_string(),
            text: "gen-1".to_string(),
            engine_request_id: "e1".to_string(),
            submission_ordinal: 1,
            usage: TranscriptUsage::default(),
            detected_language: None,
        }))
        .await;
    assert!(matches!(
        s.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Final(f)) if f.text == "gen-1"
    ));

    *lock(&handle.append_gate) = None;
    s.send_payload(client_frame::Payload::Append(AudioAppend {
        utterance_generation: 3,
        pcm: Bytes::from(vec![3u8; PCM_16K_20MS_BYTES]),
        sample_offset: 0,
    }))
    .await;
    s.send_payload(client_frame::Payload::Commit(CommitUtterance {
        utterance_generation: 3,
        item_id: "i3".to_string(),
        total_samples: PCM_16K_20MS_SAMPLES,
    }))
    .await;
    assert!(matches!(
        s.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Committed(c)) if c.utterance_generation == 3
    ));
    drop(s);
    wait_zero(harness.driver.accounting()).await;
}

#[tokio::test]
async fn fatal_preflight_drops_unpolled_append_future_before_backend_close() {
    let harness = DriverHarness::new(
        MockBackend::new(default_caps(1)),
        RealtimeDriverConfig {
            outbound_capacity: 1,
            close_flush_timeout: Duration::from_millis(20),
            ..Default::default()
        },
    );
    let mut s = LocalSession::start(&harness.driver);
    s.open("preflight-drop").bounded().await;
    let handle = harness
        .backend
        .wait_handle("preflight-drop")
        .bounded()
        .await;

    // Fill outbound so `drive()` pauses `event_rx.recv()`, then close `events` before `Append(1)`.
    handle
        .emit(RealtimeBackendEvent::Partial(RealtimePartialEvent {
            utterance_generation: 1,
            kind: PartialKind::StableDelta,
            text: "hold".to_string(),
            engine_request_id: "e1".to_string(),
            submission_ordinal: 1,
            audio_end_ms: 0,
            token_count: 1,
        }))
        .await;
    tokio::time::sleep(Duration::from_millis(10)).await;
    handle.close_events();

    s.send_payload(client_frame::Payload::Append(AudioAppend {
        utterance_generation: 1,
        pcm: Bytes::from(vec![1u8; PCM_16K_20MS_BYTES]),
        sample_offset: 0,
    }))
    .await;
    wait_zero(harness.driver.accounting()).await;
    assert_eq!(
        handle.cancel_observed_live_appends.load(Ordering::Acquire),
        0,
        "unpolled append future must be dropped before cancel_utterance / teardown"
    );
    assert_eq!(
        handle.close_observed_live_appends.load(Ordering::Acquire),
        0,
        "unpolled append future must be dropped before close"
    );
    assert_eq!(handle.append_live_futures.load(Ordering::Acquire), 0);

    assert!(matches!(
        s.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Partial(p)) if p.text == "hold"
    ));
    assert!(matches!(
        s.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Error(e)) if e.fatal && e.code == ErrorCode::EngineFailure as i32
    ));
    assert!(matches!(
        s.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Closed(c)) if c.reason == CloseReason::EngineError as i32
    ));
}

#[tokio::test]
async fn projected_commits_stay_fifo_after_mid_io_final() {
    let harness = DriverHarness::new(
        MockBackend::new(default_caps(1)),
        RealtimeDriverConfig {
            max_pending_commits: 1,
            ..Default::default()
        },
    );
    let mut s = LocalSession::start(&harness.driver);
    s.open("fifo-proj").bounded().await;
    let handle = harness.backend.wait_handle("fifo-proj").bounded().await;

    for (gen, item) in [(1, "i1"), (2, "i2")] {
        s.send_payload(client_frame::Payload::Append(AudioAppend {
            utterance_generation: gen,
            pcm: Bytes::from(vec![gen as u8; PCM_16K_20MS_BYTES]),
            sample_offset: 0,
        }))
        .await;
        s.send_payload(client_frame::Payload::Commit(CommitUtterance {
            utterance_generation: gen,
            item_id: item.to_string(),
            total_samples: PCM_16K_20MS_SAMPLES,
        }))
        .await;
        assert!(matches!(
            s.recv_frame().bounded().await.unwrap().payload,
            Some(server_frame::Payload::Committed(c)) if c.utterance_generation == gen
        ));
    }

    let gate3 = Arc::new(Notify::new());
    lock(&handle.append_gates_by_gen).insert(3, Arc::clone(&gate3));
    let entered3 = handle.append_entered.notified();
    s.send_payload(client_frame::Payload::Append(AudioAppend {
        utterance_generation: 3,
        pcm: Bytes::from(vec![3u8; PCM_16K_20MS_BYTES]),
        sample_offset: 0,
    }))
    .await;
    entered3.bounded().await;

    // Mid-I/O Final(1) empties `in_flight` while gen 2 remains queued.
    handle
        .emit(RealtimeBackendEvent::Final(RealtimeFinalEvent {
            utterance_generation: 1,
            item_id: "i1".to_string(),
            text: "gen-1".to_string(),
            engine_request_id: "e1".to_string(),
            submission_ordinal: 1,
            usage: TranscriptUsage::default(),
            detected_language: None,
        }))
        .await;
    assert!(matches!(
        s.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Final(f)) if f.utterance_generation == 1
    ));

    // Send Commit(3), Clear(2), Append(4), Commit(4), Append(5) while Append(3) is blocked.
    s.send_payload(client_frame::Payload::Commit(CommitUtterance {
        utterance_generation: 3,
        item_id: "i3".to_string(),
        total_samples: PCM_16K_20MS_SAMPLES,
    }))
    .await;
    s.send_payload(client_frame::Payload::Clear(ClearUtterance {
        utterance_generation: 2,
    }))
    .await;
    s.send_payload(client_frame::Payload::Append(AudioAppend {
        utterance_generation: 4,
        pcm: Bytes::from(vec![4u8; PCM_16K_20MS_BYTES]),
        sample_offset: 0,
    }))
    .await;
    s.send_payload(client_frame::Payload::Commit(CommitUtterance {
        utterance_generation: 4,
        item_id: "i4".to_string(),
        total_samples: PCM_16K_20MS_SAMPLES,
    }))
    .await;
    s.send_payload(client_frame::Payload::Append(AudioAppend {
        utterance_generation: 5,
        pcm: Bytes::from(vec![5u8; PCM_16K_20MS_BYTES]),
        sample_offset: 0,
    }))
    .await;
    // Wait until Append(5) has been read and reserved (gens 2, 3, 4, 5 = 4 chunks).
    wait_until(|| {
        harness.driver.accounting().snapshot().buffered_bytes == (PCM_16K_20MS_BYTES * 4) as u64
    })
    .await;

    lock(&handle.append_gates_by_gen).remove(&3);
    gate3.notify_waiters();
    assert!(matches!(
        s.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Committed(c)) if c.utterance_generation == 3
    ));
    assert!(matches!(
        s.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Cleared(c))
            if c.utterance_generation == 2 && c.next_generation == 4
    ));
    assert!(matches!(
        s.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Committed(c)) if c.utterance_generation == 4
    ));
    drop(s);
    wait_zero(harness.driver.accounting()).await;
}

#[tokio::test]
async fn event_fencing_uses_projected_state_and_ignores_empty_commit_and_future_clear() {
    let mut caps = default_caps(1);
    caps.limits.max_buffered_bytes = (PCM_16K_20MS_BYTES * 2) as u64;
    let harness = DriverHarness::new(MockBackend::new(caps), RealtimeDriverConfig::default());
    let mut s = LocalSession::start(&harness.driver);
    s.open("fence-empty").bounded().await;
    let handle = harness.backend.wait_handle("fence-empty").bounded().await;

    s.send_payload(client_frame::Payload::Append(AudioAppend {
        utterance_generation: 1,
        pcm: Bytes::from(vec![1u8; PCM_16K_20MS_BYTES]),
        sample_offset: 0,
    }))
    .await;
    s.send_payload(client_frame::Payload::Commit(CommitUtterance {
        utterance_generation: 1,
        item_id: "i1".to_string(),
        total_samples: PCM_16K_20MS_SAMPLES,
    }))
    .await;
    assert!(matches!(
        s.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Committed(c)) if c.utterance_generation == 1
    ));

    let gate2 = Arc::new(Notify::new());
    lock(&handle.append_gates_by_gen).insert(2, Arc::clone(&gate2));
    let entered2 = handle.append_entered.notified();
    s.send_payload(client_frame::Payload::Append(AudioAppend {
        utterance_generation: 2,
        pcm: Bytes::from(vec![2u8; PCM_16K_20MS_BYTES]),
        sample_offset: 0,
    }))
    .await;
    entered2.bounded().await;

    s.send_payload(client_frame::Payload::Commit(CommitUtterance {
        utterance_generation: 2,
        item_id: "i2".to_string(),
        total_samples: PCM_16K_20MS_SAMPLES,
    }))
    .await;
    s.send_payload(client_frame::Payload::Commit(CommitUtterance {
        utterance_generation: 3,
        item_id: "i3-empty".to_string(),
        total_samples: 0,
    }))
    .await;
    s.send_payload(client_frame::Payload::Clear(ClearUtterance {
        utterance_generation: 4,
    }))
    .await;
    tokio::time::sleep(Duration::from_millis(15)).await;

    // Empty Commit(3) does not advance active_gen, so Clear(4) is future and must NOT fence Final(1).
    handle
        .emit(RealtimeBackendEvent::Final(RealtimeFinalEvent {
            utterance_generation: 1,
            item_id: "i1".to_string(),
            text: "gen-1".to_string(),
            engine_request_id: "e1".to_string(),
            submission_ordinal: 1,
            usage: TranscriptUsage::default(),
            detected_language: None,
        }))
        .await;
    assert!(matches!(
        s.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Final(f)) if f.utterance_generation == 1
    ));
    assert_eq!(
        harness.driver.accounting().snapshot().buffered_bytes,
        PCM_16K_20MS_BYTES as u64
    );

    // Append(3) now fits in the two-chunk cap (gens 2 and 3).
    s.send_payload(client_frame::Payload::Append(AudioAppend {
        utterance_generation: 3,
        pcm: Bytes::from(vec![3u8; PCM_16K_20MS_BYTES]),
        sample_offset: 0,
    }))
    .await;
    wait_until(|| {
        harness.driver.accounting().snapshot().buffered_bytes == (PCM_16K_20MS_BYTES * 2) as u64
    })
    .await;

    lock(&handle.append_gates_by_gen).remove(&2);
    gate2.notify_waiters();
    assert!(matches!(
        s.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Committed(c)) if c.utterance_generation == 2
    ));
    assert!(matches!(
        s.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Error(e))
            if !e.fatal && e.code == ErrorCode::EmptyCommit as i32 && e.utterance_generation == Some(3)
    ));
    assert!(matches!(
        s.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Error(e))
            if !e.fatal
                && e.code == ErrorCode::StaleGeneration as i32
                && e.utterance_generation == Some(4)
    ));
    drop(s);
    wait_zero(harness.driver.accounting()).await;
}

#[tokio::test]
async fn superseded_commit_keeps_intervening_invalid_cancel_stale_in_wire_order() {
    let harness = DriverHarness::new(
        MockBackend::new(default_caps(2)),
        RealtimeDriverConfig::default(),
    );

    // (a) Append(1) blocked + [Commit(1), Cancel(3), Clear(2)] followed by Append(3):
    // Cancel(3) stays invalid (STALE_GENERATION) in wire order, Clear(2) runs once -> next_gen=3.
    let mut s1 = LocalSession::start(&harness.driver);
    s1.open("wire-order-1").bounded().await;
    let h1 = harness.backend.wait_handle("wire-order-1").bounded().await;
    lock(&h1.append_gates_by_gen).insert(1, Arc::new(Notify::new()));
    let entered1 = h1.append_entered.notified();
    s1.send_payload(client_frame::Payload::Append(AudioAppend {
        utterance_generation: 1,
        pcm: Bytes::from(vec![1u8; PCM_16K_20MS_BYTES]),
        sample_offset: 0,
    }))
    .await;
    entered1.bounded().await;
    s1.send_payload(client_frame::Payload::Commit(CommitUtterance {
        utterance_generation: 1,
        item_id: "i1".to_string(),
        total_samples: PCM_16K_20MS_SAMPLES,
    }))
    .await;
    s1.send_payload(client_frame::Payload::Cancel(CancelUtterance {
        utterance_generation: 3,
        reason: "future-cancel".to_string(),
    }))
    .await;
    s1.send_payload(client_frame::Payload::Clear(ClearUtterance {
        utterance_generation: 2,
    }))
    .await;
    assert!(matches!(
        s1.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Error(e))
            if !e.fatal
                && e.code == ErrorCode::StaleGeneration as i32
                && e.utterance_generation == Some(3)
    ));
    assert!(matches!(
        s1.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Cleared(c))
            if c.utterance_generation == 2 && c.next_generation == 3
    ));
    assert_eq!(h1.snapshot().2, vec![2]);

    s1.send_payload(client_frame::Payload::Append(AudioAppend {
        utterance_generation: 3,
        pcm: Bytes::from(vec![3u8; PCM_16K_20MS_BYTES]),
        sample_offset: 0,
    }))
    .await;
    s1.send_payload(client_frame::Payload::Commit(CommitUtterance {
        utterance_generation: 3,
        item_id: "i3".to_string(),
        total_samples: PCM_16K_20MS_SAMPLES,
    }))
    .await;
    assert!(matches!(
        s1.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Committed(c)) if c.utterance_generation == 3
    ));

    // (b) Chained second interrupt: Append(1) blocked + [Commit(1), Append(2), Commit(2),
    // Append(3), Clear(1)], then Append(2) blocked + Cancel(2).
    let mut s2 = LocalSession::start(&harness.driver);
    s2.open("wire-order-2").bounded().await;
    let h2 = harness.backend.wait_handle("wire-order-2").bounded().await;
    lock(&h2.append_gates_by_gen).insert(1, Arc::new(Notify::new()));
    lock(&h2.append_gates_by_gen).insert(2, Arc::new(Notify::new()));
    let entered_g1 = h2.append_entered.notified();
    s2.send_payload(client_frame::Payload::Append(AudioAppend {
        utterance_generation: 1,
        pcm: Bytes::from(vec![1u8; PCM_16K_20MS_BYTES]),
        sample_offset: 0,
    }))
    .await;
    entered_g1.bounded().await;
    s2.send_payload(client_frame::Payload::Commit(CommitUtterance {
        utterance_generation: 1,
        item_id: "i1".to_string(),
        total_samples: PCM_16K_20MS_SAMPLES,
    }))
    .await;
    s2.send_payload(client_frame::Payload::Append(AudioAppend {
        utterance_generation: 2,
        pcm: Bytes::from(vec![2u8; PCM_16K_20MS_BYTES]),
        sample_offset: 0,
    }))
    .await;
    s2.send_payload(client_frame::Payload::Commit(CommitUtterance {
        utterance_generation: 2,
        item_id: "i2".to_string(),
        total_samples: PCM_16K_20MS_SAMPLES,
    }))
    .await;
    s2.send_payload(client_frame::Payload::Append(AudioAppend {
        utterance_generation: 3,
        pcm: Bytes::from(vec![3u8; PCM_16K_20MS_BYTES]),
        sample_offset: 0,
    }))
    .await;
    let entered_g2 = h2.append_entered.notified();
    s2.send_payload(client_frame::Payload::Clear(ClearUtterance {
        utterance_generation: 1,
    }))
    .await;
    entered_g2.bounded().await;
    s2.send_payload(client_frame::Payload::Cancel(CancelUtterance {
        utterance_generation: 2,
        reason: "second-interrupt".to_string(),
    }))
    .await;
    assert!(matches!(
        s2.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Cleared(c))
            if c.utterance_generation == 1 && c.next_generation == 3
    ));
    assert!(matches!(
        s2.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Error(e))
            if !e.fatal && e.code == ErrorCode::Cancelled as i32 && e.utterance_generation == Some(2)
    ));
    s2.send_payload(client_frame::Payload::Commit(CommitUtterance {
        utterance_generation: 3,
        item_id: "i3".to_string(),
        total_samples: PCM_16K_20MS_SAMPLES,
    }))
    .await;
    assert!(matches!(
        s2.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Committed(c)) if c.utterance_generation == 3
    ));
    drop((s1, s2));
    wait_zero(harness.driver.accounting()).await;
}

#[tokio::test]
async fn queue_full_commit_defers_eof_and_pauses_read_ahead_until_slot_frees() {
    let harness = DriverHarness::new(
        MockBackend::new(default_caps(2)),
        RealtimeDriverConfig {
            max_pending_commits: 1,
            ..Default::default()
        },
    );

    // (a) Queue-full Commit(3) followed by EOF while commit_utterance(1) is blocked still emits
    // non-fatal INVALID_STATE before cancelling uncommitted gen 3 and draining gens 1 and 2.
    let mut s1 = LocalSession::start(&harness.driver);
    s1.open("qfull-eof").bounded().await;
    let h1 = harness.backend.wait_handle("qfull-eof").bounded().await;
    s1.send_payload(client_frame::Payload::Append(AudioAppend {
        utterance_generation: 1,
        pcm: Bytes::from(vec![1u8; PCM_16K_20MS_BYTES]),
        sample_offset: 0,
    }))
    .await;
    let commit_gate = Arc::new(Notify::new());
    *lock(&h1.commit_gate) = Some(Arc::clone(&commit_gate));
    let entered = h1.commit_entered.notified();
    s1.send_payload(client_frame::Payload::Commit(CommitUtterance {
        utterance_generation: 1,
        item_id: "i1".to_string(),
        total_samples: PCM_16K_20MS_SAMPLES,
    }))
    .await;
    entered.bounded().await;
    assert!(matches!(
        s1.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Committed(c)) if c.utterance_generation == 1
    ));

    for (gen, item) in [(2, "i2"), (3, "i3")] {
        s1.send_payload(client_frame::Payload::Append(AudioAppend {
            utterance_generation: gen,
            pcm: Bytes::from(vec![gen as u8; PCM_16K_20MS_BYTES]),
            sample_offset: 0,
        }))
        .await;
        s1.send_payload(client_frame::Payload::Commit(CommitUtterance {
            utterance_generation: gen,
            item_id: item.to_string(),
            total_samples: PCM_16K_20MS_SAMPLES,
        }))
        .await;
    }
    s1.half_close();
    tokio::time::sleep(Duration::from_millis(15)).await;

    *lock(&h1.commit_gate) = None;
    commit_gate.notify_waiters();
    assert!(matches!(
        s1.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Committed(c)) if c.utterance_generation == 2
    ));
    assert!(matches!(
        s1.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Error(e))
            if !e.fatal
                && e.code == ErrorCode::InvalidState as i32
                && e.utterance_generation == Some(3)
    ));
    wait_until(|| h1.snapshot().3 == vec![3]).await;
    for (gen, item) in [(1, "i1"), (2, "i2")] {
        h1.emit(RealtimeBackendEvent::Final(RealtimeFinalEvent {
            utterance_generation: gen,
            item_id: item.to_string(),
            text: format!("gen-{gen}"),
            engine_request_id: format!("e{gen}"),
            submission_ordinal: 1,
            usage: TranscriptUsage::default(),
            detected_language: None,
        }))
        .await;
        assert!(matches!(
            s1.recv_frame().bounded().await.unwrap().payload,
            Some(server_frame::Payload::Final(f)) if f.utterance_generation == gen
        ));
        if gen == 1 {
            wait_until(|| h1.committed_generations() == vec![1, 2]).await;
        }
    }
    assert!(matches!(
        s1.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Closed(c))
            if c.reason == CloseReason::ClientHalfClose as i32
                && c.last_completed_generation == Some(2)
    ));

    // (b) Pipelined Append(4) behind queue-full Commit(3) stays unread while Append(3) is blocked
    // and succeeds once Final(1) arrives before replay.
    let mut s2 = LocalSession::start(&harness.driver);
    s2.open("qfull-append4").bounded().await;
    let h2 = harness.backend.wait_handle("qfull-append4").bounded().await;
    for (gen, item) in [(1, "i1"), (2, "i2")] {
        s2.send_payload(client_frame::Payload::Append(AudioAppend {
            utterance_generation: gen,
            pcm: Bytes::from(vec![gen as u8; PCM_16K_20MS_BYTES]),
            sample_offset: 0,
        }))
        .await;
        s2.send_payload(client_frame::Payload::Commit(CommitUtterance {
            utterance_generation: gen,
            item_id: item.to_string(),
            total_samples: PCM_16K_20MS_SAMPLES,
        }))
        .await;
        assert!(matches!(
            s2.recv_frame().bounded().await.unwrap().payload,
            Some(server_frame::Payload::Committed(c)) if c.utterance_generation == gen
        ));
    }
    let gate3 = Arc::new(Notify::new());
    lock(&h2.append_gates_by_gen).insert(3, Arc::clone(&gate3));
    let entered3 = h2.append_entered.notified();
    s2.send_payload(client_frame::Payload::Append(AudioAppend {
        utterance_generation: 3,
        pcm: Bytes::from(vec![3u8; PCM_16K_20MS_BYTES]),
        sample_offset: 0,
    }))
    .await;
    entered3.bounded().await;
    s2.send_payload(client_frame::Payload::Commit(CommitUtterance {
        utterance_generation: 3,
        item_id: "i3".to_string(),
        total_samples: PCM_16K_20MS_SAMPLES,
    }))
    .await;
    s2.send_payload(client_frame::Payload::Append(AudioAppend {
        utterance_generation: 4,
        pcm: Bytes::from(vec![4u8; PCM_16K_20MS_BYTES]),
        sample_offset: 0,
    }))
    .await;
    tokio::time::sleep(Duration::from_millis(20)).await;
    assert_eq!(
        harness.driver.accounting().snapshot().open_slots,
        1,
        "Append(4) must wait instead of failing fatally as STALE_GENERATION"
    );

    h2.emit(RealtimeBackendEvent::Final(RealtimeFinalEvent {
        utterance_generation: 1,
        item_id: "i1".to_string(),
        text: "gen-1".to_string(),
        engine_request_id: "e1".to_string(),
        submission_ordinal: 1,
        usage: TranscriptUsage::default(),
        detected_language: None,
    }))
    .await;
    assert!(matches!(
        s2.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Final(f)) if f.utterance_generation == 1
    ));
    wait_until(|| {
        harness.driver.accounting().snapshot().buffered_bytes == (PCM_16K_20MS_BYTES * 3) as u64
    })
    .await;
    lock(&h2.append_gates_by_gen).remove(&3);
    gate3.notify_waiters();
    assert!(matches!(
        s2.recv_frame().bounded().await.unwrap().payload,
        Some(server_frame::Payload::Committed(c)) if c.utterance_generation == 3
    ));
    wait_until(|| h2.snapshot().0 == 4).await;
    drop(s2);
    wait_zero(harness.driver.accounting()).await;
}
