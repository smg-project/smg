use std::{
    collections::{BTreeMap, HashMap, VecDeque},
    pin::Pin,
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Arc, Mutex, MutexGuard,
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
        ErrorCode, OpenAck, OpenSession, PartialKind, RealtimeOperation as ProtoOperation,
        ServerFrame, SessionClosed, SessionError, TranscriptUsage, TurnDetectionMode,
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
const CHUNK_BYTES: usize = 640; // 20 ms of 16 kHz mono s16le PCM.
const CHUNK_SAMPLES: u64 = 320;

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

fn pcm16k() -> RealtimeAudioFormat {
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

fn caps(max_sessions: u32) -> NativeRealtimeCapabilities {
    NativeRealtimeCapabilities {
        engine: "vllm".to_string(),
        model_id: MODEL.to_string(),
        model_revision: "rev-1".to_string(),
        protocol_version: PROTOCOL_VERSION,
        min_protocol_version: PROTOCOL_VERSION,
        max_protocol_version: PROTOCOL_VERSION,
        operations: vec![RealtimeOperation::Transcription],
        supported_input_formats: vec![pcm16k()],
        native_input_format: pcm16k(),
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

fn open_req(session_id: &str) -> OpenSession {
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

fn pcm(len: usize) -> Bytes {
    Bytes::from(vec![0u8; len])
}

fn partial(gen: u64, kind: PartialKind, text: &str) -> RealtimeBackendEvent {
    RealtimeBackendEvent::Partial(RealtimePartialEvent {
        utterance_generation: gen,
        kind,
        text: text.to_string(),
        engine_request_id: format!("r-{gen}"),
        submission_ordinal: 1,
        audio_end_ms: 20,
        token_count: 1,
    })
}

fn final_ev(gen: u64, item_id: &str, text: &str) -> RealtimeBackendEvent {
    RealtimeBackendEvent::Final(RealtimeFinalEvent {
        utterance_generation: gen,
        item_id: item_id.to_string(),
        text: text.to_string(),
        engine_request_id: format!("r-{gen}"),
        submission_ordinal: 1,
        usage: TranscriptUsage::default(),
        detected_language: Some("en".to_string()),
    })
}

struct MockHandle {
    events: Mutex<Option<RealtimeEventSender>>,
    credits: RealtimeAudioCredits,
    offload: RealtimeOffload,
    auto_final: bool,
    appends: Mutex<Vec<RealtimeAudioChunk>>,
    commits: Mutex<Vec<RealtimeCommitRequest>>,
    clears: Mutex<Vec<u64>>,
    cancels: Mutex<Vec<u64>>,
    closed: Mutex<Vec<CloseReason>>,
    append_err: Mutex<VecDeque<RealtimeBackendError>>,
    commit_err: Mutex<VecDeque<RealtimeBackendError>>,
    clear_err: Mutex<VecDeque<RealtimeBackendError>>,
    cancel_err: Mutex<VecDeque<RealtimeBackendError>>,
    clear_gate: Mutex<Option<Arc<Notify>>>,
    cancel_gate: Mutex<Option<Arc<Notify>>>,
    cancel_entered: Notify,
}

impl MockHandle {
    fn sender(&self) -> RealtimeEventSender {
        lock(&self.events).clone().expect("events open")
    }

    async fn emit(&self, ev: RealtimeBackendEvent) {
        let tx = self.sender();
        tx.send(ev).bounded().await.expect("send event");
    }

    fn try_emit(&self, ev: RealtimeBackendEvent) {
        self.sender().try_send(ev).expect("try_send event");
    }

    fn drop_events(&self) {
        *lock(&self.events) = None;
    }
}

impl RealtimeSessionHandle for MockHandle {
    fn append_audio(&self, chunk: RealtimeAudioChunk) -> Result<(), RealtimeBackendError> {
        if let Some(err) = lock(&self.append_err).pop_front() {
            return Err(err);
        }
        lock(&self.appends).push(chunk);
        Ok(())
    }

    fn commit_utterance(&self, req: RealtimeCommitRequest) -> Result<(), RealtimeBackendError> {
        if let Some(err) = lock(&self.commit_err).pop_front() {
            return Err(err);
        }
        let gen = req.utterance_generation;
        lock(&self.commits).push(req);
        if self.auto_final {
            if let Some(tx) = lock(&self.events).clone() {
                let _ = tx.try_send(final_ev(gen, "", &format!("gen-{gen}")));
            }
        }
        Ok(())
    }

    fn clear_utterance(&self, gen: u64) -> BoxFuture<'_, Result<(), RealtimeBackendError>> {
        let gate = lock(&self.clear_gate).clone();
        let err = lock(&self.clear_err).pop_front();
        Box::pin(async move {
            lock(&self.clears).push(gen);
            if let Some(gate) = gate {
                gate.notified().await;
            }
            err.map_or(Ok(()), Err)
        })
    }

    fn cancel_utterance(&self, gen: u64) -> BoxFuture<'_, Result<(), RealtimeBackendError>> {
        let gate = lock(&self.cancel_gate).clone();
        let err = lock(&self.cancel_err).pop_front();
        Box::pin(async move {
            lock(&self.cancels).push(gen);
            self.cancel_entered.notify_waiters();
            if let Some(gate) = gate {
                gate.notified().await;
            }
            err.map_or(Ok(()), Err)
        })
    }

    fn close(&self, reason: CloseReason) -> BoxFuture<'_, ()> {
        lock(&self.closed).push(reason);
        Box::pin(std::future::ready(()))
    }
}

struct MockBackend {
    caps: NativeRealtimeCapabilities,
    ready: AtomicBool,
    auto_final: AtomicBool,
    open_gate: Mutex<Option<Arc<Notify>>>,
    open_err: Mutex<Option<RealtimeBackendError>>,
    open_calls: AtomicUsize,
    handles: Mutex<HashMap<String, Arc<MockHandle>>>,
    notify: Notify,
}

impl MockBackend {
    fn new(caps: NativeRealtimeCapabilities) -> Arc<Self> {
        Arc::new(Self {
            caps,
            ready: AtomicBool::new(true),
            auto_final: AtomicBool::new(false),
            open_gate: Mutex::new(None),
            open_err: Mutex::new(None),
            open_calls: AtomicUsize::new(0),
            handles: Mutex::new(HashMap::new()),
            notify: Notify::new(),
        })
    }

    async fn wait_handle(&self, id: &str) -> Arc<MockHandle> {
        loop {
            if let Some(h) = lock(&self.handles).get(id).cloned() {
                return h;
            }
            self.notify.notified().bounded().await;
        }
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
        req: RealtimeOpenRequest,
        events: RealtimeEventSender,
    ) -> BoxFuture<'_, Result<Arc<dyn RealtimeSessionHandle>, RealtimeBackendError>> {
        self.open_calls.fetch_add(1, Ordering::AcqRel);
        self.notify.notify_waiters();
        let gate = lock(&self.open_gate).clone();
        let err = lock(&self.open_err).take();
        let auto_final = self.auto_final.load(Ordering::Acquire);
        Box::pin(async move {
            if let Some(gate) = gate {
                gate.notified().await;
            }
            if let Some(err) = err {
                return Err(err);
            }
            let handle = Arc::new(MockHandle {
                events: Mutex::new(Some(events)),
                credits: req.audio_credits,
                offload: req.offload,
                auto_final,
                appends: Mutex::default(),
                commits: Mutex::default(),
                clears: Mutex::default(),
                cancels: Mutex::default(),
                closed: Mutex::default(),
                append_err: Mutex::default(),
                commit_err: Mutex::default(),
                clear_err: Mutex::default(),
                cancel_err: Mutex::default(),
                clear_gate: Mutex::default(),
                cancel_gate: Mutex::default(),
                cancel_entered: Notify::new(),
            });
            lock(&self.handles).insert(req.session_id, Arc::clone(&handle));
            self.notify.notify_waiters();
            Ok(handle as Arc<dyn RealtimeSessionHandle>)
        })
    }
}

struct RxStream(mpsc::UnboundedReceiver<Result<ClientFrame, Status>>);
impl Stream for RxStream {
    type Item = Result<ClientFrame, Status>;
    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        self.0.poll_recv(cx)
    }
}

struct Harness {
    driver: RealtimeDriver,
    backend: Arc<MockBackend>,
    registry: Arc<RequestRegistry>,
    metrics: Arc<ServicerMetrics>,
    ready: Arc<AtomicBool>,
}

impl Harness {
    fn new(backend: Arc<MockBackend>, config: RealtimeDriverConfig) -> Self {
        let registry = Arc::new(RequestRegistry::default());
        let ready = Arc::new(AtomicBool::new(true));
        let metrics = ServicerMetrics::new(
            &Identity {
                model: MODEL.to_string(),
                wire: "vllm",
                ranks: 1,
                max_model_len: 4096,
                matches_string_stops: false,
                processes_media: false,
                reports_cache_hits: false,
                serves_realtime: true,
            },
            true,
        )
        .expect("metrics");
        let r = Arc::clone(&ready);
        let driver = RealtimeDriver::with_parts(
            Arc::clone(&backend) as Arc<dyn RealtimeSessionBackend>,
            config,
            Arc::clone(&registry),
            Arc::clone(&metrics),
            LoadSignal::default(),
            Arc::new(move || r.load(Ordering::Acquire)),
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

struct Session {
    tx: Option<mpsc::UnboundedSender<Result<ClientFrame, Status>>>,
    stream: RealtimeSessionStream,
    next_seq: u64,
    srv_seq: u64,
}

impl Session {
    fn start(driver: &RealtimeDriver) -> Self {
        let (tx, rx) = mpsc::unbounded_channel();
        Self {
            tx: Some(tx),
            stream: driver.start_session_stream(RxStream(rx), None),
            next_seq: 1,
            srv_seq: 1,
        }
    }

    fn start_at_gen(driver: &RealtimeDriver, gen: u64) -> Self {
        let (tx, rx) = mpsc::unbounded_channel();
        Self {
            tx: Some(tx),
            stream: driver.start_session_stream_at_gen(RxStream(rx), gen),
            next_seq: 1,
            srv_seq: 1,
        }
    }

    fn send_raw(&mut self, item: Result<ClientFrame, Status>) {
        self.tx.as_ref().expect("tx").send(item).expect("send");
    }

    fn send(&mut self, payload: client_frame::Payload) {
        let seq = self.next_seq;
        self.next_seq += 1;
        self.send_raw(Ok(ClientFrame {
            seq,
            payload: Some(payload),
        }));
    }

    fn send_open(&mut self, req: OpenSession) {
        self.send(client_frame::Payload::Open(req));
    }

    async fn open(&mut self, id: &str) -> OpenAck {
        self.send_open(open_req(id));
        match self.recv().await.payload {
            Some(server_frame::Payload::OpenAck(ack)) => ack,
            other => panic!("expected OpenAck, got {other:?}"),
        }
    }

    fn append(&mut self, gen: u64, offset: u64, bytes: usize) {
        self.send(client_frame::Payload::Append(AudioAppend {
            utterance_generation: gen,
            pcm: pcm(bytes),
            sample_offset: offset,
        }));
    }

    fn commit(&mut self, gen: u64, item_id: &str, total_samples: u64) {
        self.send(client_frame::Payload::Commit(CommitUtterance {
            utterance_generation: gen,
            item_id: item_id.to_string(),
            total_samples,
        }));
    }

    fn clear(&mut self, gen: u64) {
        self.send(client_frame::Payload::Clear(ClearUtterance {
            utterance_generation: gen,
        }));
    }

    fn cancel(&mut self, gen: u64, reason: &str) {
        self.send(client_frame::Payload::Cancel(CancelUtterance {
            utterance_generation: gen,
            reason: reason.to_string(),
        }));
    }

    fn close(&mut self, reason: CloseReason, msg: &str) {
        self.send(client_frame::Payload::Close(CloseSession {
            reason: reason as i32,
            message: msg.to_string(),
        }));
    }

    fn half_close(&mut self) {
        self.tx = None;
    }

    async fn recv_raw(&mut self) -> Option<Result<ServerFrame, Status>> {
        self.stream.next().bounded().await
    }

    async fn recv(&mut self) -> ServerFrame {
        let frame = self.recv_raw().await.expect("eof").expect("status err");
        assert_eq!(frame.seq, self.srv_seq, "non-contiguous server seq");
        self.srv_seq += 1;
        frame
    }

    async fn expect_err(&mut self, code: ErrorCode, fatal: bool) -> SessionError {
        match self.recv().await.payload {
            Some(server_frame::Payload::Error(e)) => {
                assert_eq!((e.code, e.fatal), (code as i32, fatal), "err={e:?}");
                e
            }
            other => panic!("expected Error({code:?}, {fatal}), got {other:?}"),
        }
    }

    async fn expect_closed(&mut self, reason: CloseReason) -> SessionClosed {
        match self.recv().await.payload {
            Some(server_frame::Payload::Closed(c)) => {
                assert_eq!(c.reason, reason as i32, "closed={c:?}");
                c
            }
            other => panic!("expected Closed({reason:?}), got {other:?}"),
        }
    }
}

async fn wait_until(mut pred: impl FnMut() -> bool) {
    let f = async {
        while !pred() {
            tokio::task::yield_now().await;
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    };
    f.bounded().await;
}

async fn wait_zero(acct: &RealtimeAccounting) {
    wait_until(|| acct.snapshot().is_zero()).await;
}

fn load_val(batch: &common::KvEventBatch, name: &str) -> Option<f64> {
    batch
        .load
        .as_ref()?
        .values
        .iter()
        .find(|v| v.name == name)
        .map(|v| v.value)
}

#[test]
fn config_and_capability_validation_rejects_invalid_bounds() {
    for bad in [
        RealtimeDriverConfig {
            outbound_capacity: 0,
            ..Default::default()
        },
        RealtimeDriverConfig {
            outbound_control_capacity: 1,
            ..Default::default()
        },
        RealtimeDriverConfig {
            backend_event_capacity: 0,
            ..Default::default()
        },
        RealtimeDriverConfig {
            max_pending_commits: 0,
            ..Default::default()
        },
        RealtimeDriverConfig {
            max_aggregate_buffered_bytes: Some(0),
            ..Default::default()
        },
    ] {
        assert!(RealtimeDriver::new(MockBackend::new(caps(1)), bad).is_err());
    }
    let mut bad_caps = caps(0);
    bad_caps.max_sessions = 0;
    assert!(RealtimeDriver::new(MockBackend::new(bad_caps), Default::default()).is_err());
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
            model_path: MODEL.into(),
            ..Default::default()
        },
        parallel_config: BTreeMap::new(),
        media_processor: None,
    })
    .expect("vllm");
    let sglang = SglangServicerServer::start(SglangServicerConfig {
        servicer: cfg("sglang"),
        model: SglangModelInfo {
            model_path: MODEL.into(),
            ..Default::default()
        },
        encode_dispatcher: None,
        media_processor: None,
    })
    .expect("sglang");
    let trtllm = TrtllmServicerServer::start(TrtllmServicerConfig {
        servicer: cfg("trtllm"),
        model: TrtllmModelInfo {
            model_path: MODEL.into(),
            ..Default::default()
        },
    })
    .expect("trtllm");
    let ts = TokenSpeedServicerServer::start(TokenSpeedServicerConfig {
        servicer: cfg("tokenspeed"),
        model: TokenSpeedModelInfo {
            model_path: MODEL.into(),
            ..Default::default()
        },
    })
    .expect("tokenspeed");
    assert!(vllm.realtime_accounting().is_none() && sglang.realtime_accounting().is_none());

    for (engine, addr) in [
        ("vllm", vllm.address()),
        ("sglang", sglang.address()),
        ("trtllm", trtllm.address()),
        ("tokenspeed", ts.address()),
    ] {
        let client = RealtimeClient::connect(&format!("grpc://{addr}"))
            .bounded()
            .await
            .expect("connect");
        let c = client.get_capabilities().bounded().await.expect("caps");
        assert!(!c.supported && c.engine == engine);
        assert_eq!(
            client
                .open_raw_session(2)
                .bounded()
                .await
                .unwrap_err()
                .code(),
            Code::Unimplemented
        );
    }
    let _ = (
        vllm.stop(Duration::from_secs(2)),
        sglang.stop(Duration::from_secs(2)),
        trtllm.stop(Duration::from_secs(2)),
        ts.stop(Duration::from_secs(2)),
    );
}

#[tokio::test]
async fn open_ack_defaults_rank_and_rejects_invalid_or_unavailable_opens() {
    let mut c = caps(2);
    c.available_dp_ranks.clear();
    let h = Harness::new(MockBackend::new(c), Default::default());

    let mut s1 = Session::start(&h.driver);
    let ack = s1.open("ok-1").await;
    assert_eq!(
        (
            ack.dp_rank,
            ack.initial_generation,
            ack.active_sessions,
            ack.max_sessions
        ),
        (0, 1, 1, 2)
    );

    let cases: Vec<(OpenSession, ErrorCode)> = vec![
        (
            OpenSession {
                session_id: "bad id".into(),
                ..open_req("x")
            },
            ErrorCode::InvalidFrame,
        ),
        (
            OpenSession {
                protocol_version: 99,
                ..open_req("v")
            },
            ErrorCode::UnsupportedVersion,
        ),
        (
            OpenSession {
                model_id: "other".into(),
                ..open_req("m")
            },
            ErrorCode::UnsupportedModel,
        ),
        (
            OpenSession {
                operation: 0,
                ..open_req("o")
            },
            ErrorCode::UnsupportedOperation,
        ),
        (
            OpenSession {
                turn_detection: 0,
                ..open_req("t")
            },
            ErrorCode::UnsupportedOperation,
        ),
        (
            OpenSession {
                input_format: None,
                ..open_req("f")
            },
            ErrorCode::UnsupportedAudioFormat,
        ),
        (
            OpenSession {
                dp_rank: Some(7),
                ..open_req("r")
            },
            ErrorCode::RankUnavailable,
        ),
        (open_req("ok-1"), ErrorCode::DuplicateOpen),
    ];
    for (req, code) in cases {
        let mut s = Session::start(&h.driver);
        s.send_open(req);
        assert!(!s.expect_err(code, true).await.retryable);
    }

    // Warming, not ready, backend not ready, draining are retryable pre-open refusals.
    h.registry.set_warming(true);
    let mut s = Session::start(&h.driver);
    s.send_open(open_req("w"));
    assert!(s.expect_err(ErrorCode::WarmingUp, true).await.retryable);
    h.registry.set_warming(false);

    h.ready.store(false, Ordering::Release);
    let mut s = Session::start(&h.driver);
    s.send_open(open_req("nr"));
    assert!(s.expect_err(ErrorCode::NotReady, true).await.retryable);
    h.ready.store(true, Ordering::Release);

    h.backend.ready.store(false, Ordering::Release);
    let mut s = Session::start(&h.driver);
    s.send_open(open_req("bnr"));
    assert!(s.expect_err(ErrorCode::NotReady, true).await.retryable);
    h.backend.ready.store(true, Ordering::Release);

    h.registry.set_accepting(false);
    let mut s = Session::start(&h.driver);
    s.send_open(open_req("d"));
    assert!(s.expect_err(ErrorCode::Draining, true).await.retryable);

    drop(s1);
    wait_zero(h.driver.accounting()).await;
}

#[tokio::test]
async fn atomic_last_slot_race_and_peer_drop_and_pre_open_shutdown() {
    let h = Harness::new(MockBackend::new(caps(1)), Default::default());
    let mut sessions: Vec<_> = (0..6)
        .map(|i| {
            let mut s = Session::start(&h.driver);
            s.send_open(open_req(&format!("r-{i}")));
            s
        })
        .collect();
    let mut opened = 0;
    let mut rejected = 0;
    for s in &mut sessions {
        match s.recv().await.payload {
            Some(server_frame::Payload::OpenAck(_)) => opened += 1,
            Some(server_frame::Payload::Error(e))
                if e.code == ErrorCode::CapacityExhausted as i32 && e.retryable =>
            {
                rejected += 1;
            }
            other => panic!("unexpected {other:?}"),
        }
    }
    assert_eq!((opened, rejected), (1, 5));
    drop(sessions);
    wait_zero(h.driver.accounting()).await;

    // Peer drop mid-open releases pending_opens and slot.
    let gate = Arc::new(Notify::new());
    *lock(&h.backend.open_gate) = Some(Arc::clone(&gate));
    let mut s = Session::start(&h.driver);
    s.send_open(open_req("mid-open"));
    wait_until(|| h.backend.open_calls.load(Ordering::Acquire) == 2).await;
    drop(s);
    wait_zero(h.driver.accounting()).await;
    *lock(&h.backend.open_gate) = None;
    gate.notify_waiters();

    // Pre-open cancel_all closes immediately with ServerShutdown.
    let mut pending = Session::start(&h.driver);
    wait_until(|| h.driver.accounting().snapshot().pending_opens == 1).await;
    h.registry.cancel_all().expect("cancel_all");
    pending.expect_closed(CloseReason::ServerShutdown).await;
    wait_zero(h.driver.accounting()).await;
}

#[tokio::test]
async fn framing_sequence_size_and_generation_overflow_enforced() {
    let h = Harness::new(MockBackend::new(caps(2)), Default::default());
    let mut s = Session::start(&h.driver);
    s.append(1, 0, CHUNK_BYTES);
    s.expect_err(ErrorCode::NotOpen, true).await;

    let mut s = Session::start(&h.driver);
    s.send_raw(Ok(ClientFrame {
        seq: 2,
        payload: Some(client_frame::Payload::Open(open_req("bad-seq"))),
    }));
    s.expect_err(ErrorCode::ProtocolViolation, true).await;

    let mut s = Session::start(&h.driver);
    s.open("dup").await;
    s.send_open(open_req("dup"));
    s.expect_err(ErrorCode::DuplicateOpen, true).await;

    let mut s = Session::start(&h.driver);
    s.open("big").await;
    let max = h.backend.caps.limits.max_frame_bytes as usize;
    let big = ClientFrame {
        seq: 2,
        payload: Some(client_frame::Payload::Append(AudioAppend {
            utterance_generation: 1,
            pcm: pcm(max + 64),
            sample_offset: 0,
        })),
    };
    assert!(big.encoded_len() > max);
    s.send_raw(Ok(big));
    s.expect_err(ErrorCode::FrameTooLarge, true).await;

    let mut s = Session::start_at_gen(&h.driver, u64::MAX);
    s.open("ovf").await;
    s.append(u64::MAX, 0, CHUNK_BYTES);
    s.commit(u64::MAX, "i", CHUNK_SAMPLES);
    s.expect_err(ErrorCode::ProtocolViolation, true).await;
    wait_zero(h.driver.accounting()).await;
}

#[tokio::test]
async fn multi_utterance_provisional_filtering_credits_and_fencing() {
    let h = Harness::new(MockBackend::new(caps(1)), Default::default());
    let mut s = Session::start(&h.driver);
    s.open("u1").await;
    let mh = h.backend.wait_handle("u1").await;

    s.append(1, 0, CHUNK_BYTES);
    mh.emit(partial(1, PartialKind::ProvisionalDelta, "drop-me"))
        .await;
    mh.emit(partial(1, PartialKind::StableDelta, "hi ")).await;
    match s.recv().await.payload {
        Some(server_frame::Payload::Partial(p)) => {
            assert_eq!((p.partial_seq, p.text.as_str()), (1, "hi "));
        }
        other => panic!("unexpected {other:?}"),
    }

    mh.emit(RealtimeBackendEvent::AudioConsumed {
        utterance_generation: 1,
        bytes: CHUNK_BYTES as u64,
        audio_ms: 20,
    })
    .await;
    wait_until(|| h.driver.accounting().snapshot().buffered_bytes == 0).await;

    s.commit(1, "item-1", CHUNK_SAMPLES);
    assert!(matches!(
        s.recv().await.payload,
        Some(server_frame::Payload::Committed(_))
    ));
    mh.emit(final_ev(1, "", "hi world")).await;
    mh.emit(final_ev(1, "", "duplicate")).await;
    match s.recv().await.payload {
        Some(server_frame::Payload::Final(f)) => {
            assert_eq!(
                (f.utterance_generation, f.item_id.as_str(), f.text.as_str()),
                (1, "item-1", "hi world")
            );
            assert_eq!(f.usage.unwrap().input_audio_ms, 20);
        }
        other => panic!("unexpected {other:?}"),
    }

    // Spoofed close reason is ignored; CloseSession always emits ClientRequested.
    s.close(CloseReason::ServerShutdown, "bye");
    let closed = s.expect_closed(CloseReason::ClientRequested).await;
    assert_eq!(closed.last_completed_generation, Some(1));
    assert_eq!(*lock(&mh.closed), vec![CloseReason::ClientRequested]);
    wait_zero(h.driver.accounting()).await;
}

#[tokio::test]
async fn queued_commits_serial_cap_clear_cancel_and_backend_errors() {
    let h = Harness::new(
        MockBackend::new(caps(1)),
        RealtimeDriverConfig {
            max_pending_commits: 1,
            backend_close_timeout: Duration::from_millis(20),
            ..Default::default()
        },
    );
    let mut s = Session::start(&h.driver);
    s.open("q").await;
    let mh = h.backend.wait_handle("q").await;

    s.commit(1, "empty", 0);
    s.expect_err(ErrorCode::EmptyCommit, false).await;

    s.append(1, 0, CHUNK_BYTES);
    s.commit(1, "i1", CHUNK_SAMPLES);
    s.append(2, 0, CHUNK_BYTES);
    s.commit(2, "i2", CHUNK_SAMPLES);
    s.append(3, 0, CHUNK_BYTES);
    s.commit(3, "i3", CHUNK_SAMPLES); // exceeds max_pending_commits=1 while 1 is in flight
    assert!(matches!(
        s.recv().await.payload,
        Some(server_frame::Payload::Committed(_))
    ));
    assert!(matches!(
        s.recv().await.payload,
        Some(server_frame::Payload::Committed(_))
    ));
    s.expect_err(ErrorCode::InvalidState, false).await;
    assert_eq!(lock(&mh.commits).len(), 1);

    // Clear(1) discards 1, keeps active_gen=3, dispatches queued 2.
    s.clear(1);
    match s.recv().await.payload {
        Some(server_frame::Payload::Cleared(cl)) => {
            assert_eq!(
                (
                    cl.utterance_generation,
                    cl.next_generation,
                    cl.discarded_samples
                ),
                (1, 3, CHUNK_SAMPLES)
            );
        }
        other => panic!("unexpected {other:?}"),
    }
    wait_until(|| lock(&mh.commits).len() == 2).await;

    // Late final for cleared 1 is dropped; Cancel(2) emits non-fatal Cancelled.
    mh.emit(final_ev(1, "", "stale")).await;
    s.cancel(2, "user stop");
    s.expect_err(ErrorCode::Cancelled, false).await;

    // Clear/cancel backend failure is fatal.
    lock(&mh.clear_err).push_back(RealtimeBackendError::non_fatal(
        ErrorCode::EngineFailure,
        "abort failed",
        Some(3),
    ));
    s.clear(3);
    s.expect_err(ErrorCode::EngineFailure, true).await;
    s.expect_closed(CloseReason::EngineError).await;
    wait_zero(h.driver.accounting()).await;
}

#[tokio::test]
async fn stalled_consumer_allows_cancel_close_and_fatal_during_cancel_not_masked() {
    let h = Harness::new(
        MockBackend::new(caps(1)),
        RealtimeDriverConfig {
            outbound_capacity: 1,
            close_flush_timeout: Duration::from_millis(5),
            backend_close_timeout: Duration::from_secs(1),
            ..Default::default()
        },
    );
    let mut s = Session::start(&h.driver);
    s.open("stall").await;
    let mh = h.backend.wait_handle("stall").await;

    // Fill the single outbound slot with Committed(1) and do not read it yet.
    s.append(1, 0, CHUNK_BYTES);
    s.commit(1, "i1", CHUNK_SAMPLES);
    wait_until(|| lock(&mh.commits).len() == 1).await;

    // Hold cancel_utterance(1), emit a fatal backend error, release cancel, then send Close.
    let gate = Arc::new(Notify::new());
    *lock(&mh.cancel_gate) = Some(Arc::clone(&gate));
    s.cancel(1, "stop");
    mh.cancel_entered.notified().bounded().await;
    mh.try_emit(RealtimeBackendEvent::Error(RealtimeBackendError::fatal(
        ErrorCode::EngineFailure,
        "boom",
    )));
    gate.notify_waiters();
    s.close(CloseReason::ClientRequested, "bye");

    // Wait for close_flush_timeout teardown before reading so fatal frames prove terminal_tail.
    wait_zero(h.driver.accounting()).await;
    let c = s.recv().await;
    assert!(matches!(
        c.payload,
        Some(server_frame::Payload::Committed(_))
    ));
    let e = s.recv().await;
    assert_eq!(e.seq, c.seq + 1);
    assert!(matches!(
        e.payload,
        Some(server_frame::Payload::Error(ref err)) if err.code == ErrorCode::EngineFailure as i32 && err.fatal
    ));
    let cl = s.recv().await;
    assert_eq!(cl.seq, e.seq + 1);
    assert!(matches!(
        cl.payload,
        Some(server_frame::Payload::Closed(ref closed)) if closed.reason == CloseReason::EngineError as i32
    ));
}

#[tokio::test]
async fn half_close_drains_committed_cancels_uncommitted_and_propagates_fatal() {
    let h = Harness::new(MockBackend::new(caps(2)), Default::default());

    // Pre-open half-close.
    let mut s0 = Session::start(&h.driver);
    s0.half_close();
    s0.expect_closed(CloseReason::ClientHalfClose).await;

    // Uncommitted audio is cancelled on half-close (never committed).
    let mut s1 = Session::start(&h.driver);
    s1.open("hc-unc").await;
    let mh1 = h.backend.wait_handle("hc-unc").await;
    s1.append(1, 0, CHUNK_BYTES);
    s1.half_close();
    s1.expect_closed(CloseReason::ClientHalfClose).await;
    assert_eq!(*lock(&mh1.cancels), vec![1]);
    assert!(lock(&mh1.commits).is_empty());

    // Committed audio finishes before ClientHalfClose, even with a pending control frame.
    let h_tight = Harness::new(
        MockBackend::new(caps(1)),
        RealtimeDriverConfig {
            outbound_capacity: 1,
            close_flush_timeout: Duration::from_millis(5),
            ..Default::default()
        },
    );
    let mut s2 = Session::start(&h_tight.driver);
    s2.open("hc-com").await;
    let mh2 = h_tight.backend.wait_handle("hc-com").await;
    s2.append(1, 0, CHUNK_BYTES);
    s2.commit(1, "i1", CHUNK_SAMPLES);
    wait_until(|| lock(&mh2.commits).len() == 1).await;
    s2.half_close();
    mh2.emit(final_ev(1, "i1", "ok")).await;
    assert!(matches!(
        s2.recv().await.payload,
        Some(server_frame::Payload::Committed(_))
    ));
    assert!(
        matches!(s2.recv().await.payload, Some(server_frame::Payload::Final(f)) if f.text == "ok")
    );
    s2.expect_closed(CloseReason::ClientHalfClose).await;

    // Closed event stream after uncommitted cancel propagates fatal EngineFailure.
    let mut s3 = Session::start(&h.driver);
    s3.open("hc-dead").await;
    let mh3 = h.backend.wait_handle("hc-dead").await;
    mh3.drop_events();
    s3.half_close();
    s3.expect_err(ErrorCode::EngineFailure, true).await;
    s3.expect_closed(CloseReason::EngineError).await;
    wait_zero(h.driver.accounting()).await;
    wait_zero(h_tight.driver.accounting()).await;
}

#[tokio::test]
async fn buffer_caps_duration_and_audio_credits_sideband_wakeup() {
    let mut c = caps(2);
    c.limits.max_buffered_bytes = CHUNK_BYTES as u64;
    c.limits.max_utterance_duration_ms = 40;
    let h = Harness::new(
        MockBackend::new(c),
        RealtimeDriverConfig {
            outbound_capacity: 1,
            backend_event_capacity: 1,
            max_aggregate_buffered_bytes: Some(CHUNK_BYTES as u64),
            ..Default::default()
        },
    );
    let mut a = Session::start(&h.driver);
    let mut b = Session::start(&h.driver);
    a.open("a").await;
    b.open("b").await;
    let mha = h.backend.wait_handle("a").await;

    a.append(1, 0, CHUNK_BYTES);
    wait_until(|| h.driver.accounting().snapshot().buffered_bytes == CHUNK_BYTES as u64).await;
    assert!(mha.credits.record(1, 0, 0)); // no-op

    // Fill outbound & event channel so `a` is backpressured and idle on inbound.
    mha.emit(partial(1, PartialKind::StableDelta, "1")).await;
    mha.emit(partial(1, PartialKind::StableDelta, "2")).await;
    // Sideband credit wakes `a` and releases the shared aggregate cap so `b` succeeds.
    assert!(mha.credits.record(1, CHUNK_BYTES as u64, 20));
    wait_until(|| h.driver.accounting().snapshot().buffered_bytes == 0).await;

    // Hold 320 B in both `a` and `b` (aggregate = 640 B); +2 B on `b` hits aggregate cap only.
    let half_bytes = CHUNK_BYTES / 2;
    let half_samples = CHUNK_SAMPLES / 2;
    a.append(1, CHUNK_SAMPLES, half_bytes);
    b.append(1, 0, half_bytes);
    wait_until(|| h.driver.accounting().snapshot().buffered_bytes == CHUNK_BYTES as u64).await;
    b.append(1, half_samples, 2);
    b.expect_err(ErrorCode::BufferExceeded, true).await;
    b.expect_closed(CloseReason::SessionLimitExceeded).await;
    wait_until(|| h.driver.accounting().snapshot().buffered_bytes == half_bytes as u64).await;

    // `a` can append once more (40 ms total), then exceeds max_utterance_duration_ms.
    assert!(mha.credits.record(1, half_bytes as u64, 10));
    a.append(1, CHUNK_SAMPLES + half_samples, half_bytes);
    wait_until(|| lock(&mha.appends).len() == 3).await;
    assert!(mha.credits.record(1, half_bytes as u64, 10));
    a.append(1, CHUNK_SAMPLES * 2, CHUNK_BYTES);
    // Drain the two earlier partials first.
    let _ = a.recv().await;
    let _ = a.recv().await;
    a.expect_err(ErrorCode::UtteranceTooLong, true).await;
    wait_zero(h.driver.accounting()).await;

    // Separate per-session buffer cap (640 B < 1,280 B aggregate) closes with ProtocolError.
    let mut cs = caps(1);
    cs.limits.max_buffered_bytes = CHUNK_BYTES as u64;
    let hs = Harness::new(
        MockBackend::new(cs),
        RealtimeDriverConfig {
            max_aggregate_buffered_bytes: Some(CHUNK_BYTES as u64 * 2),
            ..Default::default()
        },
    );
    let mut ss = Session::start(&hs.driver);
    ss.open("sess-cap").await;
    ss.append(1, 0, CHUNK_BYTES);
    ss.append(1, CHUNK_SAMPLES, 2);
    ss.expect_err(ErrorCode::BufferExceeded, true).await;
    ss.expect_closed(CloseReason::ProtocolError).await;
    wait_zero(hs.driver.accounting()).await;
}

#[tokio::test]
async fn teardown_cancels_after_audio_consumed_and_skips_non_timeout_errors() {
    let h = Harness::new(MockBackend::new(caps(1)), Default::default());
    let mut s = Session::start(&h.driver);
    s.open("td").await;
    let mh = h.backend.wait_handle("td").await;
    s.append(1, 0, CHUNK_BYTES);
    s.commit(1, "i1", CHUNK_SAMPLES);
    assert!(matches!(
        s.recv().await.payload,
        Some(server_frame::Payload::Committed(_))
    ));
    s.append(2, 0, CHUNK_BYTES);
    wait_until(|| lock(&mh.appends).len() == 2).await;
    assert!(mh.credits.record(2, CHUNK_BYTES as u64, 20));
    wait_until(|| h.driver.accounting().snapshot().buffered_bytes == CHUNK_BYTES as u64).await;
    lock(&mh.cancel_err).push_back(RealtimeBackendError::non_fatal(
        ErrorCode::EngineFailure,
        "transient",
        Some(1),
    ));
    drop(s);
    wait_zero(h.driver.accounting()).await;
    assert_eq!(*lock(&mh.cancels), vec![1, 2]);
}

#[tokio::test(start_paused = true)]
async fn timeouts_pause_during_commit_and_non_fatal_error_does_not_extend_idle() {
    let mut c = caps(1);
    c.limits.setup_timeout_ms = 50;
    c.limits.idle_timeout_ms = 100;
    let h = Harness::new(MockBackend::new(c), Default::default());

    let mut s0 = Session::start(&h.driver);
    tokio::time::advance(Duration::from_millis(60)).await;
    s0.expect_closed(CloseReason::SetupTimeout).await;

    let mut s1 = Session::start(&h.driver);
    s1.open("idle").await;
    let mh = h.backend.wait_handle("idle").await;
    s1.append(1, 0, CHUNK_BYTES);
    s1.commit(1, "i1", CHUNK_SAMPLES);
    let _ = s1.recv().await;
    tokio::time::advance(Duration::from_millis(500)).await;
    mh.emit(final_ev(1, "i1", "ok")).await;
    let _ = s1.recv().await;

    tokio::time::advance(Duration::from_millis(60)).await;
    mh.emit(RealtimeBackendEvent::Warning(
        RealtimeBackendError::non_fatal(ErrorCode::EngineFailure, "warn", Some(2)),
    ))
    .await;
    s1.expect_err(ErrorCode::EngineFailure, false).await;
    tokio::time::advance(Duration::from_millis(50)).await;
    s1.expect_closed(CloseReason::IdleTimeout).await;
    wait_zero(h.driver.accounting()).await;
}

#[tokio::test]
async fn offload_runs_off_runtime_and_debug_and_logs_redact_secrets() {
    let h = Harness::new(
        MockBackend::new(caps(1)),
        RealtimeDriverConfig {
            max_concurrent_preprocess: 1,
            ..Default::default()
        },
    );
    let mut s = Session::start(&h.driver);
    let mut req = open_req("priv");
    req.prompt = Some("SECRET_PROMPT".into());
    s.send_open(req);
    let _ = s.recv().await;
    let mh = h.backend.wait_handle("priv").await;

    let rt_tid: ThreadId = std::thread::current().id();
    let tid = mh
        .offload
        .run(move || Ok::<_, RealtimeBackendError>(std::thread::current().id()))
        .bounded()
        .await
        .expect("offload");
    assert_ne!(tid, rt_tid);

    let (logs, _guard) = thread_logs(tracing::Level::TRACE);
    s.send(client_frame::Payload::Append(AudioAppend {
        utterance_generation: 1,
        pcm: Bytes::from_static(b"RAW_PCM_SECRET_BYTES"),
        sample_offset: 0,
    }));
    s.commit(1, "i1", 10);
    let _ = s.recv().await;
    let fe = final_ev(1, "i1", "SECRET_FINAL");
    let dump = format!("{:?}\n{fe:?}", lock(&mh.appends)[0]);
    mh.emit(fe).await;
    let _ = s.recv().await;
    drop(s);
    wait_zero(h.driver.accounting()).await;

    for secret in ["SECRET_PROMPT", "SECRET_FINAL", "RAW_PCM_SECRET_BYTES"] {
        assert!(!dump.contains(secret) && logs.lines_containing(secret).is_empty());
    }
    let scrape = h.metrics.render(Snapshot {
        active: 0,
        state: Some(ServicerState::Serving),
        realtime: Some(h.driver.accounting().snapshot()),
    });
    assert!(scrape.contains(names::REALTIME_PREPROCESS_DURATION_SECONDS));
}

#[test]
fn load_deadband_suppresses_small_deltas_and_preserves_zero_edges() {
    let mk = |bytes: f64| {
        vec![common::NamedValue {
            name: LOAD_VALUE_BUFFERED_BYTES.into(),
            unit: "bytes".into(),
            value: bytes,
            age_ms: None,
        }]
    };
    assert!(values_changed(&mk(0.0), &mk(640.0)));
    assert!(values_changed(&mk(640.0), &mk(0.0)));
    assert!(!values_changed(&mk(1000.0), &mk(1640.0)));
    assert!(values_changed(
        &mk(1000.0),
        &mk(1000.0 + LOAD_BUFFERED_BYTES_FLOOR as f64)
    ));
}

#[tokio::test(start_paused = true)]
async fn load_stream_omits_unary_values_and_wakes_on_realtime_transitions() {
    struct Rank(Option<RealtimeAccounting>);
    impl RankedLoads for Rank {
        fn rank_ids(&self, ranks: &mut Vec<i32>) {
            ranks.push(0);
        }
        fn rank_record(&self, _rank: i32) -> Option<common::EngineLoad> {
            let mut rec = common::EngineLoad::default();
            if let Some(a) = &self.0 {
                append_load_values(&mut rec.values, &a.snapshot());
            }
            Some(rec)
        }
    }
    let mut unary = load_records(
        Arc::new(Rank(None)),
        Some(LoadSignal::default()),
        Cadence::default(),
    );
    assert!(unary
        .next()
        .bounded()
        .await
        .unwrap()
        .unwrap()
        .load
        .unwrap()
        .values
        .is_empty());

    let h = Harness::new(MockBackend::new(caps(2)), Default::default());
    let mut stream = load_records(
        Arc::new(Rank(Some(h.driver.accounting().clone()))),
        Some(h.driver.accounting().load_signal().clone()),
        Cadence::default(),
    );
    assert_eq!(
        load_val(
            &stream.next().bounded().await.unwrap().unwrap(),
            LOAD_VALUE_OPEN_SLOTS
        ),
        Some(0.0)
    );
    tokio::time::advance(Duration::from_millis(25)).await;
    let mut s = Session::start(&h.driver);
    s.open("ls").await;
    loop {
        let b = stream.next().bounded().await.unwrap().unwrap();
        if load_val(&b, LOAD_VALUE_OPEN_SLOTS) == Some(1.0)
            && load_val(&b, LOAD_VALUE_PENDING_OPENS) == Some(0.0)
        {
            break;
        }
    }
    drop(s);
    wait_zero(h.driver.accounting()).await;
}

#[tokio::test]
async fn vllm_servicer_reports_load_without_kv_events_drains_and_stops() {
    let dir = tempfile::tempdir().expect("tempdir");
    let hs = handshake_address(dir.path());
    let mut svc_cfg = servicer_config(dir.path(), &hs);
    svc_cfg.metrics_bind_address = Some("127.0.0.1:0".into());
    let backend = MockBackend::new(caps(2));
    backend.auto_final.store(true, Ordering::Release);
    let server = Arc::new(
        VllmServicerServer::start_with_realtime(
            VllmServicerConfig {
                servicer: svc_cfg,
                model: VllmModelInfo {
                    model_path: MODEL.into(),
                    served_model_name: MODEL.into(),
                    kv_events_endpoint: String::new(),
                    ..Default::default()
                },
                parallel_config: BTreeMap::new(),
                media_processor: None,
            },
            None,
            RealtimeMount::new(Arc::clone(&backend) as Arc<dyn RealtimeSessionBackend>),
        )
        .expect("start vllm"),
    );
    let _engine = connect_to_frontend(
        &hs,
        EngineId::from_engine_index(0),
        default_ready_response(),
    )
    .bounded()
    .await
    .expect("handshake");
    wait_until(|| server.engine_ready()).await;

    let mut vllm_client = VllmEngineClient::new(grpc_channel(server.address()).await);
    let mut loads = vllm_client
        .subscribe_kv_events(common::SubscribeKvEventsRequest {
            loads_only: true,
            ..Default::default()
        })
        .bounded()
        .await
        .expect("subscribe")
        .into_inner();
    assert_eq!(
        load_val(
            &loads.message().bounded().await.unwrap().unwrap(),
            LOAD_VALUE_OPEN_SLOTS
        ),
        Some(0.0)
    );

    let rt = RealtimeClient::connect(&format!("grpc://{}", server.address()))
        .bounded()
        .await
        .expect("rt connect");
    let OpenOutcome::Opened { mut session, .. } = rt
        .open_session(open_req("svc-1"), 4)
        .bounded()
        .await
        .unwrap()
    else {
        panic!("expected Opened");
    };
    assert_eq!(server.active_requests(), 0);
    assert_eq!(
        vllm_client
            .get_server_info(vllm::GetServerInfoRequest {})
            .bounded()
            .await
            .unwrap()
            .into_inner()
            .active_requests,
        0
    );
    loop {
        let b = loads.message().bounded().await.unwrap().unwrap();
        if load_val(&b, LOAD_VALUE_OPEN_SLOTS) == Some(1.0)
            && load_val(&b, LOAD_VALUE_PENDING_OPENS) == Some(0.0)
        {
            break;
        }
    }

    let (status, body) = http_get(
        server.metrics_address().unwrap().parse().unwrap(),
        "/metrics",
    );
    assert_eq!(status, 200);
    assert!(body.contains("smg_servicer_realtime_open_slots{") && !body.contains("svc-1"));

    server.set_serving(false);
    assert!(matches!(
        rt.open_session(open_req("svc-rej"), 4).bounded().await.unwrap(),
        OpenOutcome::Rejected(e) if e.code == ErrorCode::Draining as i32 && e.retryable
    ));
    session
        .sender
        .append(1, pcm(CHUNK_BYTES), 0)
        .bounded()
        .await
        .unwrap();
    session
        .sender
        .commit(1, "i1", CHUNK_SAMPLES)
        .bounded()
        .await
        .unwrap();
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

    let (_raw_tx, mut raw_rx) = rt.open_raw_session(2).bounded().await.unwrap();
    wait_until(|| server.realtime_accounting().unwrap().pending_opens == 1).await;
    let srv = Arc::clone(&server);
    let stop = tokio::task::spawn_blocking(move || srv.stop(Duration::from_secs(5)));
    assert!(matches!(
        session.receiver.next_frame().bounded().await.unwrap().unwrap().payload,
        Some(server_frame::Payload::Closed(c)) if c.reason == CloseReason::ServerShutdown as i32
    ));
    assert!(matches!(
        raw_rx.message().bounded().await.unwrap().unwrap().payload,
        Some(server_frame::Payload::Closed(c)) if c.reason == CloseReason::ServerShutdown as i32
    ));
    drop((session, raw_rx, _raw_tx, loads, vllm_client, rt));
    stop.bounded().await.unwrap().unwrap();
    assert!(server.realtime_accounting().unwrap().is_zero());
}

#[tokio::test]
async fn grpc_loopback_capabilities_rank_pin_and_sglang_mount() {
    let mut c = caps(2);
    c.data_parallel_size = 2;
    c.available_dp_ranks = vec![0, 1];
    let backend = MockBackend::new(c);
    backend.auto_final.store(true, Ordering::Release);
    let h = Harness::new(backend, Default::default());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let driver = h.driver.clone();
    #[expect(clippy::disallowed_methods, reason = "aborted at the end of the test")]
    let server = tokio::spawn(
        tonic::transport::Server::builder()
            .add_service(driver.into_server())
            .serve_with_incoming(tokio_stream::wrappers::TcpListenerStream::new(listener)),
    );

    let client = RealtimeClient::connect(&format!("grpc://{addr}"))
        .bounded()
        .await
        .unwrap();
    assert!(client.get_capabilities().bounded().await.unwrap().ready);
    h.registry.set_warming(true);
    assert!(!client.get_capabilities().bounded().await.unwrap().ready);
    h.registry.set_warming(false);

    let mut req = open_req("pin-1");
    req.dp_rank = Some(1);
    let OpenOutcome::Opened { ack, mut session } =
        client.open_session(req, 4).bounded().await.unwrap()
    else {
        panic!("expected Opened");
    };
    assert_eq!(
        (ack.dp_rank, ack.active_sessions, ack.max_sessions),
        (1, 1, 2)
    );
    for gen in 1..=2 {
        session
            .sender
            .append(gen, pcm(CHUNK_BYTES), 0)
            .bounded()
            .await
            .unwrap();
        session
            .sender
            .commit(gen, &format!("i{gen}"), CHUNK_SAMPLES)
            .bounded()
            .await
            .unwrap();
        let _ = session
            .receiver
            .next_frame()
            .bounded()
            .await
            .unwrap()
            .unwrap();
        assert!(matches!(
            session.receiver.next_frame().bounded().await.unwrap().unwrap().payload,
            Some(server_frame::Payload::Final(f)) if f.utterance_generation == gen
        ));
    }
    drop(session);
    wait_zero(h.driver.accounting()).await;
    server.abort();

    // Smoke-check SglangServicerServer::start_with_realtime wiring.
    let dir = tempfile::tempdir().unwrap();
    let mut sg_caps = caps(1);
    sg_caps.engine = "sglang".into();
    let sg = SglangServicerServer::start_with_realtime(
        SglangServicerConfig {
            servicer: servicer_config(dir.path(), &handshake_address(dir.path())),
            model: SglangModelInfo {
                model_path: MODEL.into(),
                ..Default::default()
            },
            encode_dispatcher: None,
            media_processor: None,
        },
        RealtimeMount::new(MockBackend::new(sg_caps)),
    )
    .expect("start sglang");
    let sg_client = RealtimeClient::connect(&format!("grpc://{}", sg.address()))
        .bounded()
        .await
        .unwrap();
    let wire = sg_client.get_capabilities().bounded().await.unwrap();
    assert!(wire.supported && wire.engine == "sglang");
    let _ = sg.stop(Duration::from_secs(2));
}

#[tokio::test]
async fn backend_open_append_commit_errors_and_inbound_status_and_overflow() {
    let h = Harness::new(
        MockBackend::new(caps(2)),
        RealtimeDriverConfig {
            outbound_capacity: 1,
            outbound_control_capacity: 2,
            close_flush_timeout: Duration::from_millis(5),
            backend_close_timeout: Duration::from_millis(15),
            ..Default::default()
        },
    );

    // Retryable backend open_session error preserves retry_after_ms.
    *lock(&h.backend.open_err) = Some(RealtimeBackendError::pre_open_retryable(
        ErrorCode::EnginePaused,
        "paused",
        250,
    ));
    let mut s0 = Session::start(&h.driver);
    s0.send_open(open_req("o-err"));
    let e = s0.expect_err(ErrorCode::EnginePaused, true).await;
    assert_eq!((e.retryable, e.retry_after_ms), (true, Some(250)));

    // Non-fatal append settles the active generation (releasing prior chunks); non-fatal commit
    // releases its reservation and advances.
    let mut s1 = Session::start(&h.driver);
    s1.open("e1").await;
    let mh = h.backend.wait_handle("e1").await;
    s1.append(1, 0, CHUNK_BYTES);
    wait_until(|| lock(&mh.appends).len() == 1).await;
    lock(&mh.append_err).push_back(RealtimeBackendError::non_fatal(
        ErrorCode::EngineFailure,
        "bad chunk",
        None,
    ));
    s1.append(1, CHUNK_SAMPLES, CHUNK_BYTES);
    assert_eq!(
        s1.expect_err(ErrorCode::EngineFailure, false)
            .await
            .utterance_generation,
        Some(1)
    );
    assert_eq!(h.driver.accounting().snapshot().buffered_bytes, 0);

    lock(&mh.commit_err).push_back(RealtimeBackendError::non_fatal(
        ErrorCode::EngineFailure,
        "commit 2 fail",
        None,
    ));
    s1.append(2, 0, CHUNK_BYTES);
    s1.commit(2, "i2", CHUNK_SAMPLES);
    assert!(matches!(
        s1.recv().await.payload,
        Some(server_frame::Payload::Committed(c)) if c.utterance_generation == 2
    ));
    assert_eq!(
        s1.expect_err(ErrorCode::EngineFailure, false)
            .await
            .utterance_generation,
        Some(2)
    );

    // Clear timeout ends fatally.
    let gate = Arc::new(Notify::new());
    *lock(&mh.clear_gate) = Some(Arc::clone(&gate));
    s1.clear(3);
    s1.expect_err(ErrorCode::EngineFailure, true).await;
    s1.expect_closed(CloseReason::EngineError).await;
    gate.notify_waiters();

    // Inbound gRPC Status is forwarded and closes cleanly.
    let mut s2 = Session::start(&h.driver);
    s2.open("st").await;
    s2.send_raw(Err(Status::cancelled("peer reset")));
    assert_eq!(
        s2.recv_raw().await.unwrap().unwrap_err().code(),
        Code::Cancelled
    );

    // Half-close uncommitted cancel failure ends fatally.
    let mut s3 = Session::start(&h.driver);
    s3.open("hcf").await;
    let mh3 = h.backend.wait_handle("hcf").await;
    lock(&mh3.cancel_err).push_back(RealtimeBackendError::non_fatal(
        ErrorCode::EngineFailure,
        "cancel fail",
        Some(1),
    ));
    s3.append(1, 0, CHUNK_BYTES);
    s3.half_close();
    s3.expect_err(ErrorCode::EngineFailure, true).await;

    // Outbound control overflow under stalled reader closes with ResourceExhausted.
    let mut s4 = Session::start(&h.driver);
    s4.open("ovf-ctrl").await;
    for _ in 0..8 {
        s4.commit(1, "", 0);
    }
    let mut saw_resource_exhausted = false;
    while let Some(item) = s4.recv_raw().await {
        if let Err(st) = item {
            assert_eq!(st.code(), Code::ResourceExhausted);
            saw_resource_exhausted = true;
            break;
        }
    }
    assert!(saw_resource_exhausted);
    wait_zero(h.driver.accounting()).await;
}

#[tokio::test]
async fn closed_events_with_stashed_partial_blocks_queued_commit_and_flushes_before_overflow() {
    // 1. Stashed Partial(2)s filling max_stashed_events (4) + queued error + close during Cancel(1).
    let h1 = Harness::new(
        MockBackend::new(caps(1)),
        RealtimeDriverConfig {
            outbound_capacity: 1,
            outbound_control_capacity: 6,
            backend_event_capacity: 1,
            max_pending_commits: 4,
            close_flush_timeout: Duration::from_millis(20),
            ..Default::default()
        },
    );
    let mut s1 = Session::start(&h1.driver);
    s1.open("dead-stash").await;
    let mh1 = h1.backend.wait_handle("dead-stash").await;
    s1.append(1, 0, CHUNK_BYTES);
    s1.commit(1, "i1", CHUNK_SAMPLES);
    wait_until(|| lock(&mh1.commits).len() == 1).await;
    s1.append(2, 0, CHUNK_BYTES);
    s1.commit(2, "i2", CHUNK_SAMPLES);
    let gate = Arc::new(Notify::new());
    *lock(&mh1.cancel_gate) = Some(Arc::clone(&gate));
    s1.cancel(1, "stop");
    mh1.cancel_entered.notified().bounded().await;
    for i in 0..4 {
        mh1.emit(partial(2, PartialKind::StableDelta, &format!("p{i}")))
            .await;
    }
    let mut queued_err =
        RealtimeBackendError::non_fatal(ErrorCode::ContextLengthExceeded, "too long", Some(2));
    queued_err.engine_request_id = "r-ctx-2".to_string();
    mh1.emit(RealtimeBackendEvent::Error(queued_err)).await;
    mh1.drop_events();
    gate.notify_waiters();
    assert!(matches!(
        s1.recv().await.payload,
        Some(server_frame::Payload::Committed(c)) if c.utterance_generation == 1
    ));
    assert!(matches!(
        s1.recv().await.payload,
        Some(server_frame::Payload::Committed(c)) if c.utterance_generation == 2
    ));
    assert!(matches!(
        s1.recv().await.payload,
        Some(server_frame::Payload::Error(e)) if !e.fatal && e.code == ErrorCode::Cancelled as i32 && e.utterance_generation == Some(1)
    ));
    assert!(matches!(
        s1.recv().await.payload,
        Some(server_frame::Payload::Error(e))
            if !e.fatal
                && e.code == ErrorCode::ContextLengthExceeded as i32
                && e.utterance_generation == Some(2)
                && e.engine_request_id == "r-ctx-2"
    ));
    s1.expect_err(ErrorCode::EngineFailure, true).await;
    s1.expect_closed(CloseReason::EngineError).await;
    wait_zero(h1.driver.accounting()).await;
    assert_eq!(lock(&mh1.commits).len(), 1, "gen 2 must not be committed");

    // 1b. Four stashed partials + AudioConsumed credit via event_rx (live stream) before disconnect.
    let mut c1b = caps(1);
    c1b.limits.max_buffered_bytes = CHUNK_BYTES as u64;
    let h1b = Harness::new(
        MockBackend::new(c1b),
        RealtimeDriverConfig {
            outbound_capacity: 1,
            outbound_control_capacity: 6,
            backend_event_capacity: 1,
            max_pending_commits: 4,
            close_flush_timeout: Duration::from_millis(5),
            ..Default::default()
        },
    );
    let mut s1b = Session::start(&h1b.driver);
    s1b.open("credit-stash").await;
    let mh1b = h1b.backend.wait_handle("credit-stash").await;
    s1b.append(1, 0, CHUNK_BYTES);
    s1b.commit(1, "i1", CHUNK_SAMPLES);
    wait_until(|| lock(&mh1b.commits).len() == 1).await;
    assert!(mh1b.credits.record(1, CHUNK_BYTES as u64, 20));
    wait_until(|| h1b.driver.accounting().snapshot().buffered_bytes == 0).await;
    s1b.append(2, 0, CHUNK_BYTES);
    wait_until(|| h1b.driver.accounting().snapshot().buffered_bytes == CHUNK_BYTES as u64).await;
    let gate1b = Arc::new(Notify::new());
    *lock(&mh1b.cancel_gate) = Some(Arc::clone(&gate1b));
    s1b.cancel(1, "stop");
    mh1b.cancel_entered.notified().bounded().await;
    for i in 0..4 {
        mh1b.emit(partial(2, PartialKind::StableDelta, &format!("p{i}")))
            .await;
    }
    mh1b.emit(RealtimeBackendEvent::AudioConsumed {
        utterance_generation: 2,
        bytes: CHUNK_BYTES as u64,
        audio_ms: 20,
    })
    .await;
    gate1b.notify_waiters();
    wait_until(|| h1b.driver.accounting().snapshot().buffered_bytes == 0).await;
    // Follow-up 640 B append on gen 2 succeeds because the credit behind 4 partials was applied.
    s1b.append(2, CHUNK_SAMPLES, CHUNK_BYTES);
    wait_until(|| lock(&mh1b.appends).len() == 3).await;
    mh1b.drop_events();
    s1b.commit(2, "i2", CHUNK_SAMPLES * 2);
    wait_zero(h1b.driver.accounting()).await;
    assert_eq!(lock(&mh1b.commits).len(), 1, "gen 2 must not be committed");

    // 2. Drained tx slots during blocked Cancel(1) must flush pending controls before overflow.
    let h2 = Harness::new(
        MockBackend::new(caps(1)),
        RealtimeDriverConfig {
            outbound_capacity: 2,
            outbound_control_capacity: 2,
            max_pending_commits: 4,
            ..Default::default()
        },
    );
    let mut s2 = Session::start(&h2.driver);
    s2.open("flush-ovf").await;
    let mh2 = h2.backend.wait_handle("flush-ovf").await;
    for gen in 1..=4 {
        s2.append(gen, 0, CHUNK_BYTES);
        s2.commit(gen, &format!("i{gen}"), CHUNK_SAMPLES);
    }
    wait_until(|| lock(&mh2.commits).len() == 1).await;
    lock(&mh2.commit_err).push_back(RealtimeBackendError::non_fatal(
        ErrorCode::EngineFailure,
        "bad-2",
        Some(2),
    ));
    let gate2 = Arc::new(Notify::new());
    *lock(&mh2.cancel_gate) = Some(Arc::clone(&gate2));
    s2.cancel(1, "stop");
    mh2.cancel_entered.notified().bounded().await;
    // Drain Committed(1) and Committed(2) so tx has 2 free slots while pending holds 3 & 4.
    assert!(matches!(
        s2.recv().await.payload,
        Some(server_frame::Payload::Committed(_))
    ));
    assert!(matches!(
        s2.recv().await.payload,
        Some(server_frame::Payload::Committed(_))
    ));
    gate2.notify_waiters();
    // Committed(3), Committed(4), Cancelled(1), non-fatal Error(2) arrive in exact FIFO order.
    assert!(matches!(
        s2.recv().await.payload,
        Some(server_frame::Payload::Committed(c)) if c.utterance_generation == 3
    ));
    assert!(matches!(
        s2.recv().await.payload,
        Some(server_frame::Payload::Committed(c)) if c.utterance_generation == 4
    ));
    assert!(matches!(
        s2.recv().await.payload,
        Some(server_frame::Payload::Error(e))
            if !e.fatal && e.code == ErrorCode::Cancelled as i32 && e.utterance_generation == Some(1)
    ));
    assert!(matches!(
        s2.recv().await.payload,
        Some(server_frame::Payload::Error(e))
            if !e.fatal
                && e.code == ErrorCode::EngineFailure as i32
                && e.utterance_generation == Some(2)
    ));
    s2.close(CloseReason::ClientRequested, "done");
    s2.expect_closed(CloseReason::ClientRequested).await;
    wait_zero(h2.driver.accounting()).await;

    // 3. Burst of 5 live gen-1 deltas during blocked Cancel(2) with empty outbound must not fail.
    let h3 = Harness::new(
        MockBackend::new(caps(1)),
        RealtimeDriverConfig {
            outbound_capacity: 4,
            backend_event_capacity: 1,
            max_pending_commits: 4,
            ..Default::default()
        },
    );
    let mut s3 = Session::start(&h3.driver);
    s3.open("burst-5").await;
    let mh3 = h3.backend.wait_handle("burst-5").await;
    s3.append(1, 0, CHUNK_BYTES);
    s3.commit(1, "i1", CHUNK_SAMPLES);
    assert!(matches!(
        s3.recv().await.payload,
        Some(server_frame::Payload::Committed(c)) if c.utterance_generation == 1
    ));
    s3.append(2, 0, CHUNK_BYTES);
    s3.commit(2, "i2", CHUNK_SAMPLES);
    assert!(matches!(
        s3.recv().await.payload,
        Some(server_frame::Payload::Committed(c)) if c.utterance_generation == 2
    ));
    let gate3 = Arc::new(Notify::new());
    *lock(&mh3.cancel_gate) = Some(Arc::clone(&gate3));
    s3.cancel(2, "drop-2");
    mh3.cancel_entered.notified().bounded().await;
    for i in 0..5 {
        mh3.emit(partial(1, PartialKind::StableDelta, &format!("d{i}")))
            .await;
    }
    gate3.notify_waiters();
    let mut got_deltas = Vec::new();
    while got_deltas.len() < 5 {
        match s3.recv().await.payload {
            Some(server_frame::Payload::Partial(p)) => got_deltas.push(p.text),
            Some(server_frame::Payload::Error(e))
                if !e.fatal && e.code == ErrorCode::Cancelled as i32 => {}
            other => panic!("unexpected frame during burst-5: {other:?}"),
        }
    }
    assert_eq!(got_deltas, vec!["d0", "d1", "d2", "d3", "d4"]);
    s3.close(CloseReason::ClientRequested, "done");
    s3.expect_closed(CloseReason::ClientRequested).await;
    wait_zero(h3.driver.accounting()).await;

    // 4. Non-fatal Error(2) on uncommitted gen 2 keeps gen-2 deltas intact in FIFO order.
    let h4 = Harness::new(MockBackend::new(caps(1)), Default::default());
    let mut s4 = Session::start(&h4.driver);
    s4.open("active-err").await;
    let mh4 = h4.backend.wait_handle("active-err").await;
    s4.append(1, 0, CHUNK_BYTES);
    s4.commit(1, "i1", CHUNK_SAMPLES);
    let _ = s4.recv().await;
    s4.append(2, 0, CHUNK_BYTES);
    let gate4 = Arc::new(Notify::new());
    *lock(&mh4.cancel_gate) = Some(Arc::clone(&gate4));
    s4.cancel(1, "stop-1");
    mh4.cancel_entered.notified().bounded().await;
    mh4.emit(partial(2, PartialKind::StableDelta, "before"))
        .await;
    mh4.emit(RealtimeBackendEvent::Warning(
        RealtimeBackendError::non_fatal(ErrorCode::InvalidAudioData, "warn", Some(2)),
    ))
    .await;
    mh4.emit(partial(2, PartialKind::StableDelta, "after"))
        .await;
    gate4.notify_waiters();
    assert!(matches!(
        s4.recv().await.payload,
        Some(server_frame::Payload::Error(e))
            if !e.fatal && e.code == ErrorCode::Cancelled as i32
    ));
    assert!(matches!(
        s4.recv().await.payload,
        Some(server_frame::Payload::Partial(p)) if p.utterance_generation == 2 && p.text == "before"
    ));
    assert!(matches!(
        s4.recv().await.payload,
        Some(server_frame::Payload::Error(e))
            if !e.fatal && e.code == ErrorCode::InvalidAudioData as i32 && e.utterance_generation.is_none()
    ));
    assert!(matches!(
        s4.recv().await.payload,
        Some(server_frame::Payload::Partial(p)) if p.utterance_generation == 2 && p.text == "after"
    ));
    s4.close(CloseReason::ClientRequested, "done");
    s4.expect_closed(CloseReason::ClientRequested).await;
    wait_zero(h4.driver.accounting()).await;

    // 5. Pending gens [2, 3] with Error(3) + close during Cancel(1) preserves Error(3) without committing 2.
    let h5 = Harness::new(
        MockBackend::new(caps(1)),
        RealtimeDriverConfig {
            outbound_capacity: 4,
            outbound_control_capacity: 8,
            backend_event_capacity: 4,
            max_pending_commits: 4,
            ..Default::default()
        },
    );
    let mut s5 = Session::start(&h5.driver);
    s5.open("err-3").await;
    let mh5 = h5.backend.wait_handle("err-3").await;
    for gen in 1..=3 {
        s5.append(gen, 0, CHUNK_BYTES);
        s5.commit(gen, &format!("i{gen}"), CHUNK_SAMPLES);
    }
    wait_until(|| lock(&mh5.commits).len() == 1).await;
    let gate5 = Arc::new(Notify::new());
    *lock(&mh5.cancel_gate) = Some(Arc::clone(&gate5));
    s5.cancel(1, "stop-1");
    mh5.cancel_entered.notified().bounded().await;
    let mut err3 =
        RealtimeBackendError::non_fatal(ErrorCode::ContextLengthExceeded, "gen3 too long", Some(3));
    err3.engine_request_id = "r-ctx-3".to_string();
    mh5.emit(RealtimeBackendEvent::Error(err3)).await;
    mh5.drop_events();
    gate5.notify_waiters();
    for gen in 1..=3 {
        assert!(matches!(
            s5.recv().await.payload,
            Some(server_frame::Payload::Committed(c)) if c.utterance_generation == gen
        ));
    }
    assert!(matches!(
        s5.recv().await.payload,
        Some(server_frame::Payload::Error(e))
            if !e.fatal && e.code == ErrorCode::Cancelled as i32 && e.utterance_generation == Some(1)
    ));
    assert!(matches!(
        s5.recv().await.payload,
        Some(server_frame::Payload::Error(e))
            if !e.fatal
                && e.code == ErrorCode::ContextLengthExceeded as i32
                && e.utterance_generation == Some(3)
                && e.engine_request_id == "r-ctx-3"
    ));
    s5.expect_err(ErrorCode::EngineFailure, true).await;
    s5.expect_closed(CloseReason::EngineError).await;
    wait_zero(h5.driver.accounting()).await;
    assert_eq!(lock(&mh5.commits).len(), 1, "gen 2 must not be committed");
}

#[tokio::test]
async fn typed_stash_and_terminal_slack_preserve_controls_and_bounded_close() {
    // 1. Pre-commit warning on uncommitted gen 2 under backpressure stays advisory after Commit(2).
    let h1 = Harness::new(
        MockBackend::new(caps(1)),
        RealtimeDriverConfig {
            outbound_capacity: 1,
            outbound_control_capacity: 4,
            backend_event_capacity: 2,
            ..Default::default()
        },
    );
    let mut s1 = Session::start(&h1.driver);
    s1.open("pre-warn").await;
    let mh1 = h1.backend.wait_handle("pre-warn").await;
    s1.append(1, 0, CHUNK_BYTES);
    s1.commit(1, "i1", CHUNK_SAMPLES);
    wait_until(|| lock(&mh1.commits).len() == 1).await;
    s1.append(2, 0, CHUNK_BYTES);
    wait_until(|| lock(&mh1.appends).len() == 2).await;
    mh1.try_emit(RealtimeBackendEvent::Warning(
        RealtimeBackendError::non_fatal(ErrorCode::InvalidAudioData, "warn-2", Some(2)),
    ));
    s1.commit(2, "i2", CHUNK_SAMPLES);
    s1.cancel(1, "stop-1");
    wait_until(|| lock(&mh1.commits).len() == 2).await;
    assert_eq!(lock(&mh1.commits)[1].utterance_generation, 2);
    assert!(matches!(
        s1.recv().await.payload,
        Some(server_frame::Payload::Committed(c)) if c.utterance_generation == 1
    ));
    assert!(matches!(
        s1.recv().await.payload,
        Some(server_frame::Payload::Committed(c)) if c.utterance_generation == 2
    ));
    assert!(matches!(
        s1.recv().await.payload,
        Some(server_frame::Payload::Error(e))
            if !e.fatal && e.code == ErrorCode::Cancelled as i32 && e.utterance_generation == Some(1)
    ));
    assert!(matches!(
        s1.recv().await.payload,
        Some(server_frame::Payload::Error(e))
            if !e.fatal
                && e.code == ErrorCode::InvalidAudioData as i32
                && e.utterance_generation.is_none()
    ));
    mh1.emit(final_ev(2, "i2", "ok-2")).await;
    assert!(matches!(
        s1.recv().await.payload,
        Some(server_frame::Payload::Final(f)) if f.utterance_generation == 2 && f.text == "ok-2"
    ));
    s1.close(CloseReason::ClientRequested, "done");
    s1.expect_closed(CloseReason::ClientRequested).await;
    wait_zero(h1.driver.accounting()).await;

    // 2. Terminal pair does not evict Error(2) when outbound_control_capacity is 2.
    let h2 = Harness::new(
        MockBackend::new(caps(1)),
        RealtimeDriverConfig {
            outbound_capacity: 1,
            outbound_control_capacity: 2,
            max_pending_commits: 4,
            close_flush_timeout: Duration::from_millis(20),
            ..Default::default()
        },
    );
    let mut s2 = Session::start(&h2.driver);
    s2.open("no-evict").await;
    let mh2 = h2.backend.wait_handle("no-evict").await;
    for gen in 1..=4 {
        s2.append(gen, 0, CHUNK_BYTES);
        s2.commit(gen, &format!("i{gen}"), CHUNK_SAMPLES);
    }
    for gen in 1..=4 {
        assert!(matches!(
            s2.recv().await.payload,
            Some(server_frame::Payload::Committed(c)) if c.utterance_generation == gen
        ));
    }
    mh2.emit(final_ev(1, "i1", "ok-1")).await;
    mh2.emit(RealtimeBackendEvent::Error(
        RealtimeBackendError::non_fatal(ErrorCode::ContextLengthExceeded, "e2", Some(2)),
    ))
    .await;
    mh2.emit(RealtimeBackendEvent::Error(
        RealtimeBackendError::non_fatal(ErrorCode::ContextLengthExceeded, "e4", Some(4)),
    ))
    .await;
    mh2.drop_events();
    assert!(matches!(
        s2.recv().await.payload,
        Some(server_frame::Payload::Final(f)) if f.utterance_generation == 1 && f.text == "ok-1"
    ));
    assert!(matches!(
        s2.recv().await.payload,
        Some(server_frame::Payload::Error(e))
            if !e.fatal
                && e.code == ErrorCode::ContextLengthExceeded as i32
                && e.utterance_generation == Some(2)
    ));
    assert!(matches!(
        s2.recv().await.payload,
        Some(server_frame::Payload::Error(e))
            if !e.fatal
                && e.code == ErrorCode::ContextLengthExceeded as i32
                && e.utterance_generation == Some(4)
    ));
    s2.expect_err(ErrorCode::EngineFailure, true).await;
    s2.expect_closed(CloseReason::EngineError).await;
    assert!(s2.recv_raw().await.is_none());
    wait_zero(h2.driver.accounting()).await;

    // 3. Leading advisory warning flushes alongside deltas when outbound is empty.
    let h3 = Harness::new(
        MockBackend::new(caps(1)),
        RealtimeDriverConfig {
            outbound_capacity: 4,
            backend_event_capacity: 1,
            ..Default::default()
        },
    );
    let mut s3 = Session::start(&h3.driver);
    s3.open("warn-burst").await;
    let mh3 = h3.backend.wait_handle("warn-burst").await;
    s3.append(1, 0, CHUNK_BYTES);
    s3.commit(1, "i1", CHUNK_SAMPLES);
    let _ = s3.recv().await;
    s3.append(2, 0, CHUNK_BYTES);
    wait_until(|| lock(&mh3.appends).len() == 2).await;
    let gate3 = Arc::new(Notify::new());
    *lock(&mh3.cancel_gate) = Some(Arc::clone(&gate3));
    s3.cancel(1, "stop-1");
    mh3.cancel_entered.notified().bounded().await;
    mh3.emit(RealtimeBackendEvent::Warning(
        RealtimeBackendError::non_fatal(ErrorCode::InvalidAudioData, "warn-2", Some(2)),
    ))
    .await;
    for i in 0..4 {
        mh3.emit(partial(2, PartialKind::StableDelta, &format!("d{i}")))
            .await;
    }
    let tx3 = mh3.sender();
    #[expect(clippy::disallowed_methods, reason = "awaited right after gate3 opens")]
    let send_d4 = tokio::spawn(async move {
        tx3.send(partial(2, PartialKind::StableDelta, "d4"))
            .await
            .expect("send d4");
    });
    tokio::task::yield_now().await;
    gate3.notify_waiters();
    send_d4.bounded().await.expect("d4 task");
    let mut seen = Vec::new();
    let mut saw_cancel = false;
    while !(seen.len() == 6 && saw_cancel) {
        match s3.recv().await.payload {
            Some(server_frame::Payload::Partial(p)) => seen.push(p.text),
            Some(server_frame::Payload::Error(e))
                if !e.fatal && e.code == ErrorCode::InvalidAudioData as i32 =>
            {
                seen.push("warn".to_string());
            }
            Some(server_frame::Payload::Error(e))
                if !e.fatal && e.code == ErrorCode::Cancelled as i32 =>
            {
                saw_cancel = true;
            }
            other => panic!("unexpected frame during warn-burst: {other:?}"),
        }
    }
    assert_eq!(seen, vec!["warn", "d0", "d1", "d2", "d3", "d4"]);
    s3.close(CloseReason::ClientRequested, "done");
    s3.expect_closed(CloseReason::ClientRequested).await;
    wait_zero(h3.driver.accounting()).await;

    // 4. Disconnect during Cancel(2) with full outbound and gen 1 in flight closes without stalling.
    let h4 = Harness::new(
        MockBackend::new(caps(1)),
        RealtimeDriverConfig {
            outbound_capacity: 1,
            outbound_control_capacity: 6,
            backend_event_capacity: 1,
            max_pending_commits: 4,
            close_flush_timeout: Duration::from_millis(20),
            ..Default::default()
        },
    );
    let mut s4 = Session::start(&h4.driver);
    s4.open("no-strand").await;
    let mh4 = h4.backend.wait_handle("no-strand").await;
    for gen in 1..=3 {
        s4.append(gen, 0, CHUNK_BYTES);
        s4.commit(gen, &format!("i{gen}"), CHUNK_SAMPLES);
    }
    wait_until(|| lock(&mh4.commits).len() == 1).await;
    let gate4 = Arc::new(Notify::new());
    *lock(&mh4.cancel_gate) = Some(Arc::clone(&gate4));
    s4.cancel(2, "stop-2");
    mh4.cancel_entered.notified().bounded().await;
    mh4.emit(partial(3, PartialKind::StableDelta, "drop-3"))
        .await;
    mh4.emit(partial(1, PartialKind::StableDelta, "stay-1"))
        .await;
    mh4.emit(RealtimeBackendEvent::Error(
        RealtimeBackendError::non_fatal(ErrorCode::ContextLengthExceeded, "e3", Some(3)),
    ))
    .await;
    mh4.drop_events();
    gate4.notify_waiters();
    wait_zero(h4.driver.accounting()).await;
    let mut saw_e3 = false;
    let mut saw_fatal = false;
    let mut saw_closed = false;
    while let Some(item) = s4.recv_raw().await {
        match item.unwrap().payload {
            Some(server_frame::Payload::Partial(p)) => {
                assert_ne!(p.utterance_generation, 3, "failed gen 3 partial must drop");
            }
            Some(server_frame::Payload::Error(e))
                if !e.fatal
                    && e.code == ErrorCode::ContextLengthExceeded as i32
                    && e.utterance_generation == Some(3) =>
            {
                saw_e3 = true;
            }
            Some(server_frame::Payload::Error(e))
                if e.fatal && e.code == ErrorCode::EngineFailure as i32 =>
            {
                saw_fatal = true;
            }
            Some(server_frame::Payload::Closed(c))
                if c.reason == CloseReason::EngineError as i32 =>
            {
                saw_closed = true;
            }
            _ => {}
        }
    }
    assert!(saw_e3 && saw_fatal && saw_closed);

    // 5. Four generation-less warnings cannot crowd out ContextLengthExceeded(2).
    let h5 = Harness::new(
        MockBackend::new(caps(1)),
        RealtimeDriverConfig {
            outbound_capacity: 1,
            outbound_control_capacity: 6,
            backend_event_capacity: 1,
            max_pending_commits: 4,
            close_flush_timeout: Duration::from_millis(20),
            ..Default::default()
        },
    );
    let mut s5 = Session::start(&h5.driver);
    s5.open("no-crowd").await;
    let mh5 = h5.backend.wait_handle("no-crowd").await;
    for gen in 1..=2 {
        s5.append(gen, 0, CHUNK_BYTES);
        s5.commit(gen, &format!("i{gen}"), CHUNK_SAMPLES);
    }
    wait_until(|| lock(&mh5.commits).len() == 1).await;
    let gate5 = Arc::new(Notify::new());
    *lock(&mh5.cancel_gate) = Some(Arc::clone(&gate5));
    s5.cancel(1, "stop-1");
    mh5.cancel_entered.notified().bounded().await;
    for i in 0..4 {
        mh5.emit(RealtimeBackendEvent::Warning(
            RealtimeBackendError::non_fatal(ErrorCode::EngineFailure, format!("w{i}"), None),
        ))
        .await;
    }
    mh5.emit(RealtimeBackendEvent::Error(
        RealtimeBackendError::non_fatal(ErrorCode::ContextLengthExceeded, "e2", Some(2)),
    ))
    .await;
    mh5.drop_events();
    gate5.notify_waiters();
    wait_zero(h5.driver.accounting()).await;
    assert_eq!(lock(&mh5.commits).len(), 1, "gen 2 must not be committed");
    let mut saw_e2 = false;
    let mut saw_fatal5 = false;
    while let Some(item) = s5.recv_raw().await {
        match item.unwrap().payload {
            Some(server_frame::Payload::Error(e))
                if !e.fatal
                    && e.code == ErrorCode::ContextLengthExceeded as i32
                    && e.utterance_generation == Some(2) =>
            {
                saw_e2 = true;
            }
            Some(server_frame::Payload::Error(e))
                if e.fatal && e.code == ErrorCode::EngineFailure as i32 =>
            {
                saw_fatal5 = true;
            }
            _ => {}
        }
    }
    assert!(saw_e2 && saw_fatal5);

    // 6. Failed pending commit releases its PCM reservation and emits its error while gen 1 runs.
    let mut c6 = caps(1);
    c6.limits.max_buffered_bytes = (CHUNK_BYTES * 2) as u64;
    let h6 = Harness::new(MockBackend::new(c6), Default::default());
    let mut s6 = Session::start(&h6.driver);
    s6.open("rel-res").await;
    let mh6 = h6.backend.wait_handle("rel-res").await;
    for gen in 1..=2 {
        s6.append(gen, 0, CHUNK_BYTES);
        s6.commit(gen, &format!("i{gen}"), CHUNK_SAMPLES);
        let _ = s6.recv().await;
    }
    assert_eq!(
        h6.driver.accounting().snapshot().buffered_bytes,
        (CHUNK_BYTES * 2) as u64
    );
    mh6.emit(RealtimeBackendEvent::Error(
        RealtimeBackendError::non_fatal(ErrorCode::ContextLengthExceeded, "e2", Some(2)),
    ))
    .await;
    mh6.emit(partial(1, PartialKind::StableDelta, "p1")).await;
    let mut saw_p1 = false;
    let mut saw_e2_live = false;
    while !(saw_p1 && saw_e2_live) {
        match s6.recv().await.payload {
            Some(server_frame::Payload::Partial(p)) if p.utterance_generation == 1 => {
                saw_p1 = true;
            }
            Some(server_frame::Payload::Error(e))
                if !e.fatal
                    && e.code == ErrorCode::ContextLengthExceeded as i32
                    && e.utterance_generation == Some(2) =>
            {
                saw_e2_live = true;
            }
            other => panic!("unexpected frame during rel-res: {other:?}"),
        }
    }
    s6.append(3, 0, 2);
    wait_until(|| lock(&mh6.appends).len() == 3).await;
    assert_eq!(
        h6.driver.accounting().snapshot().buffered_bytes,
        CHUNK_BYTES as u64 + 2
    );
    s6.close(CloseReason::ClientRequested, "done");
    s6.expect_closed(CloseReason::ClientRequested).await;
    wait_zero(h6.driver.accounting()).await;

    // 7. Close-flush timeout preserves a completed Final(1) and updates last_completed_generation.
    let h7 = Harness::new(
        MockBackend::new(caps(1)),
        RealtimeDriverConfig {
            outbound_capacity: 1,
            close_flush_timeout: Duration::from_millis(20),
            ..Default::default()
        },
    );
    let mut s7 = Session::start(&h7.driver);
    s7.open("keep-final").await;
    let mh7 = h7.backend.wait_handle("keep-final").await;
    s7.append(1, 0, CHUNK_BYTES);
    s7.commit(1, "i1", CHUNK_SAMPLES);
    wait_until(|| lock(&mh7.commits).len() == 1).await;
    s7.append(2, 0, CHUNK_BYTES);
    wait_until(|| lock(&mh7.appends).len() == 2).await;
    mh7.emit(final_ev(1, "i1", "saved")).await;
    mh7.drop_events();
    s7.commit(2, "i2", CHUNK_SAMPLES);
    wait_zero(h7.driver.accounting()).await;
    assert!(matches!(
        s7.recv().await.payload,
        Some(server_frame::Payload::Committed(c)) if c.utterance_generation == 1
    ));
    assert!(matches!(
        s7.recv().await.payload,
        Some(server_frame::Payload::Final(f)) if f.utterance_generation == 1 && f.text == "saved"
    ));
    let fatal7 = s7.expect_err(ErrorCode::EngineFailure, true).await;
    assert_eq!(fatal7.utterance_generation, None);
    let closed7 = s7.recv().await;
    assert!(matches!(
        closed7.payload,
        Some(server_frame::Payload::Closed(c))
            if c.reason == CloseReason::EngineError as i32
                && c.last_completed_generation == Some(1)
    ));

    // 8. Dropping sender after Error(2) already filled the 1-slot tx wakes select! cleanly.
    let h8 = Harness::new(
        MockBackend::new(caps(1)),
        RealtimeDriverConfig {
            outbound_capacity: 1,
            close_flush_timeout: Duration::from_millis(20),
            ..Default::default()
        },
    );
    let mut s8 = Session::start(&h8.driver);
    s8.open("drop-after-e2").await;
    let mh8 = h8.backend.wait_handle("drop-after-e2").await;
    for gen in 1..=2 {
        s8.append(gen, 0, CHUNK_BYTES);
        s8.commit(gen, &format!("i{gen}"), CHUNK_SAMPLES);
        let _ = s8.recv().await;
    }
    mh8.try_emit(RealtimeBackendEvent::Error(
        RealtimeBackendError::non_fatal(ErrorCode::ContextLengthExceeded, "e2", Some(2)),
    ));
    wait_until(|| h8.driver.accounting().snapshot().buffered_bytes == CHUNK_BYTES as u64).await;
    tokio::task::yield_now().await;
    mh8.drop_events();
    wait_zero(h8.driver.accounting()).await;
    assert!(matches!(
        s8.recv().await.payload,
        Some(server_frame::Payload::Error(e))
            if !e.fatal && e.code == ErrorCode::ContextLengthExceeded as i32 && e.utterance_generation == Some(2)
    ));
    s8.expect_err(ErrorCode::EngineFailure, true).await;
    s8.expect_closed(CloseReason::EngineError).await;

    // 9. Ready Final(1) + Error(2) before Commit(3) with max_pending_commits = 1 admits gen 3.
    let h9 = Harness::new(
        MockBackend::new(caps(1)),
        RealtimeDriverConfig {
            max_pending_commits: 1,
            ..Default::default()
        },
    );
    let mut s9 = Session::start(&h9.driver);
    s9.open("admit-3").await;
    let mh9 = h9.backend.wait_handle("admit-3").await;
    for gen in 1..=2 {
        s9.append(gen, 0, CHUNK_BYTES);
        s9.commit(gen, &format!("i{gen}"), CHUNK_SAMPLES);
        let _ = s9.recv().await;
    }
    s9.append(3, 0, CHUNK_BYTES);
    wait_until(|| lock(&mh9.appends).len() == 3).await;
    // Also verify a Warning(2) after Commit(2) does not drop gen 2's PCM reservation.
    mh9.try_emit(RealtimeBackendEvent::Warning(
        RealtimeBackendError::non_fatal(ErrorCode::InvalidAudioData, "warn-2", Some(2)),
    ));
    let warn9 = s9.expect_err(ErrorCode::InvalidAudioData, false).await;
    assert_eq!(warn9.utterance_generation, None);
    assert_eq!(
        h9.driver.accounting().snapshot().buffered_bytes,
        (CHUNK_BYTES * 3) as u64
    );
    mh9.try_emit(final_ev(1, "i1", "ok-1"));
    mh9.try_emit(RealtimeBackendEvent::Error(
        RealtimeBackendError::non_fatal(ErrorCode::ContextLengthExceeded, "e2", Some(2)),
    ));
    s9.commit(3, "i3", CHUNK_SAMPLES);
    wait_until(|| lock(&mh9.commits).len() == 2).await;
    assert_eq!(lock(&mh9.commits)[1].utterance_generation, 3);
    s9.close(CloseReason::ClientRequested, "done");
    wait_zero(h9.driver.accounting()).await;

    // 10. Clear(2) keeps pre-hook discarded_samples when Error(2) arrives during clear_utterance.
    let h10 = Harness::new(MockBackend::new(caps(1)), Default::default());
    let mut s10 = Session::start(&h10.driver);
    s10.open("clear-tally").await;
    let mh10 = h10.backend.wait_handle("clear-tally").await;
    for gen in 1..=2 {
        s10.append(gen, 0, CHUNK_BYTES);
        s10.commit(gen, &format!("i{gen}"), CHUNK_SAMPLES);
        let _ = s10.recv().await;
    }
    let gate10 = Arc::new(Notify::new());
    *lock(&mh10.clear_gate) = Some(Arc::clone(&gate10));
    s10.clear(2);
    wait_until(|| !lock(&mh10.clears).is_empty()).await;
    mh10.try_emit(RealtimeBackendEvent::Error(
        RealtimeBackendError::non_fatal(ErrorCode::Cancelled, "c2", Some(2)),
    ));
    wait_until(|| h10.driver.accounting().snapshot().buffered_bytes == CHUNK_BYTES as u64).await;
    gate10.notify_waiters();
    assert!(matches!(
        s10.recv().await.payload,
        Some(server_frame::Payload::Cleared(cl))
            if cl.utterance_generation == 2 && cl.discarded_samples == CHUNK_SAMPLES * 2
    ));
    s10.close(CloseReason::ClientRequested, "done");
    wait_zero(h10.driver.accounting()).await;

    // 11. Recovered Final(1) uses dedicated slack so Error(2) + fatal pair fit at control cap 2.
    let h11 = Harness::new(
        MockBackend::new(caps(1)),
        RealtimeDriverConfig {
            outbound_capacity: 1,
            outbound_control_capacity: 2,
            max_pending_commits: 4,
            close_flush_timeout: Duration::from_millis(20),
            ..Default::default()
        },
    );
    let mut s11 = Session::start(&h11.driver);
    s11.open("final-slack").await;
    let mh11 = h11.backend.wait_handle("final-slack").await;
    for gen in 1..=3 {
        s11.append(gen, 0, CHUNK_BYTES);
        s11.commit(gen, &format!("i{gen}"), CHUNK_SAMPLES);
    }
    s11.append(4, 0, CHUNK_BYTES);
    wait_until(|| lock(&mh11.appends).len() == 4).await;
    mh11.try_emit(final_ev(1, "i1", "ok-1"));
    mh11.try_emit(RealtimeBackendEvent::Error(
        RealtimeBackendError::non_fatal(ErrorCode::ContextLengthExceeded, "e2", Some(2)),
    ));
    mh11.drop_events();
    s11.commit(4, "i4", CHUNK_SAMPLES);
    wait_zero(h11.driver.accounting()).await;
    for gen in 1..=3 {
        assert!(matches!(
            s11.recv().await.payload,
            Some(server_frame::Payload::Committed(c)) if c.utterance_generation == gen
        ));
    }
    assert!(matches!(
        s11.recv().await.payload,
        Some(server_frame::Payload::Final(f)) if f.utterance_generation == 1 && f.text == "ok-1"
    ));
    assert!(matches!(
        s11.recv().await.payload,
        Some(server_frame::Payload::Error(e))
            if !e.fatal && e.code == ErrorCode::ContextLengthExceeded as i32 && e.utterance_generation == Some(2)
    ));
    assert_eq!(
        s11.expect_err(ErrorCode::EngineFailure, true)
            .await
            .utterance_generation,
        None
    );
    assert!(matches!(
        s11.recv().await.payload,
        Some(server_frame::Payload::Closed(c))
            if c.reason == CloseReason::EngineError as i32 && c.last_completed_generation == Some(1)
    ));

    // 12. Terminal Error(active_gen) drops PCM and fences active_gen before Commit can run.
    let h12 = Harness::new(MockBackend::new(caps(1)), Default::default());
    let mut s12 = Session::start(&h12.driver);
    s12.open("fail-active").await;
    let mh12 = h12.backend.wait_handle("fail-active").await;
    s12.append(1, 0, CHUNK_BYTES);
    wait_until(|| h12.driver.accounting().snapshot().buffered_bytes == CHUNK_BYTES as u64).await;
    mh12.try_emit(RealtimeBackendEvent::Error(
        RealtimeBackendError::non_fatal(ErrorCode::ContextLengthExceeded, "too big", Some(1)),
    ));
    wait_until(|| h12.driver.accounting().snapshot().buffered_bytes == 0).await;
    s12.commit(1, "i1", CHUNK_SAMPLES);
    assert_eq!(
        s12.expect_err(ErrorCode::ContextLengthExceeded, false)
            .await
            .utterance_generation,
        Some(1)
    );
    s12.expect_err(ErrorCode::StaleGeneration, true).await;
    s12.expect_closed(CloseReason::ProtocolError).await;
    assert!(lock(&mh12.commits).is_empty());
    wait_zero(h12.driver.accounting()).await;

    // 13. Final(1) followed by fatal Error + drop preserves Final(1) and last_completed_generation.
    let h13 = Harness::new(MockBackend::new(caps(1)), Default::default());
    let mut s13 = Session::start(&h13.driver);
    s13.open("final-then-fatal").await;
    let mh13 = h13.backend.wait_handle("final-then-fatal").await;
    s13.append(1, 0, CHUNK_BYTES);
    s13.commit(1, "i1", CHUNK_SAMPLES);
    let _ = s13.recv().await;
    mh13.try_emit(final_ev(1, "i1", "saved"));
    mh13.try_emit(RealtimeBackendEvent::Error(RealtimeBackendError::fatal(
        ErrorCode::EngineFailure,
        "boom",
    )));
    mh13.drop_events();
    wait_zero(h13.driver.accounting()).await;
    assert!(matches!(
        s13.recv().await.payload,
        Some(server_frame::Payload::Final(f)) if f.utterance_generation == 1 && f.text == "saved"
    ));
    s13.expect_err(ErrorCode::EngineFailure, true).await;
    assert!(matches!(
        s13.recv().await.payload,
        Some(server_frame::Payload::Closed(c))
            if c.reason == CloseReason::EngineError as i32 && c.last_completed_generation == Some(1)
    ));

    // 14. Commit(6) reserves a control slot so queued errors 2..=5 do not trigger ResourceExhausted.
    let h14 = Harness::new(
        MockBackend::new(caps(1)),
        RealtimeDriverConfig {
            outbound_capacity: 1,
            outbound_control_capacity: 2,
            ..Default::default()
        },
    );
    let mut s14 = Session::start(&h14.driver);
    s14.open("reserve-commit-slot").await;
    let mh14 = h14.backend.wait_handle("reserve-commit-slot").await;
    for gen in 1..=5 {
        s14.append(gen, 0, CHUNK_BYTES);
        s14.commit(gen, &format!("i{gen}"), CHUNK_SAMPLES);
        let _ = s14.recv().await;
    }
    s14.append(6, 0, CHUNK_BYTES);
    wait_until(|| lock(&mh14.appends).len() == 6).await;
    mh14.try_emit(final_ev(1, "i1", "ok-1"));
    for gen in 2..=5 {
        mh14.try_emit(RealtimeBackendEvent::Error(
            RealtimeBackendError::non_fatal(
                ErrorCode::ContextLengthExceeded,
                format!("e{gen}"),
                Some(gen),
            ),
        ));
    }
    s14.commit(6, "i6", CHUNK_SAMPLES);
    let mut saw_final14 = false;
    let mut saw_invalid_state = false;
    let mut err_gens = Vec::new();
    while !(saw_final14 && saw_invalid_state && err_gens.len() == 4) {
        let frame = s14.recv().await;
        match frame.payload {
            Some(server_frame::Payload::Final(f)) if f.utterance_generation == 1 => {
                saw_final14 = true;
            }
            Some(server_frame::Payload::Error(e))
                if !e.fatal && e.code == ErrorCode::ContextLengthExceeded as i32 =>
            {
                err_gens.push(e.utterance_generation.unwrap());
            }
            Some(server_frame::Payload::Error(e))
                if !e.fatal && e.code == ErrorCode::InvalidState as i32 =>
            {
                saw_invalid_state = true;
            }
            other => panic!("unexpected frame during reserve-commit-slot: {other:?}"),
        }
    }
    assert_eq!(err_gens, vec![2, 3, 4, 5]);
    s14.close(CloseReason::ClientRequested, "done");
    s14.expect_closed(CloseReason::ClientRequested).await;
    wait_zero(h14.driver.accounting()).await;

    // 15. Stale Append(2) and Commit(2) recover stashed Final(1) and deferred Error(2).
    for (id, use_commit) in [("stale-append", false), ("stale-commit", true)] {
        let h15 = Harness::new(
            MockBackend::new(caps(1)),
            RealtimeDriverConfig {
                outbound_capacity: 1,
                outbound_control_capacity: 2,
                close_flush_timeout: Duration::from_millis(20),
                ..Default::default()
            },
        );
        let mut s15 = Session::start(&h15.driver);
        s15.open(id).await;
        let mh15 = h15.backend.wait_handle(id).await;
        s15.append(1, 0, CHUNK_BYTES);
        s15.commit(1, "i1", CHUNK_SAMPLES);
        s15.append(2, 0, CHUNK_BYTES);
        wait_until(|| lock(&mh15.appends).len() == 2).await;
        mh15.try_emit(final_ev(1, "i1", "ok-1"));
        mh15.try_emit(RealtimeBackendEvent::Error(
            RealtimeBackendError::non_fatal(ErrorCode::ContextLengthExceeded, "e2", Some(2)),
        ));
        if use_commit {
            s15.commit(2, "i2", CHUNK_SAMPLES);
        } else {
            s15.append(2, CHUNK_SAMPLES, CHUNK_BYTES);
        }
        wait_zero(h15.driver.accounting()).await;
        assert!(matches!(
            s15.recv().await.payload,
            Some(server_frame::Payload::Committed(c)) if c.utterance_generation == 1
        ));
        assert!(matches!(
            s15.recv().await.payload,
            Some(server_frame::Payload::Final(f)) if f.utterance_generation == 1 && f.text == "ok-1"
        ));
        assert_eq!(
            s15.expect_err(ErrorCode::ContextLengthExceeded, false)
                .await
                .utterance_generation,
            Some(2)
        );
        s15.expect_err(ErrorCode::StaleGeneration, true).await;
        assert!(matches!(
            s15.recv().await.payload,
            Some(server_frame::Payload::Closed(c))
                if c.reason == CloseReason::ProtocolError as i32
                    && c.last_completed_generation == Some(1)
        ));
    }

    // 16. Half-close drops uncommitted active partials instead of overflowing the stash.
    let h16 = Harness::new(
        MockBackend::new(caps(1)),
        RealtimeDriverConfig {
            outbound_capacity: 1,
            outbound_control_capacity: 2,
            backend_event_capacity: 1,
            close_flush_timeout: Duration::from_millis(20),
            ..Default::default()
        },
    );
    let mut s16 = Session::start(&h16.driver);
    s16.open("eof-partial-drop").await;
    let mh16 = h16.backend.wait_handle("eof-partial-drop").await;
    s16.append(1, 0, CHUNK_BYTES);
    s16.commit(1, "i1", CHUNK_SAMPLES);
    wait_until(|| lock(&mh16.commits).len() == 1).await;
    for i in 0..6 {
        s16.append(2, (i as u64) * CHUNK_SAMPLES, CHUNK_BYTES);
        wait_until(|| lock(&mh16.appends).len() == i + 2).await;
        mh16.try_emit(partial(2, PartialKind::StableDelta, &format!("p{i}")));
    }
    s16.half_close();
    wait_until(|| lock(&mh16.cancels).as_slice() == [2]).await;
    assert!(matches!(
        s16.recv().await.payload,
        Some(server_frame::Payload::Committed(c)) if c.utterance_generation == 1
    ));
    mh16.emit(final_ev(1, "i1", "survived")).await;
    assert!(matches!(
        s16.recv().await.payload,
        Some(server_frame::Payload::Final(f))
            if f.utterance_generation == 1 && f.text == "survived"
    ));
    assert!(matches!(
        s16.recv().await.payload,
        Some(server_frame::Payload::Closed(c))
            if c.reason == CloseReason::ClientHalfClose as i32
                && c.last_completed_generation == Some(1)
    ));
    wait_zero(h16.driver.accounting()).await;

    // 17. Active-gen Error(4) + pending Error(2) + drop preserve both plus fatal pair at cap 1/2.
    let h17 = Harness::new(
        MockBackend::new(caps(1)),
        RealtimeDriverConfig {
            outbound_capacity: 1,
            outbound_control_capacity: 2,
            close_flush_timeout: Duration::from_millis(20),
            ..Default::default()
        },
    );
    let mut s17 = Session::start(&h17.driver);
    s17.open("active-err-disconnect").await;
    let mh17 = h17.backend.wait_handle("active-err-disconnect").await;
    for gen in 1..=3 {
        s17.append(gen, 0, CHUNK_BYTES);
        s17.commit(gen, &format!("i{gen}"), CHUNK_SAMPLES);
    }
    s17.append(4, 0, CHUNK_BYTES);
    wait_until(|| lock(&mh17.appends).len() == 4).await;
    mh17.try_emit(RealtimeBackendEvent::Error(
        RealtimeBackendError::non_fatal(ErrorCode::ContextLengthExceeded, "e4", Some(4)),
    ));
    mh17.try_emit(RealtimeBackendEvent::Error(
        RealtimeBackendError::non_fatal(ErrorCode::ContextLengthExceeded, "e2", Some(2)),
    ));
    mh17.drop_events();
    wait_zero(h17.driver.accounting()).await;
    for gen in 1..=3 {
        assert!(matches!(
            s17.recv().await.payload,
            Some(server_frame::Payload::Committed(c)) if c.utterance_generation == gen
        ));
    }
    assert_eq!(
        s17.expect_err(ErrorCode::ContextLengthExceeded, false)
            .await
            .utterance_generation,
        Some(4)
    );
    assert_eq!(
        s17.expect_err(ErrorCode::ContextLengthExceeded, false)
            .await
            .utterance_generation,
        Some(2)
    );
    assert_eq!(
        s17.expect_err(ErrorCode::EngineFailure, true)
            .await
            .utterance_generation,
        Some(1)
    );
    s17.expect_closed(CloseReason::EngineError).await;

    // 18. Sync commit rejection queues behind deferred Error(4) without ResourceExhausted.
    let h18 = Harness::new(
        MockBackend::new(caps(1)),
        RealtimeDriverConfig {
            outbound_capacity: 1,
            outbound_control_capacity: 2,
            ..Default::default()
        },
    );
    let mut s18 = Session::start(&h18.driver);
    s18.open("sync-commit-reject-queue").await;
    let mh18 = h18.backend.wait_handle("sync-commit-reject-queue").await;
    for gen in 1..=4 {
        s18.append(gen, 0, CHUNK_BYTES);
        s18.commit(gen, &format!("i{gen}"), CHUNK_SAMPLES);
        let _ = s18.recv().await;
    }
    s18.append(5, 0, CHUNK_BYTES);
    wait_until(|| lock(&mh18.appends).len() == 5).await;
    lock(&mh18.commit_err).push_back(RealtimeBackendError::non_fatal(
        ErrorCode::EngineFailure,
        "c5",
        Some(5),
    ));
    mh18.try_emit(final_ev(1, "i1", "ok-1"));
    for gen in 2..=4 {
        mh18.try_emit(RealtimeBackendEvent::Error(
            RealtimeBackendError::non_fatal(
                ErrorCode::ContextLengthExceeded,
                format!("e{gen}"),
                Some(gen),
            ),
        ));
    }
    s18.commit(5, "i5", CHUNK_SAMPLES);
    let mut saw_final18 = false;
    let mut saw_committed5 = false;
    let mut err_gens18 = Vec::new();
    while !(saw_final18 && saw_committed5 && err_gens18.len() == 4) {
        match s18.recv().await.payload {
            Some(server_frame::Payload::Final(f)) if f.utterance_generation == 1 => {
                saw_final18 = true;
            }
            Some(server_frame::Payload::Committed(c)) if c.utterance_generation == 5 => {
                saw_committed5 = true;
            }
            Some(server_frame::Payload::Error(e)) if !e.fatal => {
                let gen = e.utterance_generation.unwrap();
                if gen == 5 {
                    assert!(saw_committed5);
                }
                err_gens18.push(gen);
            }
            other => panic!("unexpected frame during sync-commit-reject-queue: {other:?}"),
        }
    }
    assert_eq!(err_gens18, vec![2, 3, 4, 5]);
    s18.close(CloseReason::ClientRequested, "done");
    s18.expect_closed(CloseReason::ClientRequested).await;
    wait_zero(h18.driver.accounting()).await;

    // 19. Deferred commit errors flush before IdleTimeout, ClientRequested, and ServerShutdown.
    for (id, reason) in [
        ("defer-idle", CloseReason::IdleTimeout),
        ("defer-close", CloseReason::ClientRequested),
        ("defer-shutdown", CloseReason::ServerShutdown),
    ] {
        let mut c19 = caps(1);
        if reason == CloseReason::IdleTimeout {
            c19.limits.idle_timeout_ms = 50;
        }
        let h19 = Harness::new(
            MockBackend::new(c19),
            RealtimeDriverConfig {
                outbound_capacity: 2,
                outbound_control_capacity: 2,
                close_flush_timeout: Duration::from_millis(20),
                ..Default::default()
            },
        );
        let mut s19 = Session::start(&h19.driver);
        s19.open(id).await;
        let mh19 = h19.backend.wait_handle(id).await;
        for gen in 1..=3 {
            lock(&mh19.commit_err).push_back(RealtimeBackendError::non_fatal(
                ErrorCode::EngineFailure,
                format!("r{gen}"),
                Some(gen),
            ));
            s19.append(gen, 0, CHUNK_BYTES);
            s19.commit(gen, &format!("i{gen}"), CHUNK_SAMPLES);
        }
        wait_until(|| lock(&mh19.commit_err).is_empty()).await;
        match reason {
            CloseReason::IdleTimeout => {}
            CloseReason::ClientRequested => s19.close(CloseReason::ClientRequested, "bye"),
            CloseReason::ServerShutdown => h19.registry.cancel_all().expect("cancel_all"),
            other => panic!("unexpected close reason: {other:?}"),
        }
        wait_zero(h19.driver.accounting()).await;
        for gen in 1..=3 {
            assert!(matches!(
                s19.recv().await.payload,
                Some(server_frame::Payload::Committed(c)) if c.utterance_generation == gen
            ));
            assert_eq!(
                s19.expect_err(ErrorCode::EngineFailure, false)
                    .await
                    .utterance_generation,
                Some(gen)
            );
        }
        s19.expect_closed(reason).await;
    }
}

#[tokio::test(start_paused = true)]
async fn pending_control_fences_terminals_and_deferred_errors_on_failure_and_shutdown() {
    let default_cap = RealtimeDriverConfig::default().backend_event_capacity;

    // 1. Failed/timed-out Clear or Cancel suppresses targeted stashed finals, keeping others.
    for (id, is_clear, target_gen, return_err, expect_final) in [
        ("ctl-clear1-to", true, 1, false, false),
        ("ctl-clear2-err", true, 2, true, false),
        ("ctl-cancel1-to", false, 1, false, false),
        ("ctl-cancel2-to", false, 2, false, true),
    ] {
        let h = Harness::new(
            MockBackend::new(caps(1)),
            RealtimeDriverConfig {
                backend_close_timeout: Duration::from_millis(500),
                close_flush_timeout: Duration::from_millis(20),
                ..Default::default()
            },
        );
        let mut s = Session::start(&h.driver);
        s.open(id).await;
        let mh = h.backend.wait_handle(id).await;
        for gen in 1..=2 {
            s.append(gen, 0, CHUNK_BYTES);
            s.commit(gen, &format!("i{gen}"), CHUNK_SAMPLES);
            let _ = s.recv().await;
        }
        let gate = Arc::new(Notify::new());
        if is_clear {
            *lock(&mh.clear_gate) = Some(Arc::clone(&gate));
            if return_err {
                lock(&mh.clear_err).push_back(RealtimeBackendError::non_fatal(
                    ErrorCode::EngineFailure,
                    "clear fail",
                    Some(target_gen),
                ));
            }
            s.clear(target_gen);
            wait_until(|| lock(&mh.clears).as_slice() == [target_gen]).await;
        } else {
            *lock(&mh.cancel_gate) = Some(Arc::clone(&gate));
            s.cancel(target_gen, "stop");
            wait_until(|| lock(&mh.cancels).as_slice() == [target_gen]).await;
        }
        mh.try_emit(final_ev(1, "i1", "late-1"));
        wait_until(|| mh.sender().capacity() == default_cap).await;
        if return_err {
            gate.notify_waiters();
        } else {
            tokio::time::advance(Duration::from_millis(500)).await;
        }
        wait_zero(h.driver.accounting()).await;
        gate.notify_waiters();
        if expect_final {
            assert!(matches!(
                s.recv().await.payload,
                Some(server_frame::Payload::Final(f))
                    if f.utterance_generation == 1 && f.text == "late-1"
            ));
        }
        let err = s.expect_err(ErrorCode::EngineFailure, true).await;
        if return_err {
            assert_eq!(err.message, "clear fail");
        } else {
            assert!(err.message.contains("timed out"), "got: {}", err.message);
        }
        assert!(matches!(
            s.recv().await.payload,
            Some(server_frame::Payload::Closed(c))
                if c.reason == CloseReason::EngineError as i32
                    && c.last_completed_generation == expect_final.then_some(1)
        ));
    }

    // 2. Pending Clear/Cancel drops fenced deferred errors on shutdown and timeout, keeping gen 3.
    for (id, is_clear, shutdown) in [
        ("fence-clear-shutdown", true, true),
        ("fence-cancel-shutdown", false, true),
        ("fence-clear-timeout", true, false),
    ] {
        let h = Harness::new(
            MockBackend::new(caps(1)),
            RealtimeDriverConfig {
                backend_close_timeout: Duration::from_millis(500),
                close_flush_timeout: Duration::from_millis(20),
                ..Default::default()
            },
        );
        let mut s = Session::start(&h.driver);
        s.open(id).await;
        let mh = h.backend.wait_handle(id).await;
        for gen in 1..=3 {
            s.append(gen, 0, CHUNK_BYTES);
            s.commit(gen, &format!("i{gen}"), CHUNK_SAMPLES);
            let _ = s.recv().await;
        }
        let gate = Arc::new(Notify::new());
        if is_clear {
            *lock(&mh.clear_gate) = Some(Arc::clone(&gate));
            s.clear(2);
            wait_until(|| lock(&mh.clears).as_slice() == [2]).await;
        } else {
            *lock(&mh.cancel_gate) = Some(Arc::clone(&gate));
            s.cancel(2, "stop");
            wait_until(|| lock(&mh.cancels).as_slice() == [2]).await;
        }
        mh.try_emit(RealtimeBackendEvent::Error(
            RealtimeBackendError::non_fatal(ErrorCode::Cancelled, "c2", Some(2)),
        ));
        mh.try_emit(RealtimeBackendEvent::Error(
            RealtimeBackendError::non_fatal(ErrorCode::ContextLengthExceeded, "e3", Some(3)),
        ));
        wait_until(|| mh.sender().capacity() == default_cap).await;
        if shutdown {
            h.registry.cancel_all().expect("cancel_all");
        } else {
            tokio::time::advance(Duration::from_millis(500)).await;
        }
        wait_zero(h.driver.accounting()).await;
        gate.notify_waiters();
        assert_eq!(
            s.expect_err(ErrorCode::ContextLengthExceeded, false)
                .await
                .utterance_generation,
            Some(3)
        );
        if shutdown {
            s.expect_closed(CloseReason::ServerShutdown).await;
        } else {
            s.expect_err(ErrorCode::EngineFailure, true).await;
            s.expect_closed(CloseReason::EngineError).await;
        }
    }
}
