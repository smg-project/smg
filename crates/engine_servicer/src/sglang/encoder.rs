//! Same-host native encoder control behind gRPC. A cancellation message is only a wakeup;
//! only an explicit released response permits the control owner to return execution permits.

use std::{
    collections::{BTreeMap, HashMap, HashSet, VecDeque},
    path::PathBuf,
    sync::{
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
        mpsc::{sync_channel, RecvTimeoutError},
        Arc, Mutex,
    },
    time::Duration,
};

use bytes::Bytes;
use futures::{future::BoxFuture, FutureExt, TryFutureExt};
use prost::Message;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use smg_grpc_client::{
    common_proto as common,
    sglang_encoder_proto::{self as ep, EncodeRequest},
    sglang_managed::{normalized_capabilities, proto::Capabilities},
    sglang_proto as sg,
};
use tokio::{
    sync::{mpsc, oneshot, watch, OwnedSemaphorePermit, Semaphore},
    time::Instant,
};
use tonic::{Request, Response, Status};
use tonic_health::pb::health_server::HealthServer;
use zeromq::{PullSocket, PushSocket, Socket, SocketRecv, SocketSend, ZmqMessage};

use crate::{health::HealthReporter, BoxStream, ServerThread, ServicerError};

const CANCEL_RECEIPT_GRACE: Duration = Duration::from_secs(30);
const MAX_TRACKED_PINGS: usize = 8;

/// Timing parameters for optional idle native-IPC liveness probing.
#[derive(Clone, Copy)]
pub(crate) struct HeartbeatConfig {
    pub(crate) interval: Duration,
    pub(crate) timeout: Duration,
}

const DEFAULT_HEARTBEAT: HeartbeatConfig = HeartbeatConfig {
    interval: Duration::from_secs(5),
    timeout: Duration::from_secs(20),
};

/// Distinguishes pre-send failures (slot may be released) from ambiguous post-send outcomes.
#[derive(Debug)]
enum NativeCallError {
    NotSent(Status),
    Ambiguous(Status),
}

impl NativeCallError {
    fn into_status(self) -> Status {
        match self {
            Self::NotSent(status) | Self::Ambiguous(status) => status,
        }
    }
}

type PendingReply = Result<Value, NativeCallError>;

/// The same-host IPC channel that sends commands to the Python native encoder runtime and reads its
/// replies.
#[derive(Clone)]
pub struct NativeEncoderLink {
    state: Arc<NativeState>,
    commands: mpsc::Sender<(CommandKind, ZmqMessage)>,
}

enum CommandKind {
    Control,
    Execute(u64),
    Ping(u64),
}

struct PendingEntry {
    sender: oneshot::Sender<PendingReply>,
    dispatch_order: Option<u64>,
}

#[derive(Default)]
struct PendingLedger {
    entries: HashMap<u64, PendingEntry>,
    next_dispatch_order: u64,
    last_ping_dispatch: Option<(u64, u64)>,
}

struct NativeState {
    sequence: AtomicU64,
    pending: Mutex<PendingLedger>,
    connected: AtomicBool,
    alive: AtomicBool,
    failed: AtomicBool,
    fatal_error: Mutex<Option<String>>,
}

#[derive(Debug, PartialEq, Eq)]
enum ReceiveOutcome {
    Ready { heartbeat: bool },
    Activity,
    Pong(u64),
    Ignored,
}

struct PendingCall {
    state: Arc<NativeState>,
    sequence: u64,
}

impl Drop for PendingCall {
    fn drop(&mut self) {
        if let Ok(mut ledger) = self.state.pending.lock() {
            ledger.entries.remove(&self.sequence);
        }
    }
}

#[derive(Deserialize)]
struct NativeReply {
    #[serde(default)]
    sequence: u64,
    #[serde(default)]
    ready: bool,
    #[serde(default)]
    heartbeat: bool,
    #[serde(default)]
    result: Value,
    error: Option<String>,
    error_code: Option<i32>,
}

impl NativeEncoderLink {
    /// Bind same-host IPC command/event sockets and spawn the writer and reader tasks.
    pub async fn bind(
        commands_endpoint: &str,
        events_endpoint: &str,
        capacity: usize,
    ) -> Result<Self, Status> {
        Self::bind_with_heartbeat(
            commands_endpoint,
            events_endpoint,
            capacity,
            DEFAULT_HEARTBEAT,
        )
        .await
    }

    pub(crate) async fn bind_with_heartbeat(
        commands_endpoint: &str,
        events_endpoint: &str,
        capacity: usize,
        heartbeat: HeartbeatConfig,
    ) -> Result<Self, Status> {
        if !commands_endpoint.starts_with("ipc://")
            || !events_endpoint.starts_with("ipc://")
            || capacity == 0
        {
            return Err(Status::invalid_argument(
                "encoder wire requires bounded same-host IPC",
            ));
        }
        if heartbeat.interval.is_zero() || heartbeat.timeout.is_zero() {
            return Err(Status::invalid_argument(
                "encoder heartbeat interval and timeout must be non-zero",
            ));
        }
        let mut commands = PushSocket::new();
        let mut events = PullSocket::new();
        commands.bind(commands_endpoint).await.map_err(wire_error)?;
        events.bind(events_endpoint).await.map_err(wire_error)?;
        let (tx, mut rx) = mpsc::channel(capacity);
        let ping_commands = tx.downgrade();
        let state = Arc::new(NativeState {
            sequence: AtomicU64::new(1),
            pending: Mutex::default(),
            connected: AtomicBool::new(false),
            alive: AtomicBool::new(false),
            failed: AtomicBool::new(false),
            fatal_error: Mutex::new(None),
        });
        let link = Self {
            state: state.clone(),
            commands: tx,
        };
        let (closed, mut closing) = watch::channel(false);
        let writer = state.clone();
        #[expect(
            clippy::disallowed_methods,
            reason = "server runtime owns the native IPC writer"
        )]
        tokio::spawn(async move {
            while let Some((kind, mut message)) = rx.recv().await {
                if let CommandKind::Ping(sequence) = kind {
                    if let Ok(mut ledger) = writer.pending.lock() {
                        ledger.next_dispatch_order += 1;
                        let order = ledger.next_dispatch_order;
                        ledger.last_ping_dispatch = Some((sequence, order));
                    }
                }
                for attempt in 0..20 {
                    match commands.send(message).await {
                        Ok(()) => {
                            if let CommandKind::Execute(sequence) = kind {
                                if let Ok(mut ledger) = writer.pending.lock() {
                                    ledger.next_dispatch_order += 1;
                                    let order = ledger.next_dispatch_order;
                                    if let Some(entry) = ledger.entries.get_mut(&sequence) {
                                        entry.dispatch_order = Some(order);
                                    }
                                }
                            }
                            break;
                        }
                        Err(zeromq::ZmqError::ReturnToSender {
                            message: returned, ..
                        }) if attempt < 19 => {
                            message = returned;
                            tokio::time::sleep(Duration::from_millis(5)).await;
                        }
                        Err(zeromq::ZmqError::ReturnToSender { .. }) => {
                            if let CommandKind::Execute(sequence) = kind {
                                if let Ok(mut ledger) = writer.pending.lock() {
                                    if let Some(entry) = ledger.entries.remove(&sequence) {
                                        let _ = entry.sender.send(Err(NativeCallError::NotSent(
                                            Status::unavailable(
                                                "native encoder IPC peer not connected",
                                            ),
                                        )));
                                    }
                                }
                            }
                            break;
                        }
                        Err(error) => {
                            writer.fail(wire_error(error));
                            closed.send_replace(true);
                            return;
                        }
                    }
                }
            }
            writer.fail_closed(Status::unavailable("native encoder command owner closed"));
            closed.send_replace(true);
        });
        #[expect(
            clippy::disallowed_methods,
            reason = "server runtime owns the native IPC reader"
        )]
        tokio::spawn(async move {
            let mut heartbeat_enabled = false;
            let mut last_reply = Instant::now();
            let mut pending_ping: Option<(u64, Instant)> = None;
            let mut sent_pings: VecDeque<u64> = VecDeque::with_capacity(MAX_TRACKED_PINGS);
            loop {
                tokio::select! {
                    biased;
                    _ = closing.wait_for(|&closed| closed) => return,
                    message = events.recv() => {
                        match message.map_err(wire_error).and_then(|m| state.receive(m)) {
                            Ok(ReceiveOutcome::Ready { heartbeat }) => {
                                last_reply = Instant::now();
                                pending_ping = None;
                                sent_pings.clear();
                                heartbeat_enabled |= heartbeat;
                            }
                            Ok(ReceiveOutcome::Activity) => {
                                last_reply = Instant::now();
                                pending_ping = None;
                                if state.connected.load(Ordering::Acquire)
                                    && !state.failed.load(Ordering::Acquire)
                                    && !state.alive.swap(true, Ordering::AcqRel)
                                {
                                    tracing::info!("native encoder IPC liveness recovered");
                                }
                            }
                            Ok(ReceiveOutcome::Pong(seq)) => {
                                if accept_pong(&mut sent_pings, seq) {
                                    last_reply = Instant::now();
                                    if pending_ping.is_some_and(|(ping_seq, _)| ping_seq == seq) {
                                        pending_ping = None;
                                    }
                                    if state.connected.load(Ordering::Acquire)
                                        && !state.failed.load(Ordering::Acquire)
                                        && !state.alive.swap(true, Ordering::AcqRel)
                                    {
                                        tracing::info!("native encoder IPC liveness recovered");
                                    }
                                }
                            }
                            Ok(ReceiveOutcome::Ignored) => {}
                            Err(error) => {
                                state.fail(error);
                                return;
                            }
                        }
                    }
                    () = tokio::time::sleep_until(
                        pending_ping.map_or_else(
                            || last_reply + heartbeat.interval,
                            |(_, deadline)| deadline,
                        )
                    ), if heartbeat_enabled => {
                        let reason = if let Some((ping_seq, _)) = pending_ping.take() {
                            if state.has_dispatched_pending_before_ping(ping_seq) {
                                // Only a dispatched execute sent ahead of this ping on the
                                // single writer can block it; newer executes must not mask a wedge.
                                last_reply = Instant::now();
                                None
                            } else {
                                Some("liveness probe timed out")
                            }
                        } else if state.has_dispatched_pending() {
                            // Dispatched requests are bounded by their own deadline and
                            // cancel_grace quarantine; skip emitting new idle pings while busy.
                            last_reply = Instant::now();
                            None
                        } else {
                            let seq = state.sequence.fetch_add(1, Ordering::Relaxed);
                            match ping_commands.upgrade().map(|sender| {
                                let frame = ZmqMessage::from(Bytes::from(format!(
                                    r#"{{"operation":"ping","sequence":{seq}}}"#
                                )));
                                sender.try_send((CommandKind::Ping(seq), frame))
                            }) {
                                Some(Ok(())) => {
                                    if sent_pings.len() == MAX_TRACKED_PINGS {
                                        sent_pings.pop_front();
                                    }
                                    sent_pings.push_back(seq);
                                    pending_ping = Some((seq, Instant::now() + heartbeat.timeout));
                                    None
                                }
                                Some(Err(mpsc::error::TrySendError::Full(_))) => {
                                    Some("command queue full during liveness probe")
                                }
                                None | Some(Err(mpsc::error::TrySendError::Closed(_))) => return,
                            }
                        };
                        if let Some(reason) = reason {
                            last_reply = Instant::now();
                            if state.alive.swap(false, Ordering::AcqRel) {
                                tracing::warn!(
                                    reason,
                                    "native encoder IPC unhealthy; marking not ready"
                                );
                            }
                        }
                    }
                }
            }
        });
        Ok(link)
    }

    fn next_sequence(&self) -> u64 {
        self.state.sequence.fetch_add(1, Ordering::Relaxed)
    }

    /// `header` must embed `sequence`, drawn from `Self::next_sequence`; replies route by it.
    async fn enqueue(
        &self,
        sequence: u64,
        header: Bytes,
        artifact: Option<Bytes>,
    ) -> Result<(PendingCall, oneshot::Receiver<PendingReply>), NativeCallError> {
        if self.state.failed.load(Ordering::Acquire) {
            return Err(NativeCallError::NotSent(Status::unavailable(
                "native encoder connection failed",
            )));
        }
        let mut message = ZmqMessage::from(header);
        if let Some(artifact) = artifact {
            message.push_back(artifact);
        }
        let (tx, rx) = oneshot::channel();
        {
            let mut ledger = self.state.pending.lock().map_err(|_| {
                NativeCallError::NotSent(Status::internal("native reply ledger poisoned"))
            })?;
            if self.state.failed.load(Ordering::Acquire) {
                return Err(NativeCallError::NotSent(Status::unavailable(
                    "native encoder connection failed",
                )));
            }
            ledger.entries.insert(
                sequence,
                PendingEntry {
                    sender: tx,
                    dispatch_order: None,
                },
            );
        }
        let pending = PendingCall {
            state: self.state.clone(),
            sequence,
        };
        if self
            .commands
            .send((CommandKind::Execute(sequence), message))
            .await
            .is_err()
        {
            self.state
                .fail(Status::unavailable("native encoder command stream closed"));
            return Err(NativeCallError::NotSent(Status::unavailable(
                "native encoder command stream closed",
            )));
        }
        Ok((pending, rx))
    }

    /// Return whether Python has connected its IPC sockets, has no fatal error, and passes
    /// liveness checks when heartbeat is negotiated.
    pub fn ready(&self) -> bool {
        !self.state.failed.load(Ordering::Acquire)
            && self.state.connected.load(Ordering::Acquire)
            && self.state.alive.load(Ordering::Acquire)
    }

    /// Terminal IPC transport or framing error recorded when the link failed, if any.
    pub fn fatal_error(&self) -> Option<String> {
        self.state
            .fatal_error
            .lock()
            .ok()
            .and_then(|guard| guard.clone())
    }

    /// Build a JSON control frame for `rid` when the native IPC link is healthy and connected.
    fn control_frame(&self, operation: &str, rid: &str) -> Option<ZmqMessage> {
        if rid.is_empty()
            || rid.len() > 256
            || self.state.failed.load(Ordering::Acquire)
            || !self.state.connected.load(Ordering::Acquire)
        {
            return None;
        }
        let header = serde_json::to_vec(&serde_json::json!({
            "operation": operation,
            "rid": rid,
        }))
        .ok()?;
        Some(ZmqMessage::from(Bytes::from(header)))
    }

    /// Tells the Python runtime, best effort, to forget `rid` when its encode fails before
    /// `execute`, so its waiters wake.
    pub fn notify_forget(&self, rid: &str) {
        if let Some(frame) = self.control_frame("forget", rid) {
            let _ = self.commands.try_send((CommandKind::Control, frame));
        }
    }

    /// Enqueue a FIFO cancellation wakeup behind `execute` without waiting for a separate reply.
    async fn send_cancel(&self, rid: &str) {
        if let Some(frame) = self.control_frame("cancel", rid) {
            let _ = self.commands.send((CommandKind::Control, frame)).await;
        }
    }
}

fn accept_pong(sent_pings: &mut VecDeque<u64>, seq: u64) -> bool {
    let Some(pos) = sent_pings.iter().position(|&s| s == seq) else {
        return false;
    };
    sent_pings.drain(..=pos);
    true
}

impl NativeState {
    fn has_dispatched_pending(&self) -> bool {
        self.pending
            .lock()
            .is_ok_and(|ledger| ledger.entries.values().any(|e| e.dispatch_order.is_some()))
    }

    fn has_dispatched_pending_before_ping(&self, ping_seq: u64) -> bool {
        self.pending
            .lock()
            .is_ok_and(|ledger| match ledger.last_ping_dispatch {
                Some((seq, ping_order)) if seq == ping_seq => ledger
                    .entries
                    .values()
                    .any(|e| e.dispatch_order.is_some_and(|order| order < ping_order)),
                _ => ledger.entries.values().any(|e| e.dispatch_order.is_some()),
            })
    }

    /// Decode one JSON reply frame from Python and resolve the matching pending waiter.
    fn receive(&self, message: ZmqMessage) -> Result<ReceiveOutcome, Status> {
        let frames = message.into_vec();
        if frames.len() != 1 || frames[0].len() > 4 * 1024 * 1024 {
            return Err(Status::data_loss("invalid native encoder reply frames"));
        }
        let reply: NativeReply = serde_json::from_slice(&frames[0]).map_err(wire_error)?;
        if reply.ready {
            self.alive.store(true, Ordering::Release);
            self.connected.store(true, Ordering::Release);
            return Ok(ReceiveOutcome::Ready {
                heartbeat: reply.heartbeat,
            });
        }
        let entry = self
            .pending
            .lock()
            .map_err(|_| Status::internal("native reply ledger poisoned"))?
            .entries
            .remove(&reply.sequence);
        if let Some(entry) = entry {
            let result = reply.error.map_or(Ok(reply.result), |error| {
                Err(NativeCallError::Ambiguous(Status::new(
                    tonic::Code::from_i32(reply.error_code.unwrap_or(13)),
                    error,
                )))
            });
            let _ = entry.sender.send(result);
            return Ok(ReceiveOutcome::Activity);
        }
        if reply.sequence != 0
            && reply.error.is_none()
            && reply.result.get("pong").and_then(Value::as_bool) == Some(true)
        {
            return Ok(ReceiveOutcome::Pong(reply.sequence));
        }
        Ok(ReceiveOutcome::Ignored)
    }

    fn fail(&self, error: Status) {
        if let Ok(mut slot) = self.fatal_error.lock() {
            slot.get_or_insert_with(|| error.message().to_string());
        }
        self.fail_closed(error);
    }

    fn fail_closed(&self, error: Status) {
        self.failed.store(true, Ordering::Release);
        if let Ok(mut ledger) = self.pending.lock() {
            for (_, entry) in ledger.entries.drain() {
                let _ = entry
                    .sender
                    .send(Err(NativeCallError::Ambiguous(error.clone())));
            }
        }
    }
}

/// Convert a transport or serialization failure into an `UNAVAILABLE` gRPC status.
fn wire_error(error: impl std::fmt::Display) -> Status {
    Status::unavailable(error.to_string())
}

const PRE_DECODE_CACHE_MAX_ENTRIES: usize = 65_536;
const VIDEO_SINGLEFLIGHT_MAX_ENTRIES: usize = 4_096;
const VIDEO_KEY_HASH_CHUNK_BYTES: usize = 256 * 1024;
const SINGLEFLIGHT_WAIT_CAP: Duration = Duration::from_secs(30);
const MAX_SINGLEFLIGHT_WAIT_ROUNDS: usize = 4;
static SHM_LINK_SEQ: AtomicU64 = AtomicU64::new(1);

/// RAII cleanup guard for a `/dev/shm` pixel payload file owned by an in-flight encoder command.
#[derive(Debug)]
pub struct ShmGuard {
    path: PathBuf,
}

impl ShmGuard {
    /// Wrap a `/dev/shm` file path so it is unlinked when dropped.
    pub fn new(path: PathBuf) -> Self {
        Self { path }
    }
}

impl Drop for ShmGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

/// Compact metadata for one preprocessed tensor batch (no protobuf pixel wrapping).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NativeBatchMeta {
    pub pixel_dtype: String,
    pub pixel_shape: Vec<u32>,
    pub pixel_offset: usize,
    pub pixel_nbytes: usize,
    pub grid_thw: Vec<[i64; 3]>,
    pub placeholder_lengths: Vec<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub second_per_grid_ts: Option<Vec<f32>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub second_per_grid_shape: Vec<u32>,
    /// Per-video temporal-group timestamps in seconds (`None` for a clip whose prefill lays it
    /// out without stamps); mutually exclusive with `second_per_grid_ts`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub video_timestamps: Option<Vec<Option<Vec<f64>>>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub item_hashes: Vec<String>,
}

/// Payload carried from the Rust encoder processor to the Python native encoder runtime.
#[derive(Debug)]
pub enum EncoderPayload {
    LegacyProto(Bytes),
    Compact {
        batches: Vec<NativeBatchMeta>,
        shm_name: Option<String>,
        shm_nbytes: usize,
        shm_guard: Option<ShmGuard>,
        inline_pixels: Option<Bytes>,
    },
}

pub struct EncoderArtifact {
    pub payload: EncoderPayload,
    pub embedding_tokens: u64,
}

impl EncoderArtifact {
    /// Construct an artifact carrying legacy serialized `GenerateRequest` protobuf bytes.
    pub fn legacy(bytes: Bytes, embedding_tokens: u64) -> Self {
        Self {
            payload: EncoderPayload::LegacyProto(bytes),
            embedding_tokens,
        }
    }
}

/// Build the compact v2 artifact JSON envelope consumed by Python's `RustPreprocessorBridge`.
pub fn compact_artifact_v2(
    shm_name: Option<&str>,
    shm_nbytes: usize,
    batches: &[NativeBatchMeta],
) -> Value {
    serde_json::json!({
        "kind": "compact",
        "shm_name": shm_name,
        "shm_nbytes": shm_nbytes,
        "batches": batches,
    })
}

#[derive(Debug, Clone)]
struct CachedSourceMeta {
    item_key_hex: String,
    grid_thw: [i64; 3],
    token_count: u32,
}

#[derive(Clone)]
struct InflightEntry {
    flight_id: u64,
    done_rx: watch::Receiver<bool>,
}

enum InflightOutcome {
    Proceed,
    Leader {
        flight_id: u64,
        keys: Vec<[u8; 32]>,
        done_tx: watch::Sender<bool>,
    },
    Wait {
        waiters: Vec<InflightEntry>,
        keys: Vec<[u8; 32]>,
    },
}

/// Releases claimed in-flight singleflight keys and wakes waiting followers on drop.
struct InflightGuard {
    runtime: Arc<EncoderRuntime>,
    flight_id: u64,
    keys: Vec<[u8; 32]>,
    done_tx: watch::Sender<bool>,
}

impl Drop for InflightGuard {
    fn drop(&mut self) {
        if let Ok(mut cache) = self.runtime.pre_decode_cache.lock() {
            cache.release_inflight(self.flight_id, &self.keys);
        }
        self.done_tx.send_replace(true);
    }
}

struct SharedVideoArtifact {
    batches: Arc<[NativeBatchMeta]>,
    shm_anchor: Option<ShmGuard>,
    shm_nbytes: usize,
    inline_pixels: Option<Bytes>,
    embedding_tokens: u64,
    backing_memory: Arc<EncoderMemory>,
    private_native_bytes: usize,
}

struct SharedVideoDispatch {
    artifact: EncoderArtifact,
    backing_memory: Arc<EncoderMemory>,
    private_native_bytes: usize,
}

#[derive(Clone)]
enum VideoFlightState {
    Running,
    Ready(Arc<SharedVideoArtifact>),
    Retry,
    Fallback,
}

struct VideoInflightEntry {
    flight_id: u64,
    state_rx: watch::Receiver<VideoFlightState>,
}

struct VideoInflightLedger {
    entries: HashMap<[u8; 32], VideoInflightEntry>,
    max_entries: usize,
    next_flight_id: u64,
}

enum VideoInflightOutcome {
    Leader {
        flight_id: u64,
        state_tx: watch::Sender<VideoFlightState>,
    },
    Wait(watch::Receiver<VideoFlightState>),
    Fallback,
}

impl VideoInflightLedger {
    fn new(max_entries: usize) -> Self {
        Self {
            entries: HashMap::new(),
            max_entries,
            next_flight_id: 0,
        }
    }

    /// Join an active leader for `key`, or claim `key` if under `max_entries`.
    fn begin_or_wait(&mut self, key: [u8; 32]) -> VideoInflightOutcome {
        if let Some(entry) = self.entries.get(&key) {
            return VideoInflightOutcome::Wait(entry.state_rx.clone());
        }
        if self.entries.len() >= self.max_entries {
            return VideoInflightOutcome::Fallback;
        }
        let flight_id = self.next_flight_id;
        self.next_flight_id = self.next_flight_id.wrapping_add(1);
        let (state_tx, state_rx) = watch::channel(VideoFlightState::Running);
        self.entries.insert(
            key,
            VideoInflightEntry {
                flight_id,
                state_rx,
            },
        );
        VideoInflightOutcome::Leader {
            flight_id,
            state_tx,
        }
    }

    /// Guard removal with `flight_id` so a retired leader cannot evict a re-elected leader's entry.
    fn release(&mut self, flight_id: u64, key: [u8; 32]) {
        if self
            .entries
            .get(&key)
            .is_some_and(|entry| entry.flight_id == flight_id)
        {
            self.entries.remove(&key);
        }
    }
}

/// Releases an ephemeral video preprocessing claim on drop or publishes its shared compact output.
struct VideoInflightGuard {
    runtime: Arc<EncoderRuntime>,
    flight_id: u64,
    key: Option<[u8; 32]>,
    state_tx: watch::Sender<VideoFlightState>,
}

impl VideoInflightGuard {
    fn remove_entry(&mut self) {
        if let Some(key) = self.key.take() {
            if let Ok(mut ledger) = self.runtime.video_inflight.lock() {
                ledger.release(self.flight_id, key);
            }
        }
    }

    /// Drop the in-flight key and signal waiting followers to fall back without re-electing.
    fn fail_fallback(mut self) {
        self.remove_entry();
        self.state_tx.send_replace(VideoFlightState::Fallback);
    }

    /// Remove the in-flight key and hand waiting followers an ephemeral shared artifact backed by
    /// only the shared storage reservation; when `keep_for_leader` is false, hand the original SHM
    /// anchor directly to followers without creating a leader link.
    fn publish_compact(
        mut self,
        mut artifact: EncoderArtifact,
        memory: &Arc<EncoderMemory>,
        keep_for_leader: bool,
    ) -> (EncoderArtifact, Option<Arc<EncoderMemory>>) {
        self.remove_entry();
        if self.state_tx.receiver_count() == 0 || self.runtime.draining.load(Ordering::Acquire) {
            self.state_tx.send_replace(VideoFlightState::Fallback);
            return (artifact, None);
        }
        let EncoderPayload::Compact {
            batches,
            shm_name,
            shm_nbytes,
            shm_guard,
            inline_pixels,
        } = &mut artifact.payload
        else {
            self.state_tx.send_replace(VideoFlightState::Fallback);
            return (artifact, None);
        };
        let shm_anchor = match (&*shm_name, shm_guard.as_ref()) {
            (Some(_), Some(_)) if !keep_for_leader => {
                *shm_name = None;
                shm_guard.take()
            }
            (Some(_), Some(anchor)) => match hard_link_shm(anchor) {
                Ok((link_name, link_guard)) => {
                    *shm_name = Some(link_name);
                    shm_guard.replace(link_guard)
                }
                Err(error) => {
                    tracing::debug!(%error, "video singleflight hard_link failed; falling back");
                    self.state_tx.send_replace(VideoFlightState::Fallback);
                    return (artifact, None);
                }
            },
            (None, None) => None,
            _ => {
                self.state_tx.send_replace(VideoFlightState::Fallback);
                return (artifact, None);
            }
        };
        let backing_bytes = if shm_anchor.is_some() || inline_pixels.is_some() {
            compact_wire_bytes(batches, *shm_nbytes, inline_pixels.as_ref())
        } else {
            0
        };
        let (backing_memory, private_native_bytes) = memory.split_shared(backing_bytes);
        if !keep_for_leader {
            memory.release();
        }
        let shared = Arc::new(SharedVideoArtifact {
            batches: Arc::from(batches.as_slice()),
            shm_anchor,
            shm_nbytes: *shm_nbytes,
            inline_pixels: inline_pixels.clone(),
            embedding_tokens: artifact.embedding_tokens,
            backing_memory: backing_memory.clone(),
            private_native_bytes,
        });
        self.state_tx.send_replace(VideoFlightState::Ready(shared));
        let leader_backing = keep_for_leader.then_some(backing_memory);
        (artifact, leader_backing)
    }
}

fn compact_wire_bytes(
    batches: &[NativeBatchMeta],
    shm_nbytes: usize,
    inline_pixels: Option<&Bytes>,
) -> usize {
    batches
        .last()
        .map_or(0, |batch| {
            batch.pixel_offset.saturating_add(batch.pixel_nbytes)
        })
        .max(shm_nbytes)
        .max(inline_pixels.map_or(0, Bytes::len))
}

impl Drop for VideoInflightGuard {
    fn drop(&mut self) {
        if self.key.is_some() {
            self.remove_entry();
            self.state_tx.send_replace(VideoFlightState::Retry);
        }
    }
}

enum FlightGuard {
    Image(
        #[expect(
            dead_code,
            reason = "held for InflightGuard::drop to release image singleflight keys"
        )]
        InflightGuard,
    ),
    Video(VideoInflightGuard),
}

enum VideoFlightRole {
    Leader(VideoInflightGuard),
    Shared(SharedVideoDispatch),
    Fallback,
}

/// Create an O(1) sibling hard link under the same SHM directory so each request owns its unlink.
fn hard_link_shm(anchor: &ShmGuard) -> std::io::Result<(String, ShmGuard)> {
    let dir = anchor
        .path
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
        .ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "missing SHM parent directory",
            )
        })?;
    let seq = SHM_LINK_SEQ.fetch_add(1, Ordering::Relaxed);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|duration| duration.as_nanos())
        .unwrap_or_default();
    let link_name = format!("smg-epd-{}-{nanos}-sf-{seq}.bin", std::process::id());
    let link_path = dir.join(&link_name);
    std::fs::hard_link(&anchor.path, &link_path)?;
    Ok((link_name, ShmGuard::new(link_path)))
}

struct PreDecodeCache {
    by_source: HashMap<[u8; 32], (CachedSourceMeta, u64)>,
    order: VecDeque<([u8; 32], u64)>,
    by_item_key: HashMap<String, Vec<[u8; 32]>>,
    inflight: HashMap<[u8; 32], InflightEntry>,
    max_entries: usize,
    next_gen: u64,
    next_flight_id: u64,
}

impl PreDecodeCache {
    fn new(max_entries: usize) -> Self {
        Self {
            by_source: HashMap::new(),
            order: VecDeque::new(),
            by_item_key: HashMap::new(),
            inflight: HashMap::new(),
            max_entries,
            next_gen: 0,
            next_flight_id: 0,
        }
    }

    /// Return waiters for any unwaited in-flight uncached keys without claiming new ones, or
    /// atomically claim remaining unwaited uncached keys (up to `max_entries`) as one leader.
    fn begin_or_wait(
        &mut self,
        source_keys: &[Option<[u8; 32]>],
        waited_keys: &HashSet<[u8; 32]>,
    ) -> InflightOutcome {
        let mut waiters: Vec<InflightEntry> = Vec::new();
        let mut seen_flights: HashSet<u64> = HashSet::new();
        let mut awaited_keys: Vec<[u8; 32]> = Vec::new();
        let mut uncached: Vec<[u8; 32]> = Vec::new();
        for key in source_keys.iter().flatten().copied() {
            if self.by_source.contains_key(&key) || waited_keys.contains(&key) {
                continue;
            }
            if let Some(entry) = self.inflight.get(&key) {
                if seen_flights.insert(entry.flight_id) {
                    waiters.push(entry.clone());
                }
                awaited_keys.push(key);
            } else if waiters.is_empty() {
                uncached.push(key);
            }
        }
        if !waiters.is_empty() {
            return InflightOutcome::Wait {
                waiters,
                keys: awaited_keys,
            };
        }
        if uncached.is_empty() {
            return InflightOutcome::Proceed;
        }
        if uncached.len() > 1 {
            uncached.sort_unstable();
            uncached.dedup();
        }
        let available = self.max_entries.saturating_sub(self.inflight.len());
        if available == 0 {
            return InflightOutcome::Proceed;
        }
        uncached.truncate(available);
        let flight_id = self.next_flight_id;
        self.next_flight_id = self.next_flight_id.wrapping_add(1);
        let (done_tx, done_rx) = watch::channel(false);
        for &key in &uncached {
            self.inflight.insert(
                key,
                InflightEntry {
                    flight_id,
                    done_rx: done_rx.clone(),
                },
            );
        }
        InflightOutcome::Leader {
            flight_id,
            keys: uncached,
            done_tx,
        }
    }

    /// Remove `keys` from `inflight` if they are still owned by `flight_id`.
    fn release_inflight(&mut self, flight_id: u64, keys: &[[u8; 32]]) {
        for key in keys {
            if self
                .inflight
                .get(key)
                .is_some_and(|entry| entry.flight_id == flight_id)
            {
                self.inflight.remove(key);
            }
        }
    }

    /// Partition `source_keys` into per-index cached hits and uncached miss indices in prompt order.
    fn lookup_partial(
        &self,
        source_keys: &[Option<[u8; 32]>],
    ) -> (Vec<(usize, CachedSourceMeta)>, Vec<usize>) {
        let mut hits = Vec::new();
        let mut miss_indices = Vec::new();
        for (idx, maybe_key) in source_keys.iter().enumerate() {
            if let Some((meta, _)) = maybe_key.and_then(|src| self.by_source.get(&src)) {
                hits.push((idx, meta.clone()));
            } else {
                miss_indices.push(idx);
            }
        }
        (hits, miss_indices)
    }

    fn insert(&mut self, source_key: [u8; 32], meta: CachedSourceMeta) {
        if self.max_entries == 0 {
            return;
        }
        let entry_gen = if let Some((prev, prev_gen)) = self.by_source.get(&source_key) {
            if prev.item_key_hex == meta.item_key_hex
                && prev.grid_thw == meta.grid_thw
                && prev.token_count == meta.token_count
            {
                return;
            }
            let prev_gen = *prev_gen;
            let old_key = prev.item_key_hex.clone();
            if let Some(list) = self.by_item_key.get_mut(&old_key) {
                list.retain(|k| *k != source_key);
                if list.is_empty() {
                    self.by_item_key.remove(&old_key);
                }
            }
            prev_gen
        } else {
            while self.by_source.len() >= self.max_entries {
                let Some((oldest, oldest_gen)) = self.order.pop_front() else {
                    break;
                };
                let matches_gen = self
                    .by_source
                    .get(&oldest)
                    .is_some_and(|(_, current_gen)| *current_gen == oldest_gen);
                if !matches_gen {
                    continue;
                }
                if let Some((evicted, _)) = self.by_source.remove(&oldest) {
                    if let Some(list) = self.by_item_key.get_mut(&evicted.item_key_hex) {
                        list.retain(|k| *k != oldest);
                        if list.is_empty() {
                            self.by_item_key.remove(&evicted.item_key_hex);
                        }
                    }
                }
            }
            if self.order.len() >= self.max_entries.saturating_mul(2) {
                self.order.retain(|(k, g)| {
                    self.by_source
                        .get(k)
                        .is_some_and(|(_, current_gen)| current_gen == g)
                });
            }
            let generation = self.next_gen;
            self.next_gen = self.next_gen.wrapping_add(1);
            self.order.push_back((source_key, generation));
            generation
        };
        self.by_item_key
            .entry(meta.item_key_hex.clone())
            .or_default()
            .push(source_key);
        self.by_source.insert(source_key, (meta, entry_gen));
    }

    fn evict_item_keys<'a>(&mut self, keys: impl IntoIterator<Item = &'a str>) {
        for key in keys {
            if let Some(sources) = self.by_item_key.remove(key) {
                for src in sources {
                    self.by_source.remove(&src);
                }
            }
        }
    }
}

/// Classify an inline `data:` item's detail hint; remote URLs or unknown hints return `None`.
fn inline_detail_tag(item: &EncoderMediaItem) -> Option<u8> {
    if !item
        .url
        .as_bytes()
        .get(..5)
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case(b"data:"))
    {
        return None;
    }
    match item.detail.as_deref() {
        None | Some("") => Some(0u8),
        Some(d) if d.eq_ignore_ascii_case("auto") || d.eq_ignore_ascii_case("default") => Some(1u8),
        Some(d) if d.eq_ignore_ascii_case("low") => Some(2u8),
        Some(d) if d.eq_ignore_ascii_case("high") => Some(3u8),
        Some(_) => None,
    }
}

/// Remote URLs (`http:`/`https:`) return `None` because their bytes may change remotely.
fn compute_source_key(modality: EncoderModality, item: &EncoderMediaItem) -> Option<[u8; 32]> {
    if modality != EncoderModality::Image {
        return None;
    }
    let detail_tag = inline_detail_tag(item)?;
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"smg-epd-src-v1\0");
    hasher.update(modality.as_str().as_bytes());
    hasher.update(&[detail_tag]);
    hasher.update(&(item.url.len() as u64).to_le_bytes());
    hasher.update(item.url.as_bytes());
    Some(*hasher.finalize().as_bytes())
}

/// Validate inline video eligibility up front so mixed inline/remote requests avoid hashing bytes.
fn new_video_flight_hasher(
    modality: EncoderModality,
    items: &[EncoderMediaItem],
) -> Option<blake3::Hasher> {
    if modality != EncoderModality::Video
        || items.is_empty()
        || items.iter().any(|item| inline_detail_tag(item).is_none())
    {
        return None;
    }
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"smg-epd-video-sf-v1\0");
    hasher.update(&(items.len() as u64).to_le_bytes());
    Some(hasher)
}

/// Hash all inline video items and detail hints in prompt order into one ephemeral singleflight key.
#[cfg(test)]
fn compute_video_flight_key(
    modality: EncoderModality,
    items: &[EncoderMediaItem],
) -> Option<[u8; 32]> {
    let mut hasher = new_video_flight_hasher(modality, items)?;
    for item in items {
        let detail_tag = inline_detail_tag(item)?;
        hasher.update(&[detail_tag]);
        hasher.update(&(item.url.len() as u64).to_le_bytes());
        hasher.update(item.url.as_bytes());
    }
    Some(*hasher.finalize().as_bytes())
}

/// Media modality handled by one managed encoder request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EncoderModality {
    Image,
    Video,
}

impl EncoderModality {
    /// Return the lowercase protocol label (`"image"` or `"video"`).
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Image => "image",
            Self::Video => "video",
        }
    }

    /// Parse the optional protobuf modality string, defaulting empty values to image.
    pub fn from_proto(raw: &str) -> Result<Self, Status> {
        if raw.is_empty() || raw.eq_ignore_ascii_case("image") {
            Ok(Self::Image)
        } else if raw.eq_ignore_ascii_case("video") {
            Ok(Self::Video)
        } else {
            Err(Status::invalid_argument(
                "managed encoder supports image and video modalities only",
            ))
        }
    }
}

/// One media URL and its optional `detail` hint, as the gateway forwards them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EncoderMediaItem {
    pub url: String,
    pub detail: Option<String>,
}

pub type EncoderProcessor = Arc<
    dyn Fn(
            EncoderModality,
            Vec<EncoderMediaItem>,
            Arc<EncoderMemory>,
        ) -> BoxFuture<'static, Result<EncoderArtifact, Status>>
        + Send
        + Sync,
>;

struct CpuBudget {
    capacity: usize,
    used: AtomicUsize,
}

/// CPU bytes reserved by one request or native staging operation.
pub struct EncoderMemory {
    budget: Arc<CpuBudget>,
    reserved: AtomicUsize,
}

impl EncoderMemory {
    /// Reserves `bytes` of the shared CPU budget, to call before allocating them;
    /// `resource_exhausted` when the budget lacks room.
    pub fn reserve(&self, bytes: usize) -> Result<(), Status> {
        self.budget
            .used
            .try_update(Ordering::AcqRel, Ordering::Acquire, |used| {
                used.checked_add(bytes)
                    .filter(|&total| total <= self.budget.capacity)
            })
            .map_err(|used| {
                Status::resource_exhausted(format!(
                    "encoder CPU memory budget exhausted (requested {bytes}, available {} bytes)",
                    self.budget.capacity - used,
                ))
            })?;
        self.reserved.fetch_add(bytes, Ordering::Relaxed);
        Ok(())
    }

    /// Replace the preprocessing charge after it has finished and before native IPC.
    pub fn reserve_handoff(&self, bytes: usize) -> Result<(), Status> {
        let reserved = self.reserved.fetch_min(bytes, Ordering::Relaxed);
        if bytes > reserved {
            return self.reserve(bytes - reserved);
        }
        self.budget
            .used
            .fetch_sub(reserved - bytes, Ordering::AcqRel);
        Ok(())
    }

    /// Transfer up to `bytes` of this reservation into a shared backing guard without changing
    /// `self.budget.used`, returning `(shared_backing, remaining_private_bytes)`.
    fn split_shared(&self, bytes: usize) -> (Arc<Self>, usize) {
        let mut transferred = 0usize;
        let mut remaining = 0usize;
        let _ = self
            .reserved
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |reserved| {
                transferred = reserved.min(bytes);
                remaining = reserved - transferred;
                Some(remaining)
            });
        (
            Arc::new(Self {
                budget: self.budget.clone(),
                reserved: AtomicUsize::new(transferred),
            }),
            remaining,
        )
    }

    /// Release the remaining reservation back to `self.budget.used` immediately.
    fn release(&self) {
        let reserved = self.reserved.swap(0, Ordering::Relaxed);
        if reserved > 0 {
            self.budget.used.fetch_sub(reserved, Ordering::AcqRel);
        }
    }

    /// Quarantine the reservation when native release cannot be confirmed.
    fn forget(&self) {
        self.reserved.store(0, Ordering::Relaxed);
    }
}

impl Drop for EncoderMemory {
    fn drop(&mut self) {
        self.budget
            .used
            .fetch_sub(*self.reserved.get_mut(), Ordering::AcqRel);
    }
}

#[derive(Clone, Deserialize)]
pub struct EncoderConfig {
    pub max_active: usize,
    pub max_cpu: usize,
    pub execution_capacity: usize,
    pub max_images: usize,
    pub max_control_bytes: usize,
    #[serde(default)]
    pub max_queued_control_bytes: usize,
    #[serde(default)]
    pub max_cpu_work_bytes: Option<usize>,
    #[serde(default)]
    pub control_listen: String,
    #[serde(default)]
    pub native_commands: String,
    #[serde(default)]
    pub native_events: String,
    #[serde(default)]
    pub model_path: String,
    #[serde(default)]
    pub tokenizer_path: String,
    #[serde(default)]
    pub served_model_name: String,
    #[serde(default)]
    pub model_type: String,
    #[serde(default)]
    pub mm_item_limits: String,
    /// Rank-zero per-item embedding cache budget in bytes.
    /// `Some(0)` disables the pre-decode index; `Some(n > 0)` enables it (including for
    /// `tp_size > 1`); `None` keeps the legacy default (enabled for `tp_size == 1` only).
    #[serde(default)]
    pub item_cache_bytes: Option<u64>,
    /// Effective per-request image item limit enforced by the worker media pipeline
    /// (incorporating `--limit-mm-per-prompt`, `SMG_IMAGE_MAX_COUNT`, and the model spec).
    /// `None` defers solely to `max_images` and the processor.
    #[serde(default)]
    pub max_image_items: Option<usize>,
    /// Source description for `max_image_items` (e.g. `"SMG_IMAGE_MAX_COUNT"`),
    /// matching `WorkerMediaPipeline`'s rejection text.
    #[serde(default)]
    pub max_image_items_source: Option<String>,
    /// Whether the companion native Python encoder accepts `artifact_v2.kind = "partial_cache_hit"`.
    /// Defaults to `false` so older launchers remain on the all-hit / full-decode contract.
    #[serde(default)]
    pub partial_cache_hit: bool,
    #[serde(flatten)]
    pub capabilities: Capabilities,
}

fn trace_headers_retained_bytes(headers: &BTreeMap<String, String>) -> usize {
    headers.iter().fold(0usize, |acc, (key, value)| {
        acc.saturating_add(key.len()).saturating_add(value.len())
    })
}

fn fit_trace_headers(
    headers: Option<BTreeMap<String, String>>,
    budget: usize,
    rid: &str,
) -> Option<BTreeMap<String, String>> {
    let mut headers = headers.filter(|headers| !headers.is_empty())?;
    if trace_headers_retained_bytes(&headers) <= budget {
        return Some(headers);
    }
    if headers.remove("tracestate").is_some()
        && !headers.is_empty()
        && trace_headers_retained_bytes(&headers) <= budget
    {
        tracing::debug!(
            rid,
            budget,
            "trimmed tracestate from queued encoder trace headers to fit control budget"
        );
        return Some(headers);
    }
    tracing::debug!(
        rid,
        budget,
        "dropped queued encoder trace headers to fit control budget"
    );
    None
}

struct EncodeOwner {
    deadline: Instant,
    cancel: watch::Sender<bool>,
    result: watch::Sender<Option<Result<(), Status>>>,
    running: AtomicBool,
    queued_control_bytes: AtomicUsize,
}

#[derive(Default)]
struct OwnerLedger {
    owners: HashMap<String, Arc<EncodeOwner>>,
    queued_control_bytes: usize,
}

/// Execution permits return only on an explicit native release receipt.
pub struct EncoderRuntime {
    config: EncoderConfig,
    max_queued_control_bytes: usize,
    native: NativeEncoderLink,
    processor: EncoderProcessor,
    owners: Mutex<OwnerLedger>,
    pre_decode_cache: Mutex<PreDecodeCache>,
    video_inflight: Mutex<VideoInflightLedger>,
    execution: Arc<Semaphore>,
    cpu: Arc<Semaphore>,
    cpu_budget: Arc<CpuBudget>,
    draining: AtomicBool,
    drain_tx: watch::Sender<bool>,
    warmup_inflight: AtomicUsize,
    quarantined: AtomicUsize,
    fatal: Mutex<Option<String>>,
    cancel_grace: Duration,
    singleflight_wait_cap: Duration,
}

impl EncoderRuntime {
    /// Create a managed encoder runtime with the default post-cancel receipt grace period.
    pub fn new(
        config: EncoderConfig,
        native: NativeEncoderLink,
        processor: EncoderProcessor,
    ) -> Result<Arc<Self>, Status> {
        Self::with_cancel_grace(config, native, processor, CANCEL_RECEIPT_GRACE)
    }

    pub(crate) fn with_cancel_grace(
        config: EncoderConfig,
        native: NativeEncoderLink,
        processor: EncoderProcessor,
        cancel_grace: Duration,
    ) -> Result<Arc<Self>, Status> {
        Self::with_timeouts(
            config,
            native,
            processor,
            cancel_grace,
            SINGLEFLIGHT_WAIT_CAP,
        )
    }

    /// Construct a runtime with explicit post-cancel receipt grace and singleflight wait cap.
    fn with_timeouts(
        config: EncoderConfig,
        native: NativeEncoderLink,
        processor: EncoderProcessor,
        cancel_grace: Duration,
        singleflight_wait_cap: Duration,
    ) -> Result<Arc<Self>, Status> {
        if config.max_active == 0
            || config.max_cpu == 0
            || config.max_cpu_work_bytes == Some(0)
            || config.execution_capacity == 0
            || config.execution_capacity > config.max_active
            || config.max_cpu > Semaphore::MAX_PERMITS
            || config.execution_capacity > Semaphore::MAX_PERMITS
        {
            return Err(Status::invalid_argument("invalid encoder control limits"));
        }
        let max_queued_control_bytes = if config.max_queued_control_bytes > 0 {
            config.max_queued_control_bytes
        } else {
            config.max_active.saturating_mul(config.max_control_bytes)
        };
        let (drain_tx, _) = watch::channel(false);
        Ok(Arc::new(Self {
            execution: Arc::new(Semaphore::new(config.execution_capacity)),
            cpu: Arc::new(Semaphore::new(config.max_cpu)),
            cpu_budget: Arc::new(CpuBudget {
                capacity: config.max_cpu_work_bytes.unwrap_or(usize::MAX),
                used: AtomicUsize::new(0),
            }),
            max_queued_control_bytes,
            config,
            native,
            processor,
            owners: Mutex::new(OwnerLedger::default()),
            pre_decode_cache: Mutex::new(PreDecodeCache::new(PRE_DECODE_CACHE_MAX_ENTRIES)),
            video_inflight: Mutex::new(VideoInflightLedger::new(VIDEO_SINGLEFLIGHT_MAX_ENTRIES)),
            draining: AtomicBool::new(false),
            drain_tx,
            warmup_inflight: AtomicUsize::new(0),
            quarantined: AtomicUsize::new(0),
            fatal: Mutex::new(None),
            cancel_grace,
            singleflight_wait_cap,
        }))
    }

    fn cpu_memory(&self) -> Arc<EncoderMemory> {
        Arc::new(EncoderMemory {
            budget: self.cpu_budget.clone(),
            reserved: AtomicUsize::new(0),
        })
    }

    /// The error recorded when a native release could not be confirmed or the native IPC link
    /// failed fatally, after which the encoder must be shut down; `None` while there is none.
    pub fn fatal_error(&self) -> Option<String> {
        self.fatal
            .lock()
            .ok()
            .and_then(|guard| guard.clone())
            .or_else(|| self.native.fatal_error())
    }

    /// Whether the encoder accepts new requests: not draining, no reservation quarantined and its
    /// native IPC link ready.
    pub fn ready(&self) -> bool {
        !self.draining.load(Ordering::Acquire)
            && self.quarantined.load(Ordering::Acquire) == 0
            && self.native.ready()
    }

    /// The `(running, waiting)` counts of the encode requests admitted and not yet finished.
    pub fn loads(&self) -> (usize, usize) {
        self.owners.lock().map_or((0, 0), |ledger| {
            ledger
                .owners
                .values()
                .fold((0, 0), |(running, waiting), owner| {
                    if owner.running.load(Ordering::Acquire) {
                        (running + 1, waiting)
                    } else {
                        (running, waiting + 1)
                    }
                })
        })
    }

    /// Admit an encode RPC, spawn an independent execution owner, and observe its outcome.
    pub async fn encode(
        self: &Arc<Self>,
        request: EncodeRequest,
        remaining: Duration,
    ) -> Result<(), Status> {
        self.encode_with_trace(request, remaining, None).await
    }

    /// Admit an encode RPC with optional W3C trace headers, spawn an independent execution owner,
    /// and observe its outcome.
    pub async fn encode_with_trace(
        self: &Arc<Self>,
        request: EncodeRequest,
        remaining: Duration,
        trace_headers: Option<BTreeMap<String, String>>,
    ) -> Result<(), Status> {
        if !self.ready() {
            self.forget_unowned(&request.req_id);
            return Err(Status::unavailable("encoder is not ready"));
        }
        let (owner, modality, trace_headers) = match self.admit(&request, remaining, trace_headers)
        {
            Ok(admitted) => admitted,
            Err(status) => {
                self.forget_unowned(&request.req_id);
                return Err(status);
            }
        };
        let runtime = self.clone();
        let execution_owner = owner.clone();
        #[expect(
            clippy::disallowed_methods,
            reason = "registry owns preprocessing/native work independently of RPC observers"
        )]
        tokio::spawn(async move {
            runtime
                .execute(request, modality, execution_owner, trace_headers)
                .await;
        });
        let _observer = CancelOnDrop(owner.cancel.clone());
        let mut result = owner.result.subscribe();
        loop {
            if let Some(result) = result.borrow().clone() {
                return result;
            }
            result
                .changed()
                .await
                .map_err(|_| Status::unavailable("encoder owner lost"))?;
        }
    }

    /// Validate request framing, effective image count limits, and admission budgets before queuing.
    #[expect(
        clippy::type_complexity,
        reason = "internal admission tuple pairs owner, modality, and bounded trace headers"
    )]
    fn admit(
        &self,
        request: &EncodeRequest,
        remaining: Duration,
        trace_headers: Option<BTreeMap<String, String>>,
    ) -> Result<
        (
            Arc<EncodeOwner>,
            EncoderModality,
            Option<BTreeMap<String, String>>,
        ),
        Status,
    > {
        let modality = EncoderModality::from_proto(&request.modality)?;
        let control_bytes = request.encoded_len();
        if remaining.is_zero()
            || remaining > Duration::from_secs(122)
            || request.req_id.is_empty()
            || request.req_id.len() > 256
            || request.num_parts == 0
            || request.num_parts as usize > self.config.max_images.max(2)
            || request.part_idx >= request.num_parts
            || request.mm_items.is_empty()
            || request.mm_items.len() > self.config.max_images
            || (!request.item_options.is_empty()
                && (request.item_options.len() != request.mm_items.len()
                    || request
                        .item_options
                        .iter()
                        .any(|opt| !is_valid_detail(&opt.detail))))
            || control_bytes > self.config.max_control_bytes
            || request.prefill_host.is_empty()
            || request.prefill_host.len() > 256
        {
            return Err(Status::invalid_argument("invalid encoder request/deadline"));
        }
        if modality == EncoderModality::Image {
            if let Some(limit) = self.config.max_image_items {
                let count = request.mm_items.len();
                if count > limit {
                    let message = match self.config.max_image_items_source.as_deref() {
                        Some(source) if !source.is_empty() => format!(
                            "media_refs carries {count} image items, above this worker's limit of {limit} ({source})"
                        ),
                        _ => format!(
                            "media_refs carries {count} image items, above this worker's limit of {limit}"
                        ),
                    };
                    return Err(Status::invalid_argument(message));
                }
            }
        }
        let deadline = Instant::now() + remaining;
        let mut ledger = self
            .owners
            .lock()
            .map_err(|_| Status::internal("encoder ledger poisoned"))?;
        if ledger.owners.contains_key(&request.req_id) {
            return Err(Status::already_exists("duplicate native request"));
        }
        if self.draining.load(Ordering::Acquire) || ledger.owners.len() >= self.config.max_active {
            return Err(Status::resource_exhausted("encoder admission full"));
        }
        if ledger.queued_control_bytes.saturating_add(control_bytes) > self.max_queued_control_bytes
        {
            return Err(Status::resource_exhausted(
                "encoder queued control memory full",
            ));
        }
        let queue_headroom = self
            .max_queued_control_bytes
            .saturating_sub(ledger.queued_control_bytes.saturating_add(control_bytes));
        let trace_headers = fit_trace_headers(
            trace_headers,
            queue_headroom.min(self.config.max_control_bytes),
            &request.req_id,
        );
        let total_control_bytes = control_bytes.saturating_add(
            trace_headers
                .as_ref()
                .map_or(0, trace_headers_retained_bytes),
        );
        let owner = Arc::new(EncodeOwner {
            deadline,
            cancel: watch::channel(false).0,
            result: watch::channel(None).0,
            running: AtomicBool::new(false),
            queued_control_bytes: AtomicUsize::new(total_control_bytes),
        });
        ledger.queued_control_bytes = ledger
            .queued_control_bytes
            .saturating_add(total_control_bytes);
        ledger.owners.insert(request.req_id.clone(), owner.clone());
        Ok((owner, modality, trace_headers))
    }

    /// Refund up to `discard_bytes` of `owner`'s queued control charge after dropping discarded
    /// payload fields while keeping still-retained control fields (`trace_headers`, ids) billed.
    fn release_queued_control_bytes(&self, owner: &EncodeOwner, discard_bytes: usize) {
        if discard_bytes == 0 {
            return;
        }
        let mut refunded = 0usize;
        let _ =
            owner
                .queued_control_bytes
                .try_update(Ordering::AcqRel, Ordering::Acquire, |bytes| {
                    refunded = bytes.min(discard_bytes);
                    (refunded > 0).then_some(bytes - refunded)
                });
        if refunded > 0 {
            if let Ok(mut ledger) = self.owners.lock() {
                ledger.queued_control_bytes = ledger.queued_control_bytes.saturating_sub(refunded);
            }
        }
    }

    fn release_queued_control(&self, owner: &EncodeOwner) {
        let bytes = owner.queued_control_bytes.swap(0, Ordering::AcqRel);
        if bytes > 0 {
            if let Ok(mut ledger) = self.owners.lock() {
                ledger.queued_control_bytes = ledger.queued_control_bytes.saturating_sub(bytes);
            }
        }
    }

    fn release_owner(&self, rid: &str) {
        if let Ok(mut ledger) = self.owners.lock() {
            if let Some(owner) = ledger.owners.remove(rid) {
                let bytes = owner.queued_control_bytes.swap(0, Ordering::AcqRel);
                ledger.queued_control_bytes = ledger.queued_control_bytes.saturating_sub(bytes);
            }
        }
    }

    fn forget_unowned(&self, rid: &str) {
        if self
            .owners
            .lock()
            .is_ok_and(|ledger| !ledger.owners.contains_key(rid))
        {
            self.native.notify_forget(rid);
        }
    }

    fn apply_cache_feedback(
        &self,
        receipt: &Value,
        source_keys: &[Option<[u8; 32]>],
        item_metas: Option<&[([i64; 3], u32)]>,
    ) {
        let evicted = receipt.get("cache_evicted").and_then(Value::as_array);
        let resident = receipt.get("cache_resident").and_then(Value::as_array);
        let has_error = receipt.get("error").and_then(Value::as_str).is_some();
        if evicted.is_none() && (has_error || resident.is_none()) {
            return;
        }
        let Ok(mut cache) = self.pre_decode_cache.lock() else {
            return;
        };
        if let Some(evicted_keys) = evicted {
            cache.evict_item_keys(evicted_keys.iter().filter_map(Value::as_str));
        }
        if !has_error {
            if let (Some(resident_keys), Some(metas)) = (resident, item_metas) {
                if resident_keys.len() == source_keys.len() && metas.len() == source_keys.len() {
                    for ((src_key, key_val), &(grid_thw, token_count)) in
                        source_keys.iter().zip(resident_keys).zip(metas)
                    {
                        if let (Some(src), Some(key_hex)) = (*src_key, key_val.as_str()) {
                            if !key_hex.is_empty() {
                                cache.insert(
                                    src,
                                    CachedSourceMeta {
                                        item_key_hex: key_hex.to_owned(),
                                        grid_thw,
                                        token_count,
                                    },
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    /// Serialize one `execute` command with `sequence` and optional `trace_headers`, trimming
    /// `tracestate` then `trace_headers` while the wire bytes exceed `max_control_bytes`.
    fn frame_execute_command(
        &self,
        rid: &str,
        mut command: Value,
        sequence: u64,
        trace_headers: Option<&BTreeMap<String, String>>,
    ) -> Result<Bytes, NativeCallError> {
        let fields = command.as_object_mut().ok_or_else(|| {
            NativeCallError::NotSent(Status::internal("native encoder command must be an object"))
        })?;
        fields.insert("sequence".into(), sequence.into());
        let has_trace = match trace_headers {
            Some(headers) if !headers.is_empty() => {
                fields.insert("trace_headers".into(), serde_json::json!(headers));
                true
            }
            _ => false,
        };
        let serialize = |value: &Value| {
            serde_json::to_vec(value)
                .map_err(wire_error)
                .map_err(NativeCallError::NotSent)
        };
        let mut header = serialize(&command)?;
        if header.len() > self.config.max_control_bytes && has_trace {
            let dropped_tracestate = command
                .as_object_mut()
                .and_then(|fields| fields.get_mut("trace_headers"))
                .and_then(Value::as_object_mut)
                .is_some_and(|trace| trace.remove("tracestate").is_some());
            if dropped_tracestate {
                if command
                    .get("trace_headers")
                    .and_then(Value::as_object)
                    .is_some_and(serde_json::Map::is_empty)
                {
                    if let Some(fields) = command.as_object_mut() {
                        fields.remove("trace_headers");
                    }
                }
                header = serialize(&command)?;
                if header.len() <= self.config.max_control_bytes {
                    tracing::debug!(
                        rid,
                        max_control_bytes = self.config.max_control_bytes,
                        "trimmed tracestate from native encoder command to fit max_control_bytes"
                    );
                }
            }
            if header.len() > self.config.max_control_bytes
                && command
                    .as_object_mut()
                    .is_some_and(|fields| fields.remove("trace_headers").is_some())
            {
                tracing::debug!(
                    rid,
                    max_control_bytes = self.config.max_control_bytes,
                    "dropped trace_headers from native encoder command to fit max_control_bytes"
                );
                header = serialize(&command)?;
            }
        }
        if header.len() > self.config.max_control_bytes {
            return Err(NativeCallError::NotSent(Status::invalid_argument(
                "serialized native encoder command exceeds max_control_bytes",
            )));
        }
        Ok(Bytes::from(header))
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal helper carries wire command, trace headers, cancel watch, and singleflight guard"
    )]
    async fn send_and_await_execute(
        &self,
        rid: &str,
        command: Value,
        binary_frame: Option<Bytes>,
        trace_headers: Option<&BTreeMap<String, String>>,
        cancelled: &mut watch::Receiver<bool>,
        inflight: &mut Option<FlightGuard>,
        owner: &Arc<EncodeOwner>,
    ) -> (PendingReply, bool) {
        let sequence = self.native.next_sequence();
        let header = match self.frame_execute_command(rid, command, sequence, trace_headers) {
            Ok(header) => header,
            Err(error) => return (Err(error), false),
        };
        if self.draining.load(Ordering::Acquire) {
            return (
                Err(NativeCallError::NotSent(Status::unavailable(
                    "encoder is draining",
                ))),
                false,
            );
        }
        let mut timed_out_sent = false;
        let receipt: PendingReply = match self.native.enqueue(sequence, header, binary_frame).await
        {
            Ok((_pending, rx)) => {
                let mut exec = std::pin::pin!(async move {
                    rx.await.map_err(|_| {
                        NativeCallError::Ambiguous(Status::unavailable(
                            "native encoder reply stream closed",
                        ))
                    })?
                });
                let timed = tokio::select! {
                    receipt = &mut exec => Ok(receipt),
                    () = wait_cancel(cancelled, owner.deadline) => {
                        self.native.send_cancel(rid).await;
                        drop(inflight.take());
                        tokio::time::timeout(self.cancel_grace, &mut exec).await
                    }
                };
                match timed {
                    Ok(receipt) => receipt,
                    Err(_elapsed) => {
                        // A slow cancel/release may still own RDMA/staging memory: quarantine
                        // health, answer promptly, and keep draining until Python confirms safe
                        // release.
                        self.quarantined.fetch_add(1, Ordering::AcqRel);
                        timed_out_sent = true;
                        owner.result.send_replace(Some(Err(Status::unavailable(
                            "native encoder release receipt timed out",
                        ))));
                        let late = (&mut exec).await;
                        let late_safe = matches!(late, Err(NativeCallError::NotSent(_)))
                            || late.as_ref().is_ok_and(|r| {
                                r.get("released").and_then(Value::as_bool) == Some(true)
                            });
                        if !late_safe {
                            self.draining.store(true, Ordering::Release);
                        }
                        self.quarantined.fetch_sub(1, Ordering::AcqRel);
                        late
                    }
                }
            }
            Err(error) => Err(error),
        };
        (receipt, timed_out_sent)
    }

    /// Return whether Python confirmed release and requested a full-decode retry on cache eviction.
    fn is_cache_miss_retry(receipt: &PendingReply, timed_out_sent: bool) -> bool {
        !timed_out_sent
            && receipt.as_ref().is_ok_and(|val| {
                val.get("released").and_then(Value::as_bool) == Some(true)
                    && val.get("cache_miss").and_then(Value::as_bool) == Some(true)
            })
    }

    /// Evict keys named by Python on a `cache_miss` receipt, falling back to `fallback_keys`.
    fn evict_cache_miss(&self, receipt: &PendingReply, fallback_keys: &[String]) {
        if let Ok(ref val) = receipt {
            if let Ok(mut cache) = self.pre_decode_cache.lock() {
                if let Some(evicted) = val.get("cache_evicted").and_then(Value::as_array) {
                    cache.evict_item_keys(evicted.iter().filter_map(Value::as_str));
                } else {
                    cache.evict_item_keys(fallback_keys.iter().map(String::as_str));
                }
            }
        }
    }

    /// Return the failure status when `owner` was cancelled or expired across a native cache miss.
    fn status_after_cache_miss(owner: &EncodeOwner) -> Option<Status> {
        if *owner.cancel.borrow() {
            Some(Status::cancelled("encoder cancelled after cache miss"))
        } else if Instant::now() >= owner.deadline {
            Some(Status::deadline_exceeded(
                "encoder expired after cache miss",
            ))
        } else {
            None
        }
    }

    /// Flatten per-item `(grid_thw, token_count)` pairs across compact batches when counts match.
    fn compact_item_metas(
        batches: &[NativeBatchMeta],
        expected: usize,
    ) -> Option<Vec<([i64; 3], u32)>> {
        let flat: Vec<([i64; 3], u32)> = batches
            .iter()
            .filter(|b| b.grid_thw.len() == b.placeholder_lengths.len())
            .flat_map(|b| {
                b.grid_thw
                    .iter()
                    .copied()
                    .zip(b.placeholder_lengths.iter().copied())
            })
            .collect();
        (flat.len() == expected).then_some(flat)
    }

    /// Return the failure status when `owner` was cancelled or expired before preprocessing starts.
    fn status_before_preprocess(owner: &EncodeOwner) -> Option<Status> {
        if *owner.cancel.borrow() {
            Some(Status::cancelled("encoder cancelled before preprocessing"))
        } else if Instant::now() >= owner.deadline {
            Some(Status::deadline_exceeded(
                "encoder expired before preprocessing",
            ))
        } else {
            None
        }
    }

    /// Acquire `self.cpu` and verify cancellation and deadline before starting preprocessing.
    async fn acquire_cpu_for_preprocess(
        &self,
        cancelled: &mut watch::Receiver<bool>,
        owner: &EncodeOwner,
    ) -> Result<OwnedSemaphorePermit, Status> {
        let cpu = tokio::select! {
            biased;
            () = wait_cancel(cancelled, owner.deadline) => {
                return Err(if *owner.cancel.borrow() {
                    Status::cancelled("encoder cancelled while waiting for CPU")
                } else {
                    Status::deadline_exceeded("encoder timed out waiting for CPU")
                });
            }
            permit = self.cpu.clone().acquire_owned() => permit
                .map_err(|_| Status::unavailable("encoder CPU supply closed"))?,
        };
        if let Some(status) = Self::status_before_preprocess(owner) {
            return Err(status);
        }
        Ok(cpu)
    }

    /// Execute `self.processor` under an already-acquired CPU permit, releasing any temporary
    /// subset-clone charge and queued control bytes before returning the remaining deadline.
    #[expect(
        clippy::too_many_arguments,
        reason = "internal helper carries the acquired CPU permit, optional clone guard, and owner"
    )]
    async fn finish_processor(
        &self,
        cpu: OwnedSemaphorePermit,
        modality: EncoderModality,
        items: Vec<EncoderMediaItem>,
        clone_guard: Option<Arc<EncoderMemory>>,
        memory: &Arc<EncoderMemory>,
        release_control: bool,
        owner: &EncodeOwner,
    ) -> Result<(EncoderArtifact, u64), Status> {
        self.finish_processor_inner(
            cpu,
            modality,
            items,
            clone_guard,
            memory,
            release_control,
            &mut None,
            owner,
        )
        .await
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal helper shares post-preprocess cleanup and mid-decode video publication"
    )]
    async fn finish_processor_inner(
        &self,
        cpu: OwnedSemaphorePermit,
        modality: EncoderModality,
        items: Vec<EncoderMediaItem>,
        clone_guard: Option<Arc<EncoderMemory>>,
        memory: &Arc<EncoderMemory>,
        release_control: bool,
        inflight: &mut Option<FlightGuard>,
        owner: &EncodeOwner,
    ) -> Result<(EncoderArtifact, u64), Status> {
        if let Some(status) = Self::status_before_preprocess(owner) {
            return Err(status);
        }
        owner.running.store(true, Ordering::Release);
        let artifact = (self.processor)(modality, items, memory.clone()).await;
        // `items` was moved into `self.processor` and dropped before returning.
        drop(clone_guard);
        if release_control {
            self.release_queued_control(owner);
        }
        drop(cpu);
        let artifact = artifact?;
        let remaining_ms = u64::try_from(
            owner
                .deadline
                .saturating_duration_since(Instant::now())
                .as_millis(),
        )
        .unwrap_or(u64::MAX);
        let post_status = if *owner.cancel.borrow() {
            Some(Status::cancelled("encoder cancelled after preprocessing"))
        } else if remaining_ms == 0 {
            Some(Status::deadline_exceeded(
                "encoder expired after preprocessing",
            ))
        } else {
            None
        };
        if let Some(status) = post_status {
            if let Some(FlightGuard::Video(video_guard)) =
                inflight.take_if(|guard| matches!(guard, FlightGuard::Video(_)))
            {
                let _ = video_guard.publish_compact(artifact, memory, false);
            }
            return Err(status);
        }
        Ok((artifact, remaining_ms))
    }

    /// Acquire `self.cpu`, run `self.processor` on owned `items`, and validate deadline/cancel.
    #[expect(
        clippy::too_many_arguments,
        reason = "internal helper carries cancel watch and singleflight guard alongside processor inputs"
    )]
    async fn run_processor(
        &self,
        modality: EncoderModality,
        items: Vec<EncoderMediaItem>,
        memory: &Arc<EncoderMemory>,
        release_control: bool,
        cancelled: &mut watch::Receiver<bool>,
        inflight: &mut Option<FlightGuard>,
        owner: &EncodeOwner,
    ) -> Result<(EncoderArtifact, u64), Status> {
        let cpu = self.acquire_cpu_for_preprocess(cancelled, owner).await?;
        if matches!(inflight, Some(FlightGuard::Video(_))) {
            // Once a video leader enters `self.processor`, keep its claim alive so an in-progress
            // decode can still publish its shared artifact to waiting followers if only the leader
            // cancels or expires.
            self.finish_processor_inner(
                cpu,
                modality,
                items,
                None,
                memory,
                release_control,
                inflight,
                owner,
            )
            .await
        } else {
            run_retiring_inflight(
                self.finish_processor(cpu, modality, items, None, memory, release_control, owner),
                cancelled,
                owner.deadline,
                inflight,
            )
            .await
        }
    }

    /// Acquire `self.cpu`, reserve the duplicated payload bytes for `indices` before cloning, and
    /// run `self.processor`; returns `Ok(None)` without cloning when `self.cpu_budget` cannot fit
    /// the duplicate so the caller can fall back to zero-copy full-request decoding.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors run_processor with borrowed items and subset indices"
    )]
    async fn run_processor_subset(
        &self,
        modality: EncoderModality,
        items: &[EncoderMediaItem],
        indices: &[usize],
        memory: &Arc<EncoderMemory>,
        release_control: bool,
        cancelled: &mut watch::Receiver<bool>,
        inflight: &mut Option<FlightGuard>,
        owner: &EncodeOwner,
    ) -> Result<Option<(EncoderArtifact, u64)>, Status> {
        let cpu = self.acquire_cpu_for_preprocess(cancelled, owner).await?;
        let clone_bytes = indices.iter().fold(0usize, |acc, &idx| {
            let item = &items[idx];
            acc.saturating_add(size_of::<EncoderMediaItem>())
                .saturating_add(item.url.len())
                .saturating_add(item.detail.as_ref().map_or(0, String::len))
        });
        let clone_guard = self.cpu_memory();
        if clone_guard.reserve(clone_bytes).is_err() {
            return Ok(None);
        }
        let cloned = indices.iter().map(|&idx| items[idx].clone()).collect();
        run_retiring_inflight(
            self.finish_processor(
                cpu,
                modality,
                cloned,
                Some(clone_guard),
                memory,
                release_control,
                owner,
            ),
            cancelled,
            owner.deadline,
            inflight,
        )
        .await
        .map(Some)
    }

    /// Await every in-flight leader in `waiters`, bounded by cancellation, request deadline,
    /// and `wait_deadline`; returns `Ok(false)` when only `wait_deadline` elapsed.
    async fn wait_for_inflight(
        waiters: &mut [InflightEntry],
        cancelled: &mut watch::Receiver<bool>,
        owner: &EncodeOwner,
        wait_deadline: Instant,
    ) -> Result<bool, Status> {
        let capped = wait_deadline < owner.deadline;
        let wait_all = async {
            for waiter in waiters.iter_mut() {
                let _ = waiter.done_rx.wait_for(|&done| done).await;
            }
        };
        tokio::select! {
            biased;
            () = wait_cancel(cancelled, owner.deadline) => {
                Err(if *owner.cancel.borrow() {
                    Status::cancelled("encoder cancelled while waiting for in-flight image")
                } else {
                    Status::deadline_exceeded("encoder timed out waiting for in-flight image")
                })
            }
            () = tokio::time::sleep_until(wait_deadline), if capped => Ok(false),
            () = wait_all => Ok(true),
        }
    }

    /// Coalesce concurrent requests sharing uncached inline image keys before acquiring
    /// execution or CPU permits so waiting followers hold neither permits nor keys.
    async fn acquire_singleflight(
        self: &Arc<Self>,
        source_keys: &[Option<[u8; 32]>],
        cancelled: &mut watch::Receiver<bool>,
        owner: &EncodeOwner,
    ) -> Result<Option<InflightGuard>, Status> {
        let now = Instant::now();
        let remaining = owner.deadline.saturating_duration_since(now);
        let wait_deadline = now + self.singleflight_wait_cap.min(remaining / 2);
        let mut waited_keys: HashSet<[u8; 32]> = HashSet::new();
        for round in 0..=MAX_SINGLEFLIGHT_WAIT_ROUNDS {
            if *owner.cancel.borrow() {
                return Err(Status::cancelled(
                    "encoder cancelled before singleflight coordination",
                ));
            }
            if self.draining.load(Ordering::Acquire) {
                return Err(Status::unavailable("encoder is draining"));
            }
            if Instant::now() >= owner.deadline {
                return Err(Status::deadline_exceeded(
                    "encoder timed out before singleflight coordination",
                ));
            }
            let outcome = {
                let Ok(mut cache) = self.pre_decode_cache.lock() else {
                    return Ok(None);
                };
                cache.begin_or_wait(source_keys, &waited_keys)
            };
            match outcome {
                InflightOutcome::Proceed => return Ok(None),
                InflightOutcome::Leader {
                    flight_id,
                    keys,
                    done_tx,
                } => {
                    return Ok(Some(InflightGuard {
                        runtime: self.clone(),
                        flight_id,
                        keys,
                        done_tx,
                    }));
                }
                InflightOutcome::Wait { mut waiters, keys } => {
                    if round == MAX_SINGLEFLIGHT_WAIT_ROUNDS {
                        return Ok(None);
                    }
                    let waited =
                        Self::wait_for_inflight(&mut waiters, cancelled, owner, wait_deadline)
                            .await?;
                    if *owner.cancel.borrow() {
                        return Err(Status::cancelled(
                            "encoder cancelled while waiting for in-flight image",
                        ));
                    }
                    if self.draining.load(Ordering::Acquire) {
                        return Err(Status::unavailable("encoder is draining"));
                    }
                    if !waited {
                        return Ok(None);
                    }
                    waited_keys.extend(keys);
                }
            }
        }
        Ok(None)
    }

    /// Hash inline video items in bounded chunks so large payloads yield cooperatively and stop
    /// promptly on cancel, drain, or deadline expiry on a single-threaded Tokio worker.
    async fn compute_video_flight_key_cooperative(
        &self,
        modality: EncoderModality,
        items: &[EncoderMediaItem],
        owner: &EncodeOwner,
    ) -> Result<Option<[u8; 32]>, Status> {
        let Some(mut hasher) = new_video_flight_hasher(modality, items) else {
            return Ok(None);
        };
        let mut hashed_since_yield = 0usize;
        for item in items {
            let Some(detail_tag) = inline_detail_tag(item) else {
                return Ok(None);
            };
            hasher.update(&[detail_tag]);
            hasher.update(&(item.url.len() as u64).to_le_bytes());
            for chunk in item.url.as_bytes().chunks(VIDEO_KEY_HASH_CHUNK_BYTES) {
                if hashed_since_yield >= VIDEO_KEY_HASH_CHUNK_BYTES {
                    tokio::task::yield_now().await;
                    if *owner.cancel.borrow() {
                        return Err(Status::cancelled(
                            "encoder cancelled before video singleflight coordination",
                        ));
                    }
                    if self.draining.load(Ordering::Acquire) {
                        return Err(Status::unavailable("encoder is draining"));
                    }
                    if Instant::now() >= owner.deadline {
                        return Err(Status::deadline_exceeded(
                            "encoder timed out before video singleflight coordination",
                        ));
                    }
                    hashed_since_yield = 0;
                }
                hasher.update(chunk);
                hashed_since_yield = hashed_since_yield.saturating_add(chunk.len());
            }
        }
        Ok(Some(*hasher.finalize().as_bytes()))
    }

    /// Coalesce concurrent inline video requests into one ephemeral preprocessing pass before
    /// acquiring execution or CPU permits, sharing `/dev/shm` via O(1) hard links with zero cache.
    async fn acquire_video_singleflight(
        self: &Arc<Self>,
        key: [u8; 32],
        cancelled: &mut watch::Receiver<bool>,
        owner: &EncodeOwner,
    ) -> Result<VideoFlightRole, Status> {
        let now = Instant::now();
        let remaining = owner.deadline.saturating_duration_since(now);
        let wait_deadline = now + self.singleflight_wait_cap.min(remaining / 2);
        for round in 0..=MAX_SINGLEFLIGHT_WAIT_ROUNDS {
            if *owner.cancel.borrow() {
                return Err(Status::cancelled(
                    "encoder cancelled before video singleflight coordination",
                ));
            }
            if self.draining.load(Ordering::Acquire) {
                return Err(Status::unavailable("encoder is draining"));
            }
            if Instant::now() >= owner.deadline {
                return Err(Status::deadline_exceeded(
                    "encoder timed out before video singleflight coordination",
                ));
            }
            let outcome = {
                let Ok(mut ledger) = self.video_inflight.lock() else {
                    return Ok(VideoFlightRole::Fallback);
                };
                ledger.begin_or_wait(key)
            };
            let mut state_rx = match outcome {
                VideoInflightOutcome::Leader {
                    flight_id,
                    state_tx,
                } => {
                    return Ok(VideoFlightRole::Leader(VideoInflightGuard {
                        runtime: self.clone(),
                        flight_id,
                        key: Some(key),
                        state_tx,
                    }));
                }
                VideoInflightOutcome::Fallback => return Ok(VideoFlightRole::Fallback),
                VideoInflightOutcome::Wait(_) if round == MAX_SINGLEFLIGHT_WAIT_ROUNDS => {
                    return Ok(VideoFlightRole::Fallback);
                }
                VideoInflightOutcome::Wait(rx) => rx,
            };
            if Instant::now() >= wait_deadline {
                return Ok(VideoFlightRole::Fallback);
            }
            let capped = wait_deadline < owner.deadline;
            let state = tokio::select! {
                biased;
                () = wait_cancel(cancelled, owner.deadline) => {
                    return Err(if *owner.cancel.borrow() {
                        Status::cancelled("encoder cancelled while waiting for in-flight video")
                    } else {
                        Status::deadline_exceeded("encoder timed out waiting for in-flight video")
                    });
                }
                () = tokio::time::sleep_until(wait_deadline), if capped => {
                    VideoFlightState::Fallback
                }
                res = state_rx.wait_for(|state| !matches!(state, VideoFlightState::Running)) => {
                    res.map_or(VideoFlightState::Fallback, |state| state.clone())
                }
            };
            drop(state_rx);
            if *owner.cancel.borrow() {
                return Err(Status::cancelled(
                    "encoder cancelled while waiting for in-flight video",
                ));
            }
            if self.draining.load(Ordering::Acquire) {
                return Err(Status::unavailable("encoder is draining"));
            }
            if Instant::now() >= owner.deadline {
                return Err(Status::deadline_exceeded(
                    "encoder timed out waiting for in-flight video",
                ));
            }
            let shared = match state {
                VideoFlightState::Ready(shared) => shared,
                VideoFlightState::Retry => continue,
                VideoFlightState::Running | VideoFlightState::Fallback => {
                    return Ok(VideoFlightRole::Fallback);
                }
            };
            let (shm_name, shm_guard) = match &shared.shm_anchor {
                Some(anchor) => match hard_link_shm(anchor) {
                    Ok((link_name, link_guard)) => (Some(link_name), Some(link_guard)),
                    Err(error) => {
                        tracing::debug!(%error, "video singleflight follower hard_link failed; falling back");
                        return Ok(VideoFlightRole::Fallback);
                    }
                },
                None => (None, None),
            };
            let artifact = EncoderArtifact {
                payload: EncoderPayload::Compact {
                    batches: shared.batches.to_vec(),
                    shm_name,
                    shm_nbytes: shared.shm_nbytes,
                    shm_guard,
                    inline_pixels: shared.inline_pixels.clone(),
                },
                embedding_tokens: shared.embedding_tokens,
            };
            let backing_memory = shared.backing_memory.clone();
            let private_native_bytes = shared.private_native_bytes;
            drop(shared);
            return Ok(VideoFlightRole::Shared(SharedVideoDispatch {
                artifact,
                backing_memory,
                private_native_bytes,
            }));
        }
        Ok(VideoFlightRole::Fallback)
    }

    /// Execute one admitted encode request, serving all-hit or partial-hit pre-decode matches
    /// when possible and falling back to full-request decoding on native cache race evictions.
    async fn execute(
        self: Arc<Self>,
        request: EncodeRequest,
        modality: EncoderModality,
        owner: Arc<EncodeOwner>,
        trace_headers: Option<BTreeMap<String, String>>,
    ) {
        let mut cancelled = owner.cancel.subscribe();
        let EncodeRequest {
            req_id: rid,
            mm_items: raw_items,
            num_parts,
            part_idx,
            prefill_host,
            embedding_port,
            item_options: options,
            modality: raw_modality,
        } = request;
        drop((embedding_port, raw_modality));
        let item_count = raw_items.len();
        if *owner.cancel.borrow() {
            self.fail_before_execute(
                &rid,
                None,
                &owner,
                Status::cancelled("encoder cancelled before execution"),
            );
            return;
        }
        if Instant::now() >= owner.deadline {
            self.fail_before_execute(
                &rid,
                None,
                &owner,
                Status::deadline_exceeded("encoder timed out waiting for execution slot"),
            );
            return;
        }
        let mut items: Vec<EncoderMediaItem> = raw_items
            .into_iter()
            .enumerate()
            .map(|(index, url)| {
                let option = options.get(index);
                EncoderMediaItem {
                    url,
                    detail: option.and_then(|o| (!o.detail.is_empty()).then(|| o.detail.clone())),
                }
            })
            .collect();
        drop(options);

        let can_pre_decode_cache = modality == EncoderModality::Image
            && self
                .config
                .item_cache_bytes
                .map_or(self.config.capabilities.tp_size == 1, |bytes| bytes > 0);
        let source_keys: Vec<Option<[u8; 32]>> = if can_pre_decode_cache {
            items
                .iter()
                .map(|item| compute_source_key(modality, item))
                .collect()
        } else {
            Vec::new()
        };
        let all_keys_cacheable = can_pre_decode_cache
            && !source_keys.is_empty()
            && source_keys.iter().all(Option::is_some);
        let mut shared_video: Option<SharedVideoDispatch> = None;
        let mut inflight = if all_keys_cacheable {
            match self
                .acquire_singleflight(&source_keys, &mut cancelled, &owner)
                .await
            {
                Ok(guard) => guard.map(FlightGuard::Image),
                Err(status) => {
                    self.fail_before_execute(&rid, None, &owner, status);
                    return;
                }
            }
        } else {
            match self
                .compute_video_flight_key_cooperative(modality, &items, &owner)
                .await
            {
                Ok(Some(video_key)) => match self
                    .acquire_video_singleflight(video_key, &mut cancelled, &owner)
                    .await
                {
                    Ok(VideoFlightRole::Leader(guard)) => Some(FlightGuard::Video(guard)),
                    Ok(VideoFlightRole::Shared(shared)) => {
                        let discarded_bytes = items.iter().fold(0usize, |acc, item| {
                            acc.saturating_add(item.url.len())
                                .saturating_add(item.detail.as_ref().map_or(0, String::len))
                        });
                        items = Vec::new();
                        self.release_queued_control_bytes(&owner, discarded_bytes);
                        shared_video = Some(shared);
                        None
                    }
                    Ok(VideoFlightRole::Fallback) => None,
                    Err(status) => {
                        self.fail_before_execute(&rid, None, &owner, status);
                        return;
                    }
                },
                Ok(None) => None,
                Err(status) => {
                    self.fail_before_execute(&rid, None, &owner, status);
                    return;
                }
            }
        };
        let permit = tokio::select! {
            biased;
            () = wait_cancel(&mut cancelled, owner.deadline) => None,
            permit = self.execution.clone().acquire_owned() => permit.ok(),
        };
        if permit.is_none() {
            drop(shared_video);
            let status = if *owner.cancel.borrow() {
                Status::cancelled("encoder cancelled before execution")
            } else {
                Status::deadline_exceeded("encoder timed out waiting for execution slot")
            };
            self.fail_before_execute(&rid, inflight, &owner, status);
            return;
        }

        // If Python reports a race eviction (`cache_miss=true`), fall through to the normal decode
        // path under the same owner and permit.
        let (hits, miss_indices) = if can_pre_decode_cache {
            self.pre_decode_cache
                .lock()
                .ok()
                .map(|cache| cache.lookup_partial(&source_keys))
                .unwrap_or_default()
        } else {
            (Vec::new(), Vec::new())
        };
        if !hits.is_empty() && miss_indices.is_empty() {
            let mut hit_keys = Vec::with_capacity(hits.len());
            let mut hit_grids = Vec::with_capacity(hits.len());
            let mut hit_counts = Vec::with_capacity(hits.len());
            let mut hit_tokens = 0u64;
            for (_, meta) in hits {
                hit_tokens = hit_tokens.saturating_add(u64::from(meta.token_count));
                hit_keys.push(meta.item_key_hex);
                hit_grids.push(meta.grid_thw);
                hit_counts.push(meta.token_count);
            }
            owner.running.store(true, Ordering::Release);
            let remaining_ms = u64::try_from(
                owner
                    .deadline
                    .saturating_duration_since(Instant::now())
                    .as_millis(),
            )
            .unwrap_or(u64::MAX);
            if *owner.cancel.borrow() || remaining_ms == 0 {
                drop(permit);
                let status = if *owner.cancel.borrow() {
                    Status::cancelled("encoder cancelled before cache hit dispatch")
                } else {
                    Status::deadline_exceeded("encoder expired before cache hit dispatch")
                };
                self.fail_before_execute(&rid, inflight, &owner, status);
                return;
            }
            let (receipt, timed_out_sent) = self
                .send_and_await_execute(
                    &rid,
                    serde_json::json!({
                        "operation": "execute",
                        "rid": rid,
                        "prefill_host": prefill_host,
                        "remaining_ms": remaining_ms,
                        "image_count": item_count,
                        "item_count": item_count,
                        "modality": modality.as_str(),
                        "num_parts": num_parts,
                        "part_idx": part_idx,
                        "embedding_tokens": hit_tokens,
                        "artifact_v2": {
                            "kind": "cache_hit",
                            "item_keys": hit_keys,
                            "grid_thw": hit_grids,
                            "token_counts": hit_counts,
                        },
                    }),
                    None,
                    trace_headers.as_ref(),
                    &mut cancelled,
                    &mut inflight,
                    &owner,
                )
                .await;
            if Self::is_cache_miss_retry(&receipt, timed_out_sent) {
                self.evict_cache_miss(&receipt, &hit_keys);
                if let Some(status) = Self::status_after_cache_miss(&owner) {
                    drop(permit);
                    self.fail_before_execute(&rid, inflight, &owner, status);
                    return;
                }
            } else {
                if let Ok(ref val) = receipt {
                    if val.get("released").and_then(Value::as_bool) == Some(true) {
                        self.apply_cache_feedback(val, &source_keys, None);
                    }
                }
                self.finish_execute(&rid, permit, inflight, &owner, receipt, timed_out_sent);
                return;
            }
        } else if self.config.partial_cache_hit
            && !hits.is_empty()
            && !miss_indices.is_empty()
            // Only decode misses speculatively when every item is an inline `data:` URL so a
            // race-eviction fallback can never repeat a remote HTTP/HTTPS download.
            && all_keys_cacheable
        {
            let miss_memory = self.cpu_memory();
            match self
                .run_processor_subset(
                    modality,
                    &items,
                    &miss_indices,
                    &miss_memory,
                    // Keep the queued control charge: `items` stays alive for the cache-miss fallback.
                    false,
                    &mut cancelled,
                    &mut inflight,
                    &owner,
                )
                .await
            {
                Ok(Some((miss_artifact, remaining_ms))) => match miss_artifact.payload {
                    EncoderPayload::Compact {
                        batches,
                        shm_name,
                        shm_nbytes,
                        shm_guard,
                        inline_pixels,
                    } if !batches.is_empty() => {
                        if let Some(miss_metas) =
                            Self::compact_item_metas(&batches, miss_indices.len())
                        {
                            let mut hit_indices = Vec::with_capacity(hits.len());
                            let mut hit_keys = Vec::with_capacity(hits.len());
                            let mut hit_grids = Vec::with_capacity(hits.len());
                            let mut hit_counts = Vec::with_capacity(hits.len());
                            let mut hit_tokens = 0u64;
                            let mut full_metas = vec![([0i64; 3], 0u32); item_count];
                            for (idx, meta) in hits {
                                full_metas[idx] = (meta.grid_thw, meta.token_count);
                                hit_tokens = hit_tokens.saturating_add(u64::from(meta.token_count));
                                hit_indices.push(idx);
                                hit_keys.push(meta.item_key_hex);
                                hit_grids.push(meta.grid_thw);
                                hit_counts.push(meta.token_count);
                            }
                            for (&idx, &meta) in miss_indices.iter().zip(&miss_metas) {
                                full_metas[idx] = meta;
                            }
                            let total_tokens =
                                hit_tokens.saturating_add(miss_artifact.embedding_tokens);
                            let (receipt, timed_out_sent) = self
                                .send_and_await_execute(
                                    &rid,
                                    serde_json::json!({
                                        "operation": "execute",
                                        "rid": rid,
                                        "prefill_host": prefill_host,
                                        "remaining_ms": remaining_ms,
                                        "image_count": item_count,
                                        "item_count": item_count,
                                        "modality": modality.as_str(),
                                        "num_parts": num_parts,
                                        "part_idx": part_idx,
                                        "embedding_tokens": total_tokens,
                                        "artifact_v2": {
                                            "kind": "partial_cache_hit",
                                            "hit_indices": hit_indices,
                                            "item_keys": hit_keys,
                                            "grid_thw": hit_grids,
                                            "token_counts": hit_counts,
                                            "miss_indices": miss_indices,
                                            "shm_name": shm_name,
                                            "shm_nbytes": shm_nbytes,
                                            "batches": batches,
                                        },
                                    }),
                                    inline_pixels,
                                    trace_headers.as_ref(),
                                    &mut cancelled,
                                    &mut inflight,
                                    &owner,
                                )
                                .await;
                            if Self::is_cache_miss_retry(&receipt, timed_out_sent) {
                                drop(shm_guard);
                                drop(miss_memory);
                                self.evict_cache_miss(&receipt, &hit_keys);
                                if let Some(status) = Self::status_after_cache_miss(&owner) {
                                    drop(permit);
                                    self.fail_before_execute(&rid, inflight, &owner, status);
                                    return;
                                }
                            } else {
                                if let Ok(ref val) = receipt {
                                    if val.get("released").and_then(Value::as_bool) == Some(true) {
                                        self.apply_cache_feedback(
                                            val,
                                            &source_keys,
                                            Some(&full_metas),
                                        );
                                    }
                                }
                                drop(shm_guard);
                                if !Self::safely_released(&receipt) {
                                    miss_memory.forget();
                                }
                                drop(miss_memory);
                                self.finish_execute(
                                    &rid,
                                    permit,
                                    inflight,
                                    &owner,
                                    receipt,
                                    timed_out_sent,
                                );
                                return;
                            }
                        } else {
                            drop(shm_guard);
                            drop(miss_memory);
                        }
                    }
                    EncoderPayload::LegacyProto(_) | EncoderPayload::Compact { .. } => {
                        drop(miss_memory);
                    }
                },
                Ok(None) => {
                    drop(miss_memory);
                }
                Err(error) if error.code() == tonic::Code::ResourceExhausted => {
                    drop(miss_memory);
                    if let Some(status) = Self::status_before_preprocess(&owner) {
                        drop(permit);
                        self.fail_before_execute(&rid, inflight, &owner, status);
                        return;
                    }
                }
                Err(error) => {
                    drop(miss_memory);
                    drop(permit);
                    self.fail_before_execute(&rid, inflight, &owner, error);
                    return;
                }
            }
        }

        let (memory, backing_memory, artifact, remaining_ms) = if let Some(shared) = shared_video {
            drop(items);
            let remaining_ms = u64::try_from(
                owner
                    .deadline
                    .saturating_duration_since(Instant::now())
                    .as_millis(),
            )
            .unwrap_or(u64::MAX);
            let abort_status = if *owner.cancel.borrow() {
                Some(Status::cancelled("encoder cancelled before video dispatch"))
            } else if self.draining.load(Ordering::Acquire) {
                Some(Status::unavailable("encoder is draining"))
            } else if remaining_ms == 0 {
                Some(Status::deadline_exceeded(
                    "encoder expired before video dispatch",
                ))
            } else {
                None
            };
            if let Some(status) = abort_status {
                drop(shared);
                drop(permit);
                self.fail_before_execute(&rid, inflight, &owner, status);
                return;
            }
            let memory = self.cpu_memory();
            if let Err(status) = memory.reserve(shared.private_native_bytes) {
                drop(shared);
                drop(memory);
                drop(permit);
                self.fail_before_execute(&rid, inflight, &owner, status);
                return;
            }
            owner.running.store(true, Ordering::Release);
            self.release_queued_control(&owner);
            (
                memory,
                Some(shared.backing_memory),
                shared.artifact,
                remaining_ms,
            )
        } else {
            let memory = self.cpu_memory();
            let (mut artifact, remaining_ms) = match self
                .run_processor(
                    modality,
                    items,
                    &memory,
                    true,
                    &mut cancelled,
                    &mut inflight,
                    &owner,
                )
                .await
            {
                Ok(ready) => ready,
                Err(error) => {
                    if !matches!(
                        error.code(),
                        tonic::Code::Cancelled | tonic::Code::DeadlineExceeded
                    ) {
                        if let Some(FlightGuard::Video(video_guard)) =
                            inflight.take_if(|guard| matches!(guard, FlightGuard::Video(_)))
                        {
                            video_guard.fail_fallback();
                        }
                    }
                    drop(memory);
                    drop(permit);
                    self.fail_before_execute(&rid, inflight, &owner, error);
                    return;
                }
            };
            let backing_memory = if let Some(FlightGuard::Video(video_guard)) =
                inflight.take_if(|guard| matches!(guard, FlightGuard::Video(_)))
            {
                let (leader_artifact, backing) =
                    video_guard.publish_compact(artifact, &memory, true);
                artifact = leader_artifact;
                backing
            } else {
                None
            };
            (memory, backing_memory, artifact, remaining_ms)
        };

        let mut command = serde_json::json!({
            "operation": "execute",
            "rid": rid,
            "prefill_host": prefill_host,
            "remaining_ms": remaining_ms,
            "image_count": item_count,
            "item_count": item_count,
            "modality": modality.as_str(),
            "num_parts": num_parts,
            "part_idx": part_idx,
            "embedding_tokens": artifact.embedding_tokens,
        });
        let (binary_frame, shm_guard, compact_item_metas) = match artifact.payload {
            EncoderPayload::LegacyProto(bytes) => (Some(bytes), None, None),
            EncoderPayload::Compact {
                batches,
                shm_name,
                shm_nbytes,
                shm_guard,
                inline_pixels,
            } => {
                let metas = can_pre_decode_cache
                    .then(|| Self::compact_item_metas(&batches, item_count))
                    .flatten();
                if let Some(fields) = command.as_object_mut() {
                    fields.insert(
                        "artifact_v2".into(),
                        compact_artifact_v2(shm_name.as_deref(), shm_nbytes, &batches),
                    );
                }
                (inline_pixels, shm_guard, metas)
            }
        };

        // Enqueue `execute` on the FIFO command channel before racing `cancel`, so Python
        // always observes `execute` before any subsequent `cancel` for the same `rid`.
        let (receipt, timed_out_sent) = self
            .send_and_await_execute(
                &rid,
                command,
                binary_frame,
                trace_headers.as_ref(),
                &mut cancelled,
                &mut inflight,
                &owner,
            )
            .await;
        if let Ok(ref val) = receipt {
            if val.get("released").and_then(Value::as_bool) == Some(true) {
                self.apply_cache_feedback(val, &source_keys, compact_item_metas.as_deref());
            }
        }
        drop(shm_guard);
        if !Self::safely_released(&receipt) {
            memory.forget();
            if let Some(backing) = backing_memory.as_ref() {
                backing.forget();
            }
        }
        drop(memory);
        drop(backing_memory);
        self.finish_execute(&rid, permit, inflight, &owner, receipt, timed_out_sent);
    }

    /// Release admission ownership and singleflight claims, publish `error` to the gRPC caller,
    /// and wake Prefill facade waiters via `forget` so the gateway sees typed faults before
    /// Prefill's cascading abort.
    fn fail_before_execute(
        &self,
        rid: &str,
        inflight: Option<FlightGuard>,
        owner: &EncodeOwner,
        error: Status,
    ) {
        self.release_owner(rid);
        drop(inflight);
        owner.result.send_replace(Some(Err(error)));
        self.native.notify_forget(rid);
    }

    fn safely_released(receipt: &PendingReply) -> bool {
        matches!(receipt, Err(NativeCallError::NotSent(_)))
            || receipt
                .as_ref()
                .is_ok_and(|receipt| receipt.get("released").and_then(Value::as_bool) == Some(true))
    }

    fn finish_execute(
        &self,
        rid: &str,
        permit: Option<OwnedSemaphorePermit>,
        inflight: Option<FlightGuard>,
        owner: &Arc<EncodeOwner>,
        receipt: PendingReply,
        timed_out_sent: bool,
    ) {
        if let Err(NativeCallError::NotSent(error)) = receipt {
            self.release_owner(rid);
            drop(permit);
            drop(inflight);
            if !timed_out_sent {
                owner.result.send_replace(Some(Err(error)));
            }
            self.native.notify_forget(rid);
            return;
        }
        let safe = Self::safely_released(&receipt);
        let outcome = match receipt {
            Ok(receipt) if safe => {
                receipt
                    .get("error")
                    .and_then(Value::as_str)
                    .map_or(Ok(()), |error| {
                        let code = if receipt.get("resource_exhausted").and_then(Value::as_bool)
                            == Some(true)
                        {
                            tonic::Code::ResourceExhausted
                        } else {
                            tonic::Code::Internal
                        };
                        Err(Status::new(code, error.to_owned()))
                    })
            }
            Ok(_) => Err(Status::unavailable(
                "native encoder did not confirm safe release",
            )),
            Err(error) => Err(error.into_status()),
        };
        if safe {
            self.release_owner(rid);
            drop(permit);
        } else {
            self.draining.store(true, Ordering::Release);
            if let Ok(mut fatal) = self.fatal.lock() {
                fatal.get_or_insert_with(|| {
                    outcome.as_ref().err().map_or_else(
                        || "native encoder did not confirm safe release".into(),
                        |error| error.message().to_owned(),
                    )
                });
            }
            if let Some(permit) = permit {
                permit.forget();
            }
        }
        drop(inflight);
        if !timed_out_sent {
            owner.result.send_replace(Some(outcome));
        }
    }

    /// Once `self.processor` starts, the returned future must run to completion so the CPU permit
    /// and `EncoderMemory` reservation stay held until blocking transforms finish.
    pub async fn prepare_warmup_image(
        &self,
        image_url: String,
    ) -> Result<(EncoderArtifact, Arc<EncoderMemory>), Status> {
        self.prepare_warmup_image_with_deadline(image_url, None)
            .await
    }

    async fn prepare_warmup_image_with_deadline(
        &self,
        image_url: String,
        deadline: Option<Instant>,
    ) -> Result<(EncoderArtifact, Arc<EncoderMemory>), Status> {
        if image_url.is_empty() {
            return Err(Status::invalid_argument(
                "warmup image URL must not be empty",
            ));
        }
        if deadline.is_some_and(|limit| Instant::now() >= limit) {
            return Err(Status::deadline_exceeded(
                "encoder warmup preprocessing timed out",
            ));
        }
        let mut drain = self.drain_tx.subscribe();
        if *drain.borrow_and_update() || self.draining.load(Ordering::SeqCst) {
            return Err(Status::cancelled("encoder shutting down"));
        }
        let _cpu = match deadline {
            Some(limit) => tokio::select! {
                biased;
                _ = drain.wait_for(|&draining| draining) => {
                    return Err(Status::cancelled("encoder shutting down"));
                }
                () = tokio::time::sleep_until(limit) => {
                    return Err(Status::deadline_exceeded(
                        "encoder warmup preprocessing timed out",
                    ));
                }
                permit = self.cpu.clone().acquire_owned() => {
                    permit.map_err(|_| Status::unavailable("encoder CPU supply closed"))?
                }
            },
            None => tokio::select! {
                biased;
                _ = drain.wait_for(|&draining| draining) => {
                    return Err(Status::cancelled("encoder shutting down"));
                }
                permit = self.cpu.clone().acquire_owned() => {
                    permit.map_err(|_| Status::unavailable("encoder CPU supply closed"))?
                }
            },
        };
        // Register in-flight BEFORE the final drain check using SeqCst ordering against
        // `drain()` + `active()` so shutdown cannot miss a processor allowed to start.
        let _inflight = WarmupInflightGuard::new(&self.warmup_inflight);
        if *drain.borrow() || self.draining.load(Ordering::SeqCst) {
            return Err(Status::cancelled("encoder shutting down"));
        }
        if deadline.is_some_and(|limit| Instant::now() >= limit) {
            return Err(Status::deadline_exceeded(
                "encoder warmup preprocessing timed out",
            ));
        }
        let memory = self.cpu_memory();
        let items = vec![EncoderMediaItem {
            url: image_url,
            detail: None,
        }];
        let artifact = (self.processor)(EncoderModality::Image, items, memory.clone()).await?;
        Ok((artifact, memory))
    }

    /// Rejects new requests from now on and cancels every admitted one.
    pub fn drain(&self) {
        self.draining.store(true, Ordering::SeqCst);
        self.drain_tx.send_replace(true);
        if let Ok(ledger) = self.owners.lock() {
            for owner in ledger.owners.values() {
                owner.cancel.send_replace(true);
            }
        }
    }

    fn scheduler_load(&self) -> sg::SchedulerLoad {
        let (running, waiting) = self.loads();
        sg::SchedulerLoad {
            num_running_reqs: i32::try_from(running).unwrap_or(i32::MAX),
            num_waiting_reqs: i32::try_from(waiting).unwrap_or(i32::MAX),
            num_total_reqs: i32::try_from(running.saturating_add(waiting)).unwrap_or(i32::MAX),
            max_running_requests: i32::try_from(self.config.max_active).unwrap_or(i32::MAX),
            ..Default::default()
        }
    }

    fn engine_load(&self) -> common::EngineLoad {
        let (running, waiting) = self.loads();
        common::EngineLoad {
            running_requests: u32::try_from(running).unwrap_or(u32::MAX),
            waiting_requests: u32::try_from(waiting).unwrap_or(u32::MAX),
            max_running_requests: u32::try_from(self.config.max_active).unwrap_or(u32::MAX),
            dp_rank_mask: smg_grpc_client::engine_load::dp_rank_mask(1),
            ..Default::default()
        }
    }

    fn capabilities(&self) -> Capabilities {
        let mut cap = self.config.capabilities.clone();
        cap.role = "encoder".into();
        normalized_capabilities(cap, self.ready())
    }

    fn model_info(&self) -> sg::GetModelInfoResponse {
        let c = &self.config;
        sg::GetModelInfoResponse {
            model_path: c.model_path.clone(),
            tokenizer_path: c.tokenizer_path.clone(),
            served_model_name: c.served_model_name.clone(),
            model_type: c.model_type.clone(),
            is_generation: true,
            supports_vision: true,
            ..Default::default()
        }
    }

    fn server_info(&self) -> Result<sg::GetServerInfoResponse, Status> {
        let c = &self.config;
        let mut args = serde_json::json!({
            "model_path": c.model_path,
            "served_model_name": c.served_model_name,
            "supports_vision": true,
            "mm_processor": "smg",
            "mm_media_ref_schemes": "http,https,data",
            "sg_computation_role": "encoder",
            "sglang_prepared": serde_json::to_string(&self.capabilities())
                .map_err(|error| Status::internal(error.to_string()))?,
            "max_running_requests": c.max_active,
        });
        if !c.mm_item_limits.is_empty() {
            args["mm_item_limits"] = Value::String(c.mm_item_limits.clone());
        }
        Ok(sg::GetServerInfoResponse {
            server_args: Some(crate::proto_json::struct_from_json(&args.to_string())),
            active_requests: self.scheduler_load().num_total_reqs,
            ..Default::default()
        })
    }

    async fn await_warmup_or_drain(
        &self,
        done_rx: oneshot::Receiver<Result<(EncoderArtifact, Arc<EncoderMemory>), Status>>,
    ) -> Result<(EncoderArtifact, Arc<EncoderMemory>), Status> {
        let mut drain = self.drain_tx.subscribe();
        tokio::select! {
            biased;
            _ = drain.wait_for(|&draining| draining) => {
                Err(Status::cancelled("encoder shutting down"))
            }
            result = done_rx => match result {
                Ok(outcome) => outcome,
                Err(_) => Err(Status::unavailable(
                    "encoder server runtime stopped during warmup preprocessing",
                )),
            },
        }
    }
}

struct CancelOnDrop(watch::Sender<bool>);
impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.send_replace(true);
    }
}

struct WarmupInflightGuard<'a>(&'a AtomicUsize);

impl<'a> WarmupInflightGuard<'a> {
    fn new(counter: &'a AtomicUsize) -> Self {
        counter.fetch_add(1, Ordering::SeqCst);
        Self(counter)
    }
}

impl Drop for WarmupInflightGuard<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

fn is_valid_detail(detail: &str) -> bool {
    detail.is_empty()
        || detail.eq_ignore_ascii_case("auto")
        || detail.eq_ignore_ascii_case("default")
        || detail.eq_ignore_ascii_case("low")
        || detail.eq_ignore_ascii_case("high")
}

async fn wait_cancel(cancel: &mut watch::Receiver<bool>, deadline: Instant) {
    if *cancel.borrow_and_update() {
        return;
    }
    tokio::select! { _ = cancel.changed() => {}, () = tokio::time::sleep_until(deadline) => {} }
}

/// Await `work` to completion while retiring `inflight` if cancellation or `deadline` fires first.
async fn run_retiring_inflight<F, T, G>(
    work: F,
    cancelled: &mut watch::Receiver<bool>,
    deadline: Instant,
    inflight: &mut Option<G>,
) -> T
where
    F: std::future::Future<Output = T>,
{
    let mut work = std::pin::pin!(work);
    tokio::select! {
        biased;
        out = &mut work => out,
        () = wait_cancel(cancelled, deadline), if inflight.is_some() => {
            drop(inflight.take());
            work.await
        }
    }
}

#[derive(Clone)]
struct EncoderService {
    runtime: Arc<EncoderRuntime>,
}

impl EncoderService {
    fn load(&self) -> sg::SchedulerLoad {
        self.runtime.scheduler_load()
    }
}

#[tonic::async_trait]
impl ep::sglang_encoder_server::SglangEncoder for EncoderService {
    async fn encode(
        &self,
        request: Request<EncodeRequest>,
    ) -> Result<Response<ep::EncodeResponse>, Status> {
        let remaining = crate::grpc_timeout(request.metadata())
            .ok_or_else(|| Status::invalid_argument("Encode requires a valid bounded deadline"))?;
        let trace_headers = crate::trace_context::trace_headers(request.metadata());
        self.runtime
            .encode_with_trace(request.into_inner(), remaining, trace_headers)
            .await?;
        Ok(Response::new(ep::EncodeResponse::default()))
    }

    async fn send(
        &self,
        _: Request<ep::SendRequest>,
    ) -> Result<Response<ep::SendResponse>, Status> {
        Err(Status::unimplemented(
            "native receivers use the bound HTTP facade",
        ))
    }

    async fn scheduler_receive_url(
        &self,
        _: Request<ep::SchedulerReceiveUrlRequest>,
    ) -> Result<Response<ep::SchedulerReceiveUrlResponse>, Status> {
        Err(Status::unimplemented(
            "native receivers use the bound HTTP facade",
        ))
    }
}

impl crate::load_stream::RankedLoads for EncoderService {
    fn rank_ids(&self, ranks: &mut Vec<i32>) {
        ranks.push(0);
    }

    fn rank_record(&self, rank: i32) -> Option<common::EngineLoad> {
        if rank != 0 {
            return None;
        }
        Some(self.runtime.engine_load())
    }
}

macro_rules! unsupported_encoder_rpcs {
    ($($method:ident($request:ty) -> $response:ty;)+) => {
        $(
            fn $method<'service, 'rpc>(
                &'service self,
                _: Request<$request>,
            ) -> futures::future::BoxFuture<'rpc, Result<Response<$response>, Status>>
            where
                'service: 'rpc,
                Self: 'rpc,
            {
                Box::pin(std::future::ready(Err(Status::unimplemented("not available on the encoder"))))
            }
        )+
    };
}

#[tonic::async_trait]
impl sg::sglang_scheduler_server::SglangScheduler for EncoderService {
    type GenerateStream = BoxStream<sg::GenerateResponse>;
    type GetTokenizerStream = BoxStream<common::GetTokenizerChunk>;
    type SubscribeKvEventsStream = BoxStream<common::KvEventBatch>;

    async fn health_check(
        &self,
        _: Request<sg::HealthCheckRequest>,
    ) -> Result<Response<sg::HealthCheckResponse>, Status> {
        Ok(Response::new(sg::HealthCheckResponse {
            healthy: self.runtime.ready(),
            ..Default::default()
        }))
    }

    async fn get_model_info(
        &self,
        _: Request<sg::GetModelInfoRequest>,
    ) -> Result<Response<sg::GetModelInfoResponse>, Status> {
        Ok(Response::new(self.runtime.model_info()))
    }

    async fn get_server_info(
        &self,
        _: Request<sg::GetServerInfoRequest>,
    ) -> Result<Response<sg::GetServerInfoResponse>, Status> {
        Ok(Response::new(self.runtime.server_info()?))
    }

    async fn get_loads(
        &self,
        request: Request<sg::GetLoadsRequest>,
    ) -> Result<Response<sg::GetLoadsResponse>, Status> {
        if request.into_inner().dp_rank.is_some_and(|rank| rank != 0) {
            return Ok(Response::new(sg::GetLoadsResponse {
                aggregate: Some(sg::AggregateMetrics::default()),
                ..Default::default()
            }));
        }
        let load = self.load();
        Ok(Response::new(sg::GetLoadsResponse {
            dp_rank_count: 1,
            aggregate: Some(sg::AggregateMetrics {
                total_running_reqs: load.num_running_reqs,
                total_waiting_reqs: load.num_waiting_reqs,
                total_reqs: load.num_total_reqs,
                ..Default::default()
            }),
            loads: vec![load],
            dp_rank_count_verified: true,
            ..Default::default()
        }))
    }

    async fn subscribe_kv_events(
        &self,
        request: Request<common::SubscribeKvEventsRequest>,
    ) -> Result<Response<Self::SubscribeKvEventsStream>, Status> {
        if !request.into_inner().loads_only {
            return Err(Status::unimplemented("encoder has no KV cache events"));
        }
        Ok(Response::new(crate::load_stream::load_records(
            Arc::new(self.clone()),
            None,
            Default::default(),
        )))
    }

    unsupported_encoder_rpcs! {
        generate(sg::GenerateRequest) -> Self::GenerateStream;
        embed(sg::EmbedRequest) -> sg::EmbedResponse;
        abort(sg::AbortRequest) -> sg::AbortResponse;
        flush_cache(common::FlushCacheRequest) -> common::FlushCacheResponse;
        start_profile(common::StartProfileRequest) -> common::ProfileResponse;
        stop_profile(common::StopProfileRequest) -> common::ProfileResponse;
        get_tokenizer(common::GetTokenizerRequest) -> Self::GetTokenizerStream;
        load_lo_ra_adapter(sg::LoadLoRaAdapterRequest) -> sg::LoadLoRaAdapterResponse;
        unload_lo_ra_adapter(sg::UnloadLoRaAdapterRequest) -> sg::UnloadLoRaAdapterResponse;
        list_loaded_lo_ra_adapters(sg::ListLoadedLoRaAdaptersRequest) -> sg::ListLoadedLoRaAdaptersResponse;
    }
}

pub struct EncoderServer {
    thread: ServerThread,
    runtime: Arc<EncoderRuntime>,
    handle: tokio::runtime::Handle,
}

impl EncoderServer {
    /// Bind the IPC and gRPC endpoints, and start the encoder server thread.
    pub fn start(
        config: EncoderConfig,
        processor: EncoderProcessor,
    ) -> Result<Self, ServicerError> {
        Self::start_with_heartbeat(config, processor, DEFAULT_HEARTBEAT)
    }

    pub(crate) fn start_with_heartbeat(
        config: EncoderConfig,
        processor: EncoderProcessor,
        heartbeat: HeartbeatConfig,
    ) -> Result<Self, ServicerError> {
        if config.control_listen.is_empty() {
            return Err(ServicerError::InvalidConfig(
                "missing encoder control listener".into(),
            ));
        }
        let address = config.control_listen.clone();
        let (ready, state) = sync_channel(1);
        let thread = ServerThread::start(
            "sglang-encoder",
            &address,
            move |listener, shutdown, _| async move {
                let link = NativeEncoderLink::bind_with_heartbeat(
                    &config.native_commands,
                    &config.native_events,
                    config.max_active.saturating_mul(16).clamp(64, 65536),
                    heartbeat,
                )
                .await
                .map_err(|error| error.to_string())?;
                let max_control_bytes = config.max_control_bytes;
                let runtime = EncoderRuntime::new(config, link, processor)
                    .map_err(|error| error.to_string())?;
                let service = EncoderService {
                    runtime: runtime.clone(),
                };
                ready
                    .send((runtime.clone(), tokio::runtime::Handle::current()))
                    .map_err(|error| error.to_string())?;
                let health_runtime = runtime.clone();
                let health = HealthReporter::new(
                    &["", super::SERVICE_NAME, super::ENCODER_SERVICE_NAME],
                    Arc::new(move || health_runtime.ready()),
                );
                let draining = shutdown.clone().map(move |_| runtime.drain()).shared();
                let grpc = crate::servicer::grpc_server_builder()
                    .add_service(
                        ep::sglang_encoder_server::SglangEncoderServer::new(service.clone())
                            .max_decoding_message_size(max_control_bytes),
                    )
                    .add_service(sg::sglang_scheduler_server::SglangSchedulerServer::new(
                        service,
                    ))
                    .add_service(HealthServer::new(health))
                    .serve_with_incoming_shutdown(
                        crate::servicer::nodelay_incoming(listener),
                        draining,
                    )
                    .map_err(|error| error.to_string());
                crate::servicer::serve_with_grace(grpc, shutdown).await
            },
        )?;
        let (runtime, handle) = state
            .recv_timeout(Duration::from_secs(5))
            .map_err(|error| ServicerError::Startup(error.to_string()))?;
        Ok(Self {
            thread,
            runtime,
            handle,
        })
    }

    /// On timeout or drain, the detached owner task keeps the CPU permit and `EncoderMemory`
    /// reservation until in-flight blocking work finishes, then drops any late artifact.
    pub fn prepare_warmup_image(
        &self,
        image_url: String,
        timeout: Duration,
    ) -> Result<(EncoderArtifact, Arc<EncoderMemory>), Status> {
        if timeout.is_zero() {
            return Err(Status::deadline_exceeded(
                "encoder warmup preprocessing timed out",
            ));
        }
        if !self.running() {
            return Err(Status::unavailable("encoder server is not running"));
        }
        let (tx, rx) = sync_channel(1);
        let (done_tx, done_rx) = oneshot::channel();
        let deadline = Instant::now().checked_add(timeout);
        let runtime = self.runtime.clone();
        self.handle.spawn(async move {
            let outcome = runtime
                .prepare_warmup_image_with_deadline(image_url, deadline)
                .await;
            let _ = done_tx.send(outcome);
        });
        let waiter_runtime = self.runtime.clone();
        let waiter = self.handle.spawn(async move {
            let outcome = waiter_runtime.await_warmup_or_drain(done_rx).await;
            let _ = tx.send(outcome);
        });
        match rx.recv_timeout(timeout) {
            Ok(result) => result,
            Err(RecvTimeoutError::Timeout) => {
                waiter.abort();
                Err(Status::deadline_exceeded(
                    "encoder warmup preprocessing timed out",
                ))
            }
            Err(RecvTimeoutError::Disconnected) => Err(Status::unavailable(
                "encoder server runtime stopped during warmup preprocessing",
            )),
        }
    }

    /// Rejects new requests from now on and cancels every admitted one.
    pub fn drain(&self) {
        self.runtime.drain();
    }

    /// Reserves `bytes` of the encoder's CPU budget, which preprocessing shares;
    /// `resource_exhausted` when the budget lacks room.
    pub fn reserve_cpu_bytes(&self, bytes: usize) -> Result<Arc<EncoderMemory>, Status> {
        let memory = self.runtime.cpu_memory();
        memory.reserve(bytes)?;
        Ok(memory)
    }

    /// Return the total number of currently running, queued, and in-flight warmup encode
    /// operations.
    pub fn active(&self) -> usize {
        let (running, waiting) = self.runtime.loads();
        running + waiting + self.runtime.warmup_inflight.load(Ordering::SeqCst)
    }

    /// Return whether the background gRPC server thread is still running.
    pub fn running(&self) -> bool {
        self.thread.running()
    }

    /// The error the server thread ended with, else [`EncoderRuntime::fatal_error`]; `None` when
    /// neither has one.
    pub fn last_error(&self) -> Result<Option<String>, ServicerError> {
        if let Some(error) = self.thread.last_error()? {
            return Ok(Some(error));
        }
        Ok(self.runtime.fatal_error())
    }

    /// Cancels in-flight requests and stops the server thread, waiting up to `timeout`.
    pub fn stop(&self, timeout: Duration) -> Result<(), ServicerError> {
        self.drain();
        self.thread.stop(timeout)
    }
}

#[cfg(test)]
#[expect(
    clippy::disallowed_methods,
    reason = "unit tests spawn concurrent encoder tasks"
)]
#[path = "../../tests/unit/sglang/encoder/tests.rs"]
mod tests;
