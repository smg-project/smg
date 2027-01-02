//! The connector: the frontend-side request/response layer over a
//! [`ConnectedTransport`]. Adapted from the Apache-2.0 reference
//! `vllm-engine-core-client` (vllm-project/vllm) client, scoped to SMG's needs:
//!
//! - DP load balancing for unpinned requests: the connector picks the
//!   least-loaded engine from the piggybacked per-rank `scheduler_stats`
//!   (mirroring vLLM's frontend DP client). An SMG-stamped
//!   `data_parallel_rank` remains authoritative.
//! - No DP coordinator process: for a lockstep engine group the connector plays
//!   the wake role itself, over the input socket each rank already listens on.
//! - Utility RPCs (`call_utility`, vLLM only): one call to one rank, correlated
//!   by a call id this client issues. Pending calls live in the request
//!   registry, so the one dispatcher resolves their replies and fails them with
//!   the requests when the engine dies. Upstream's management wrappers (LoRA
//!   add/remove, sleep/wake, profiling, weight updates) stay unported; the
//!   prefix-cache reset is built on it by the adapter.

use std::{
    collections::{HashMap, HashSet, VecDeque},
    hash::{BuildHasher, RandomState},
    ops::ControlFlow,
    sync::{
        atomic::{AtomicBool, AtomicI64, AtomicU64, AtomicUsize, Ordering},
        Arc, OnceLock,
    },
    time::Duration,
};

use bytes::Bytes;
use futures::{Stream, StreamExt};
use parking_lot::Mutex;
use tokio::{
    sync::{mpsc, oneshot, watch, Notify},
    task::JoinHandle,
    time::Instant,
};
use tracing::{info, trace, warn};
use zeromq::{RouterSendHalf, SocketRecv};

use crate::{
    codec::{FrameStr, OpaqueValue},
    error::{Error, Result},
    load_signal::LoadSignal,
    protocol::{
        cache_hits::CacheHits, kv_transfer::KvTransferStats, sglang::SglangProtocol,
        tokenspeed::TokenSpeedProtocol, trtllm::TrtllmProtocol, vllm::VllmProtocol, EngineBatch,
        EngineLoad, EngineOutput, EngineProtocol, StepMetrics, StepTelemetry, UtilityReply,
        WaveEvent,
    },
    transport::{
        run_output_loop_stamped, send_message, ConnectedEngine, ConnectedTransport, EngineId,
    },
};

/// The client for a vLLM EngineCore engine.
pub type EngineCoreClient = Client<VllmProtocol>;
/// The per-request output stream for the vLLM EngineCore connector.
pub type EngineCoreStream = RequestStream<VllmProtocol>;
pub type TokenSpeedClient = Client<TokenSpeedProtocol>;
/// The per-request output stream for the TokenSpeed connector.
pub type TokenSpeedStream = RequestStream<TokenSpeedProtocol>;
pub type SglangClient = Client<SglangProtocol>;
/// The per-request output stream for the SGLang connector.
pub type SglangStream = RequestStream<SglangProtocol>;
/// The TensorRT-LLM connector.
pub type TrtllmClient = Client<TrtllmProtocol>;
/// The per-request output stream for the TensorRT-LLM connector.
pub type TrtllmStream = RequestStream<TrtllmProtocol>;

/// Runs once the request's frame is queued for the input writer; a refused request never runs it.
pub type AtSend<'a> = &'a mut (dyn FnMut() + Send);

/// Per-request channels are unbounded on purpose: the dispatcher fans out under the registry lock,
/// so one slow consumer would stall every request and backpressure would wedge the engine. A queued
/// output carries its request's own id ([`EngineOutput::own_request_id`]), not a step frame's view.
type OutputSender<O> = mpsc::UnboundedSender<Result<(O, Instant, Instant)>>;
type OutputReceiver<O> = mpsc::UnboundedReceiver<Result<(O, Instant, Instant)>>;

struct RequestRegistry<O> {
    closed: Option<Arc<Error>>,
    next_attempt: u64,
    /// Only guards still registered at dispatcher failure may roll back a queued Add.
    drained_attempts: HashSet<u64>,
    requests: HashMap<String, InFlight<O>>,
    retry_ids: HashMap<String, String>,
    utility_calls: HashMap<i64, UtilitySender>,
    in_flight_since: Option<Instant>,
    idle_since: Option<Instant>,
    unanswered_before: Duration,
    silence_window: Duration,
    prefill_tokens_per_sec: u64,
    work_end: Instant,
    busy_started: Arc<Notify>,
    prefill_pending: u64,
    every_step: usize,
}

#[derive(Clone, Copy, Default)]
struct RequestProgress {
    started: bool,
    generated: bool,
}

struct InFlight<O> {
    sender: OutputSender<O>,
    attempt: u64,
    id: FrameStr,
    prompt_tokens: u64,
    admitted_at: Option<Instant>,
    engine_position: Option<usize>,
    enqueued: bool,
    handed: bool,
    progress: RequestProgress,
    rewakes: u8,
    every_step: bool,
}

type UtilitySender = oneshot::Sender<Result<OpaqueValue>>;

impl<O> Default for RequestRegistry<O> {
    fn default() -> Self {
        Self {
            closed: None,
            next_attempt: 0,
            drained_attempts: HashSet::new(),
            requests: HashMap::new(),
            retry_ids: HashMap::new(),
            utility_calls: HashMap::new(),
            in_flight_since: None,
            idle_since: None,
            unanswered_before: Duration::ZERO,
            silence_window: ENGINE_SILENCE_DEATH_TIMEOUT,
            prefill_tokens_per_sec: ENGINE_PREFILL_TOKENS_PER_SEC,
            work_end: Instant::now(),
            busy_started: Arc::new(Notify::new()),
            prefill_pending: 0,
            every_step: 0,
        }
    }
}

impl<O: EngineOutput> RequestRegistry<O> {
    fn ensure_open(&self) -> Result<()> {
        let Some(cause) = &self.closed else {
            return Ok(());
        };
        let message = match cause.as_ref() {
            Error::ClientClosed { message } => message.clone(),
            other => other.to_string(),
        };
        Err(Error::ClientClosed { message })
    }

    fn register(
        &mut self,
        request_id: String,
        prompt_tokens: u64,
        every_step: bool,
    ) -> Result<OutputReceiver<O>> {
        self.ensure_open()?;
        if self.requests.contains_key(&request_id) || self.retry_ids.contains_key(&request_id) {
            return Err(Error::DuplicateRequestId { request_id });
        }
        let (sender, receiver) = mpsc::unbounded_channel();
        let now = Instant::now();
        if self.requests.is_empty() {
            if self
                .idle_since
                .take()
                .is_some_and(|since| now.saturating_duration_since(since) >= self.silence_window)
            {
                self.unanswered_before = Duration::ZERO;
            }
            self.in_flight_since = Some(now);
            self.busy_started.notify_one();
        }
        self.next_attempt = self.next_attempt.saturating_add(1);
        let attempt = self.next_attempt;
        let id = FrameStr::from(request_id.as_str());
        self.requests.insert(
            request_id,
            InFlight {
                sender,
                attempt,
                id,
                prompt_tokens,
                admitted_at: None,
                engine_position: None,
                enqueued: false,
                handed: false,
                progress: RequestProgress::default(),
                rewakes: 0,
                every_step,
            },
        );
        if every_step {
            self.every_step += 1;
        }
        Ok(receiver)
    }

    fn handed(&mut self, request_id: &str, attempt: u64, prompt_tokens: Option<u64>) {
        let Some(entry) = self.requests.get_mut(request_id) else {
            return;
        };
        if entry.attempt != attempt || entry.handed {
            return;
        }
        entry.handed = true;
        if let Some(tokens) = prompt_tokens {
            entry.prompt_tokens = tokens;
        }
        if entry.progress.started {
            return;
        }
        let prompt_tokens = entry.prompt_tokens;
        self.prefill_pending = self.prefill_pending.saturating_add(prompt_tokens);
        let allowance = self.prefill_allowance(prompt_tokens);
        if !allowance.is_zero() {
            let now = Instant::now();
            if let Some(since) = self.in_flight_since.filter(|_| now > self.work_end) {
                self.unanswered_before = self
                    .unanswered_before
                    .saturating_add(now.saturating_duration_since(since.max(self.work_end)));
            }
            self.work_end = deadline(self.work_end.max(now), allowance);
        }
    }

    fn prefilled(&mut self, entry: &mut InFlight<O>) {
        if !entry.progress.started {
            entry.progress.started = true;
            if entry.handed {
                self.prefill_pending = self.prefill_pending.saturating_sub(entry.prompt_tokens);
            }
        }
    }

    fn retire(&mut self, request_id: &str) -> Option<InFlight<O>> {
        let mut entry = self.requests.remove(request_id)?;
        if entry.id.as_str() != request_id {
            self.retry_ids.remove(entry.id.as_str());
        }
        let now = Instant::now();
        self.prefilled(&mut entry);
        if entry.every_step {
            self.every_step = self.every_step.saturating_sub(1);
        }
        if self.requests.is_empty() {
            if let Some(since) = self.in_flight_since.take() {
                self.unanswered_before += now.saturating_duration_since(since.max(self.work_end));
            }
            self.idle_since = Some(now);
        }
        Some(entry)
    }

    fn output_seen(&mut self, now: Instant) {
        self.unanswered_before = Duration::ZERO;
        if self.in_flight_since.is_some() {
            self.in_flight_since = Some(now);
        }
    }

    fn work_resumes(&mut self, now: Instant) {
        self.work_end = deadline(now, self.prefill_allowance(self.prefill_pending));
    }

    fn unexplained_for(&self, now: Instant) -> Duration {
        self.unanswered_before
            + self.in_flight_since.map_or(Duration::ZERO, |since| {
                now.saturating_duration_since(since.max(self.work_end))
            })
    }

    fn route(&mut self, mut output: O, received_at: Instant) {
        if output.finished() {
            if !self.is_queued_for_engine(output.request_id(), received_at) {
                trace!(
                    request_id = output.request_id(),
                    "terminal output for unknown/unadmitted request; dropping"
                );
                return;
            }
            if let Some(entry) = self.retire(output.request_id()) {
                output.own_request_id(entry.id);
                let at = entry.admitted_at.unwrap_or(received_at);
                let _ = entry.sender.send(Ok((output, at, received_at)));
            }
            return;
        }
        let Some(entry) = self
            .requests
            .get_mut(output.request_id())
            .filter(|entry| entry.admitted_at.is_some_and(|at| at <= received_at))
        else {
            trace!(
                request_id = output.request_id(),
                "output for unknown/unadmitted request; dropping"
            );
            return;
        };
        if !entry.progress.started {
            entry.progress.started = true;
            if entry.handed {
                self.prefill_pending = self.prefill_pending.saturating_sub(entry.prompt_tokens);
            }
        }
        entry.progress.generated |= output.generated_tokens();
        output.own_request_id(entry.id.clone());
        // Keep the entry registered if the stream was dropped: `forward_abort` retires it
        // atomically, so a same-ID retry cannot register in the gap and suppress that abort.
        let at = entry.admitted_at.unwrap_or(received_at);
        let _ = entry.sender.send(Ok((output, at, received_at)));
    }

    fn attempt_of(&self, request_id: &str) -> u64 {
        self.requests
            .get(request_id)
            .map_or(0, |entry| entry.attempt)
    }

    fn mark_queued(&mut self, request_id: &str, attempt: u64, at: Instant) {
        if let Some(entry) = self.requests.get_mut(request_id) {
            if entry.attempt == attempt {
                entry.admitted_at = Some(at);
            }
        }
    }

    fn is_queued_for_engine(&self, request_id: &str, received_at: Instant) -> bool {
        self.requests
            .get(request_id)
            .is_some_and(|entry| entry.admitted_at.is_some_and(|at| at <= received_at))
    }

    fn remove_queued<'a>(
        &mut self,
        request_ids: impl IntoIterator<Item = &'a str>,
        received_at: Instant,
    ) {
        for request_id in request_ids {
            if self.is_queued_for_engine(request_id, received_at) {
                self.retire(request_id);
            }
        }
    }

    fn prefill_pending_tokens(&self) -> u64 {
        self.prefill_pending
    }

    fn take_rewake(&mut self) -> bool {
        let mut due = false;
        for entry in self.requests.values_mut() {
            if entry.handed && !entry.progress.started && entry.rewakes < DRAIN_REWAKES_PER_PROMPT {
                entry.rewakes += 1;
                due = true;
            }
        }
        due
    }

    fn prefill_allowance(&self, tokens: u64) -> Duration {
        if self.prefill_tokens_per_sec == 0 || tokens == 0 {
            return Duration::ZERO;
        }
        let millis = u128::from(tokens) * 1_000 / u128::from(self.prefill_tokens_per_sec);
        Duration::from_millis(u64::try_from(millis).unwrap_or(u64::MAX))
    }

    fn next_tick(&self, now: Instant) -> Instant {
        let left = self
            .silence_window
            .saturating_sub(self.unexplained_for(now));
        let from = self
            .in_flight_since
            .map_or(now, |since| now.max(since).max(self.work_end));
        deadline(from, left).min(deadline(now, self.silence_window))
    }

    fn reported_every_step(&self) -> usize {
        self.every_step
    }

    fn register_utility(&mut self, call_id: i64) -> Result<oneshot::Receiver<Result<OpaqueValue>>> {
        self.ensure_open()?;
        let (sender, receiver) = oneshot::channel();
        self.utility_calls.insert(call_id, sender);
        Ok(receiver)
    }

    fn resolve_utility(&mut self, reply: UtilityReply) {
        let Some(sender) = self.utility_calls.remove(&reply.call_id) else {
            trace!(
                call_id = reply.call_id,
                "utility reply for no waiting call; dropping"
            );
            return;
        };
        let outcome = reply
            .outcome
            .map_err(|message| Error::UtilityCallFailed { message });
        let _ = sender.send(outcome);
    }

    fn fail_all(&mut self, error: Arc<Error>) {
        self.closed.get_or_insert_with(|| error.clone());
        self.retry_ids.clear();
        for (_, entry) in self.requests.drain() {
            self.drained_attempts.insert(entry.attempt);
            let _ = entry.sender.send(Err(Error::Shared(error.clone())));
        }
        self.in_flight_since = None;
        self.unanswered_before = Duration::ZERO;
        self.prefill_pending = 0;
        self.every_step = 0;
        for (_, sender) in self.utility_calls.drain() {
            let _ = sender.send(Err(Error::Shared(error.clone())));
        }
    }
}

#[derive(Clone, Copy)]
struct KvRetention {
    on_finish: bool,
    on_abort: bool,
}

#[derive(Clone, Copy)]
struct InflightRequest {
    retention: KvRetention,
    admitted_at: Option<Instant>,
    /// Per-rank sequence stamped at selection (before `send_add_to_engine`),
    /// strictly greater than `abort_seq` for any abort queued earlier.
    seq: u64,
}

#[derive(Clone, Copy)]
struct PendingAbort {
    abort_gen: u64,
    add_seq: u64,
    observed: bool,
    receiving: bool,
    on_finish: bool,
    /// `u64::MAX` while the abort frame is still being enqueued.
    abort_seq: u64,
    aborted_at: Instant,
    /// `None` while queued behind a blocked writer; required before a stats-only `(0, 0)` snapshot
    /// can reconcile the abort.
    admitted_at: Option<Instant>,
}

enum Cancellation {
    Explicit,
    StreamDropped(u64),
    Rollback { attempt: u64, abort: bool },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AbortRecorded {
    None,
    Tracked(u64),
    Overflow { epoch: u64, abort_gen: u64 },
}

struct BatchAccounting {
    engine_index: u32,
    held: bool,
    raw_counts: Option<(u64, u64)>,
    raw_zero_kv: bool,
    received_at: Instant,
}

#[derive(Default)]
struct IdFilter {
    hash: RandomState,
    words: Vec<u64>,
}

impl IdFilter {
    fn bits(&self, id: &str) -> impl Iterator<Item = (usize, u64)> + use<> {
        let hash = self.hash.hash_one(id);
        [0, 16, 32, 48].into_iter().map(move |shift| {
            let bit = ((hash >> shift) & 0xffff) as usize;
            (bit / 64, 1 << (bit % 64))
        })
    }

    fn insert(&mut self, id: &str) {
        self.words.resize(1024, 0);
        for (word, mask) in self.bits(id) {
            self.words[word] |= mask;
        }
    }

    fn contains(&self, id: &str) -> bool {
        !self.words.is_empty()
            && self
                .bits(id)
                .all(|(word, mask)| self.words[word] & mask != 0)
    }
}

#[derive(Default, Clone, Copy, PartialEq, Eq)]
enum Idle {
    #[default]
    Unknown,
    AwaitingReservation,
    Confirmed,
}

#[derive(Default)]
struct RankAccounting {
    seq: u64,
    next_abort_gen: u64,
    overflow_epoch: u64,
    highest_observed_seq: u64,
    highest_finished_seq: u64,
    inflight: HashMap<String, InflightRequest>,
    pending_aborts: HashMap<String, PendingAbort>,
    pending_aborts_overflow: Option<PendingAbort>,
    overflow_ids: IdFilter,
    lease_ids: IdFilter,
    overflow_prefills: IdFilter,
    last_prefill_abort: u64,
    overflow_unqueued: usize,
    overflow_unadmitted: usize,
    transfer_backed_aborts: HashMap<String, PendingAbort>,
    kv_pinned_by_transfer: bool,
    idle: Idle,
    last_idle_report: Option<(Instant, bool)>,
    idle_until: Option<std::time::Instant>,
}

impl RankAccounting {
    fn next_seq(&mut self) -> u64 {
        self.seq = self.seq.saturating_add(1);
        self.seq
    }

    fn reserve(&mut self, request_id: &str, retention: KvRetention) -> u64 {
        if self.idle == Idle::Confirmed && self.inflight.is_empty() {
            self.idle_until
                .get_or_insert_with(|| Instant::now().into_std());
        }
        let seq = self.next_seq();
        self.inflight.insert(
            request_id.to_string(),
            InflightRequest {
                retention,
                admitted_at: None,
                seq,
            },
        );
        seq
    }

    fn pending_id(&self, id: &str) -> bool {
        self.pending_aborts.contains_key(id)
            || self.transfer_backed_aborts.contains_key(id)
            || self.overflow_ids.contains(id)
            || self.lease_ids.contains(id)
            || self.overflow_prefills.contains(id)
    }

    fn release_leases(&mut self) {
        self.kv_pinned_by_transfer = false;
        if !self.lease_ids.words.is_empty()
            && !self.pending_aborts_overflow.is_some_and(|p| p.receiving)
            && !self.pending_aborts.values().any(|p| p.receiving)
        {
            self.lease_ids.words = Vec::new();
        }
    }

    fn record_abort(
        &mut self,
        request_id: &str,
        entry: InflightRequest,
        progress: RequestProgress,
        now: Instant,
    ) -> AbortRecorded {
        self.idle = Idle::Unknown;
        self.next_abort_gen = self.next_abort_gen.saturating_add(1);
        let abort_gen = self.next_abort_gen;
        if progress.started {
            self.highest_observed_seq = self.highest_observed_seq.max(entry.seq);
        }
        let mut pending = PendingAbort {
            abort_gen,
            add_seq: entry.seq,
            observed: progress.started,
            receiving: entry.retention.on_abort && !progress.generated,
            on_finish: entry.retention.on_finish,
            abort_seq: u64::MAX,
            aborted_at: now,
            admitted_at: None,
        };
        if entry.retention.on_finish {
            if self.transfer_backed_aborts.len() < MAX_PENDING_ABORTS_PER_RANK
                || self.transfer_backed_aborts.contains_key(request_id)
            {
                self.transfer_backed_aborts
                    .insert(request_id.to_string(), pending);
            } else {
                self.overflow_prefills.insert(request_id);
                self.last_prefill_abort = u64::MAX;
            }
        } else {
            self.transfer_backed_aborts.remove(request_id);
        }
        // vLLM keeps the id while a remote pull owns destination blocks,
        // even after the scheduler's queues have drained.
        if pending.receiving {
            self.lease_ids.insert(request_id);
        }
        if self.pending_aborts.len() < MAX_PENDING_ABORTS_PER_RANK
            || self.pending_aborts.contains_key(request_id)
        {
            self.pending_aborts.insert(request_id.to_string(), pending);
            AbortRecorded::Tracked(abort_gen)
        } else {
            let epoch = self.overflow_epoch;
            self.overflow_ids.insert(request_id);
            if let Some(prev) = self.pending_aborts_overflow {
                pending.observed &= prev.observed;
                pending.receiving |= prev.receiving;
            }
            self.pending_aborts_overflow = Some(pending);
            self.overflow_unqueued = self.overflow_unqueued.saturating_add(1);
            self.overflow_unadmitted = self.overflow_unadmitted.saturating_add(1);
            AbortRecorded::Overflow { epoch, abort_gen }
        }
    }

    /// `queued_at` is captured before enqueuing to `input_tx` so it never postdates the writer's
    /// `admitted_at` or an engine reply.
    fn mark_abort_queued(&mut self, request_id: &str, recorded: AbortRecorded, queued_at: Instant) {
        let abort_gen = match recorded {
            AbortRecorded::None => return,
            AbortRecorded::Tracked(abort_gen) | AbortRecorded::Overflow { abort_gen, .. } => {
                abort_gen
            }
        };
        let seq = self.next_seq();
        match recorded {
            AbortRecorded::None => return,
            AbortRecorded::Tracked(abort_gen) => {
                if let Some(pending) = self.pending_aborts.get_mut(request_id) {
                    if pending.abort_gen == abort_gen {
                        pending.abort_seq = seq;
                        pending.aborted_at = pending.aborted_at.max(queued_at);
                    }
                }
            }
            AbortRecorded::Overflow { epoch, .. } => {
                if epoch == self.overflow_epoch {
                    self.overflow_unqueued = self.overflow_unqueued.saturating_sub(1);
                    if let Some(overflow) = &mut self.pending_aborts_overflow {
                        overflow.aborted_at = overflow.aborted_at.max(queued_at);
                        if self.overflow_unqueued == 0 {
                            overflow.abort_seq = seq;
                        }
                    }
                }
            }
        }
        if self.overflow_prefills.contains(request_id) {
            self.last_prefill_abort = seq;
        }
        if let Some(pending) = self.transfer_backed_aborts.get_mut(request_id) {
            if pending.abort_gen == abort_gen {
                pending.abort_seq = seq;
                pending.aborted_at = pending.aborted_at.max(queued_at);
            }
        }
    }

    fn mark_abort_admitted(
        &mut self,
        request_id: &str,
        recorded: AbortRecorded,
        admitted_at: Instant,
    ) {
        match recorded {
            AbortRecorded::None => {}
            AbortRecorded::Tracked(abort_gen) => {
                if let Some(pending) = self.pending_aborts.get_mut(request_id) {
                    if pending.abort_gen == abort_gen {
                        pending.admitted_at = Some(
                            pending
                                .admitted_at
                                .map_or(admitted_at, |at| at.max(admitted_at)),
                        );
                    }
                }
            }
            AbortRecorded::Overflow { epoch, .. } => {
                if epoch == self.overflow_epoch {
                    self.overflow_unadmitted = self.overflow_unadmitted.saturating_sub(1);
                    if self.overflow_unadmitted == 0 {
                        if let Some(overflow) = &mut self.pending_aborts_overflow {
                            overflow.admitted_at = Some(
                                overflow
                                    .admitted_at
                                    .map_or(admitted_at, |at| at.max(admitted_at)),
                            );
                        }
                    }
                }
            }
        }
    }

    fn reconcile_pending_aborts(
        &mut self,
        received_at: Instant,
        cache_window: Duration,
        stats_only_zero: bool,
    ) {
        let highest_finished_seq = self.highest_finished_seq;
        let can_clear_pending = |pending: &PendingAbort| {
            pending.abort_seq < u64::MAX
                && received_at
                    .checked_duration_since(pending.aborted_at)
                    .is_some_and(|elapsed| elapsed >= cache_window)
                && (highest_finished_seq > pending.abort_seq
                    // Local writer admission alone cannot exclude a snapshot
                    // buffered before the engine even saw this Add.
                    || (stats_only_zero
                        && (pending.observed || self.highest_observed_seq > pending.abort_seq)
                        && pending.admitted_at.is_some_and(|at| {
                            received_at
                                .checked_duration_since(at)
                                .is_some_and(|elapsed| elapsed >= cache_window)
                        })))
        };
        self.pending_aborts.retain(|_, pending| {
            let cleared = can_clear_pending(pending);
            self.kv_pinned_by_transfer |= cleared && pending.receiving;
            !cleared
        });
        if let Some(overflow) = self.pending_aborts_overflow.filter(can_clear_pending) {
            self.kv_pinned_by_transfer |= overflow.receiving;
            self.pending_aborts_overflow = None;
            self.overflow_ids.words = Vec::new();
            self.overflow_unqueued = 0;
            self.overflow_unadmitted = 0;
            self.overflow_epoch = self.overflow_epoch.saturating_add(1);
        }
        if highest_finished_seq > self.last_prefill_abort {
            self.overflow_prefills.words = Vec::new();
        }
        if highest_finished_seq > 0 {
            self.transfer_backed_aborts.retain(|_, pending| {
                !(highest_finished_seq > pending.abort_seq
                    && received_at
                        .checked_duration_since(pending.aborted_at)
                        .is_some_and(|elapsed| elapsed >= cache_window))
            });
        }
    }

    fn reconcile_cached_idle(&mut self, cache_window: Duration) -> bool {
        let Some((idle_at, zero_kv)) = self.last_idle_report else {
            return false;
        };
        if self
            .inflight
            .values()
            .any(|entry| entry.admitted_at.is_some())
        {
            return false;
        }
        self.reconcile_pending_aborts(idle_at, cache_window, true);
        if zero_kv {
            self.release_leases();
        }
        self.confirm_idle()
    }

    fn confirm_idle(&mut self) -> bool {
        if self.idle == Idle::Confirmed
            || !self.is_pending_aborts_empty()
            || self.kv_pinned_by_transfer
        {
            return false;
        }
        if self.inflight.is_empty() {
            self.idle = Idle::Confirmed;
            self.idle_until = None;
            true
        } else {
            self.idle = Idle::AwaitingReservation;
            false
        }
    }

    fn is_pending_aborts_empty(&self) -> bool {
        self.pending_aborts.is_empty() && self.pending_aborts_overflow.is_none()
    }
}

/// `kv_cache_usage` stays as reported because prefix pages outlive requests.
fn zero_queue_counts(load: &mut EngineLoad) {
    load.num_running = 0;
    load.num_waiting = 0;
    load.num_skipped_waiting = 0;
    load.num_resident_tokens = load.num_resident_tokens.map(|_| 0);
    load.num_waiting_uncached_tokens = load.num_waiting_uncached_tokens.map(|_| 0);
}

/// Both maps share one mutex: selection takes load then in-flight and release the reverse, so two
/// mutexes would deadlock.
#[derive(Default)]
struct RoutingState {
    load: HashMap<u32, ReceivedLoad>,
    /// The KV-transfer samples each rank's connector reported since the last
    /// [`Client::take_kv_transfer`], folded per engine index once a taker
    /// asked for them ([`Client::keep_kv_transfer`]): the engine reports
    /// them with its steps, the servicer logs them per interval.
    kv_transfer: HashMap<u32, KvTransferStats>,
    /// Cached prompt tokens by source per rank since the last [`Client::take_cache_hits`].
    cache_hits: HashMap<u32, CacheHits>,
    step_telemetry: HashMap<u32, StepTelemetry>,
    step_metrics: HashMap<u32, StepMetrics>,
    /// Per-rank in-flight floor, abort tracking, and idle-KV state, keyed by
    /// engine index.
    ranks: HashMap<u32, RankAccounting>,
    closed: bool,
}

impl RoutingState {
    fn observed(&self, index: u32, received: ReceivedLoad) -> (EngineLoad, std::time::Instant) {
        let mut load = received.load;
        if matches!(self.ranks.get(&index), Some(r) if r.idle == Idle::Confirmed) {
            load.active_kv_usage = Some(0.0);
        }
        (load, received.received_at)
    }

    fn clear_active_kv_usage(&mut self, index: u32) {
        if let Some(ReceivedLoad { load, .. }) = self.load.get_mut(&index) {
            load.active_kv_usage = None;
        }
    }
}

#[cfg(test)]
impl RoutingState {
    fn has_inflight(&self, request_id: &str) -> bool {
        self.ranks
            .values()
            .any(|rank| rank.inflight.contains_key(request_id))
    }

    fn all_inflight_empty(&self) -> bool {
        self.ranks.values().all(|rank| rank.inflight.is_empty())
    }
}

/// Beyond this limit a filter can fence id reuse but cannot prove completion.
const MAX_PENDING_ABORTS_PER_RANK: usize = 512;
/// Pending KV-transfer duration samples kept per rank between metric drains.
const MAX_PENDING_TRANSFER_DURATIONS: usize = 8_192;

enum InputAck {
    Add {
        request_id: String,
        seq: u64,
        attempt: u64,
    },
    Abort {
        request_id: String,
        recorded: AbortRecorded,
    },
}

#[derive(Debug, Clone, Copy)]
struct ReceivedLoad {
    load: EngineLoad,
    received_at: std::time::Instant,
    kv_measured_at: Option<std::time::Instant>,
    kv_fresh: bool,
}

/// How [`Client::engine_load_sample`] ages a confirmed-idle rank's cached snapshot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IdleAging {
    /// For a wire with no idle heartbeat: a confirmed-idle rank with nothing in flight reads zero
    /// age, and a rank leaving idle ages from when idle ended until its next load batch.
    ZeroWhileIdle,
    /// For a wire with an idle heartbeat: age from the last batch plus the stats cache window.
    FromLastBatch,
}

/// Reported load for one rank with its receipt time, sample age, and measurement instant.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct EngineLoadSample {
    pub load: EngineLoad,
    pub received_at: std::time::Instant,
    pub kv_measured_at: Option<std::time::Instant>,
    pub kv_fresh: bool,
    pub age: Duration,
    pub measured_at: Instant,
}

struct InputFrame {
    retained: RetainedInput,
    engine_id: EngineId,
    request_type: Bytes,
    payload: Bytes,
    aux_frames: Vec<Bytes>,
    done: Option<oneshot::Sender<Result<()>>>,
    counted: Option<usize>,
    ack: Option<InputAck>,
}

enum AbortWork {
    Abort(EngineId, String, u64),
    #[cfg(any(test, feature = "test-util"))]
    Flush(oneshot::Sender<()>),
}

#[cfg_attr(
    any(test, feature = "test-util"),
    expect(
        clippy::large_enum_variant,
        reason = "test-only flush barrier is rare and avoids boxing hot-path frames"
    )
)]
enum InputWork {
    Frame(InputFrame),
    #[cfg(any(test, feature = "test-util"))]
    Flush(oneshot::Sender<()>),
}

struct RetainedInput {
    total: Arc<AtomicUsize>,
    bytes: usize,
}

impl RetainedInput {
    fn reserve(total: &Arc<AtomicUsize>, bytes: usize, limit: usize) -> Result<Self> {
        total
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |used| {
                used.checked_add(bytes).filter(|next| *next <= limit)
            })
            .map_err(|retained_bytes| Error::EngineInputBytesFull {
                retained_bytes,
                request_bytes: bytes,
                limit_bytes: limit,
            })?;
        Ok(Self {
            total: Arc::clone(total),
            bytes,
        })
    }
}

impl Drop for RetainedInput {
    fn drop(&mut self) {
        self.total.fetch_sub(self.bytes, Ordering::Relaxed);
    }
}

#[derive(Clone, Copy, Default)]
struct InputQueueLimit {
    frames: usize,
    bytes: usize,
}

#[derive(Default)]
struct InputBudget {
    used: Mutex<InputQueueLimit>,
    released: Notify,
}

/// A queue credit lives until the last transport-owned frame reference is dropped,
/// not until send returns, the caller cancels, or the request registry is retired.
struct InputCredit {
    budget: Arc<InputBudget>,
    bytes: usize,
}

impl Drop for InputCredit {
    fn drop(&mut self) {
        let mut used = self.budget.used.lock();
        used.frames -= 1;
        used.bytes -= self.bytes;
        drop(used);
        self.budget.released.notify_one();
    }
}

struct BudgetedBytes {
    bytes: Bytes,
    _credit: Arc<InputCredit>,
}

impl AsRef<[u8]> for BudgetedBytes {
    fn as_ref(&self) -> &[u8] {
        &self.bytes
    }
}

impl InputCredit {
    fn wrap(self: &Arc<Self>, bytes: Bytes) -> Bytes {
        Bytes::from_owner(BudgetedBytes {
            bytes,
            _credit: self.clone(),
        })
    }
}

struct ClientInner<P: EngineProtocol> {
    input_tx: mpsc::UnboundedSender<InputWork>,
    send_timeout: Mutex<Duration>,
    input_death_timeout: Mutex<Duration>,
    input_queue_limit: Mutex<InputQueueLimit>,
    input_budget: Arc<InputBudget>,
    waiting_adds: AtomicUsize,
    waiting_add_bytes: AtomicUsize,
    waiting_since: Mutex<VecDeque<Instant>>,
    retained_input_bytes: Arc<AtomicUsize>,
    input_byte_limit: AtomicUsize,
    writing_since: Mutex<Option<Instant>>,
    refused: AtomicUsize,
    engines: Vec<ConnectedEngine>,
    admitted_load_keys: Option<HashSet<u32>>,
    engine_layouts: Vec<P::Layout>,
    registry: Mutex<RequestRegistry<P::Output>>,
    routing: Mutex<RoutingState>,
    load_changed: watch::Sender<()>,
    closed_tx: watch::Sender<bool>,
    scan_start: AtomicUsize,
    wave: Option<Mutex<u64>>,
    abort_tx: mpsc::UnboundedSender<AbortWork>,
    /// Positive only: vLLM reserves negative ids for notices it sends unprompted.
    next_call_id: AtomicI64,
    output_clock: Instant,
    last_output_ms: AtomicU64,
    last_scheduler_output_ms: AtomicU64,
    rank_output_gens: Vec<AtomicU64>,
    last_progress_ms: AtomicU64,
    step_reports_since_ms: AtomicU64,
    steps_reported: AtomicBool,
    /// A taker wants the KV-transfer samples the engines report
    /// ([`Client::keep_kv_transfer`]). Until one does, the dispatcher folds
    /// none, so a client nobody drains (the gateway's direct lane) keeps no
    /// growing series. Read by the dispatcher on every batch.
    kv_transfer_wanted: AtomicBool,
    /// Set by [`Client::keep_cache_hits`]; until then the dispatcher sums no cache hits or step metrics.
    cache_hits_wanted: AtomicBool,
    /// Told at every write that may move the figures a load reader reads
    /// ([`Client::signal_loads`]); unset until a reader hands one over.
    load_signal: OnceLock<LoadSignal>,
}

impl<P: EngineProtocol> ClientInner<P> {
    /// A pinned rank is matched against the engine's ZMQ index, since not every vLLM version sends
    /// `data_parallel_rank`; every failed submit path must release its reservation via
    /// `Self::release_one`.
    fn select_engine(
        &self,
        data_parallel_rank: Option<u32>,
        request_id: &str,
        retention: KvRetention,
    ) -> Result<(usize, u64)> {
        match data_parallel_rank {
            Some(rank) => {
                let position = self
                    .engines
                    .iter()
                    .position(|engine| engine.engine_id.engine_index() == Some(rank))
                    .ok_or(Error::InvalidDataParallelRank {
                        rank,
                        num_engines: self.engines.len() as u32,
                    })?;
                let mut routing = self.routing.lock();
                let seq = routing
                    .ranks
                    .entry(rank)
                    .or_default()
                    .reserve(request_id, retention);
                Ok((position, seq))
            }
            None => {
                if self.engines.is_empty() {
                    return Err(Error::ClientClosed {
                        message: "no engines connected".to_string(),
                    });
                }
                let mut routing = self.routing.lock();
                let RoutingState { load, ranks, .. } = &mut *routing;
                let count = self.engines.len();
                let start = self.scan_start.fetch_add(1, Ordering::Relaxed) % count;
                let mut best: Option<(f64, usize)> = None;
                for offset in 0..count {
                    let position = (start + offset) % count;
                    let index = self.engines[position].engine_id.engine_index();
                    let reported = index
                        .and_then(|i| load.get(&i))
                        .map(|report| report.load)
                        .unwrap_or_default();
                    let own = index
                        .and_then(|i| ranks.get(&i))
                        .map_or(0, |rank| rank.inflight.len()) as u64;
                    let waiting = reported
                        .num_waiting
                        .saturating_add(reported.num_skipped_waiting);
                    let mut score = own.max(waiting.saturating_add(reported.num_running)) as f64;
                    if waiting > 0 {
                        score += waiting as f64 * 6.0 * (reported.kv_cache_usage - 0.5).max(0.0);
                    }
                    if best.is_none_or(|(best_score, _)| score < best_score) {
                        best = Some((score, position));
                    }
                }
                let (_, position) = best.unwrap_or((0.0, 0));
                let engine = &self.engines[position];
                let seq = engine.engine_id.engine_index().map_or(0, |index| {
                    ranks
                        .entry(index)
                        .or_default()
                        .reserve(request_id, retention)
                });
                Ok((position, seq))
            }
        }
    }

    fn clock_ms(&self) -> u64 {
        u64::try_from(self.output_clock.elapsed().as_millis()).unwrap_or(u64::MAX)
    }

    /// Never 0, which [`Client::last_output_at`] and [`Client::last_scheduler_output_at`] read as
    /// no output yet.
    fn note_output(&self, scheduler: bool) {
        let now = self.clock_ms().max(1);
        self.last_output_ms.store(now, Ordering::Relaxed);
        if scheduler {
            self.last_scheduler_output_ms.store(now, Ordering::Relaxed);
        }
    }

    fn loads_moved(&self) {
        if let Some(signal) = self.load_signal.get() {
            signal.bump();
        }
    }

    /// Sends `closed()` before releasing `routing`, so a load read that finds the routing closed
    /// finds `closed()` true too. The caller holds `registry` with `closed` set, so `is_alive()`
    /// never reads false before `closed()` turns true.
    fn close_routing(&self) {
        let mut routing = self.routing.lock();
        routing.closed = true;
        routing.ranks.clear();
        routing.load.clear();
        self.closed_tx.send_replace(true);
    }

    fn fail_in_flight(&self, error: Arc<Error>) {
        let mut registry = self.registry.lock();
        registry.fail_all(error);
        self.close_routing();
        drop(registry);
        self.loads_moved();
        self.load_changed.send_replace(());
    }

    fn release_finished<'a>(
        &self,
        batch: BatchAccounting,
        registry: &RequestRegistry<P::Output>,
        finished: impl IntoIterator<Item = (&'a str, bool, bool)>,
        nonterminal: impl IntoIterator<Item = (&'a str, bool)>,
    ) {
        let BatchAccounting {
            engine_index,
            held,
            raw_counts,
            raw_zero_kv,
            received_at,
        } = batch;
        if !held {
            return;
        }
        let mut routing = self.routing.lock();
        let zero_kv = raw_zero_kv;
        let rank = routing.ranks.entry(engine_index).or_default();
        let mut any_nonterminal = false;
        let mut live_aborted = false;
        for (request_id, generated) in nonterminal {
            any_nonterminal = true;
            if let Some(pending) = rank.pending_aborts.get_mut(request_id) {
                live_aborted = true;
                rank.highest_observed_seq = rank.highest_observed_seq.max(pending.add_seq);
                pending.observed = true;
                pending.receiving &= !generated;
                pending.aborted_at = pending.aborted_at.max(received_at);
            } else if rank.overflow_ids.contains(request_id) {
                if let Some(overflow) = &mut rank.pending_aborts_overflow {
                    live_aborted = true;
                    overflow.aborted_at = overflow.aborted_at.max(received_at);
                }
            }
        }
        let mut any_finished = false;
        let mut matched_finish = false;
        let mut finished_from_inflight = 0u64;
        let mut retains_kv = false;
        for (request_id, via_normal_completion, handoff) in finished {
            any_finished = true;
            let aborted_entry = rank.pending_aborts.remove(request_id);
            if let Some(pending) = aborted_entry {
                rank.highest_finished_seq = rank.highest_finished_seq.max(pending.add_seq);
                rank.kv_pinned_by_transfer |= pending.receiving && !via_normal_completion;
            }
            let handed_entry = if rank
                .inflight
                .get(request_id)
                .is_some_and(|e| e.admitted_at.is_some_and(|at| at <= received_at))
            {
                rank.inflight.remove(request_id)
            } else {
                None
            };
            matched_finish |= aborted_entry.is_some() || handed_entry.is_some();
            let marker = rank.transfer_backed_aborts.remove(request_id);
            let was_transfer_backed = if let Some(entry) = handed_entry {
                finished_from_inflight = finished_from_inflight.saturating_add(1);
                rank.highest_finished_seq = rank.highest_finished_seq.max(entry.seq);
                entry.retention.on_finish
            } else if let Some(pending) = aborted_entry {
                pending.on_finish
            } else {
                marker.is_some() || rank.overflow_prefills.contains(request_id)
            };
            // Only a normal terminal output means the prefill finished and pinned blocks; an abort
            // or request error freed them right away.
            if (was_transfer_backed || handoff) && via_normal_completion {
                // Drop closes the receiver before its abort reaches the dispatcher.
                // A terminal can win that race while the entry is still registered.
                if handed_entry.is_none()
                    || registry
                        .requests
                        .get(request_id)
                        .is_none_or(|e| e.sender.is_closed())
                {
                    rank.lease_ids.insert(request_id);
                }
                retains_kv = true;
            }
        }
        let handed_empty = !rank
            .inflight
            .values()
            .any(|entry| entry.admitted_at.is_some());
        let inflight_empty = rank.inflight.is_empty();
        let stats_only_zero = !any_finished && !any_nonterminal && raw_counts == Some((0, 0));
        if handed_empty && !live_aborted && stats_only_zero {
            rank.last_idle_report = Some((received_at, zero_kv));
        } else if !handed_empty
            || live_aborted
            || any_finished
            || any_nonterminal
            || raw_counts.is_some()
        {
            // Preserve the cached idle report across control-only batches
            // (utility replies / wave notices with `load: None` and no outputs).
            rank.last_idle_report = None;
        }
        let allowed_raw = if P::stats_count_finishing() {
            finished_from_inflight
        } else {
            0
        };
        let counts_idle = raw_counts
            .is_some_and(|(running, waiting)| running.saturating_add(waiting) <= allowed_raw);
        let cache_window = P::load_stats_cache_window();
        if handed_empty && !live_aborted && counts_idle {
            rank.reconcile_pending_aborts(received_at, cache_window, stats_only_zero);
        }
        if zero_kv && !retains_kv {
            rank.release_leases();
        }
        let mut cleared_idle = false;
        if retains_kv {
            rank.kv_pinned_by_transfer = true;
            cleared_idle = rank.idle == Idle::Confirmed && raw_counts.is_none();
            rank.idle = Idle::Unknown;
        }
        if handed_empty && !live_aborted && (matched_finish || raw_counts == Some((0, 0))) {
            rank.confirm_idle();
        }
        if inflight_empty && matched_finish {
            if let Some(ReceivedLoad { load, .. }) = routing.load.get_mut(&engine_index) {
                zero_queue_counts(load);
            }
        }
        if cleared_idle {
            routing.clear_active_kv_usage(engine_index);
        }
    }

    fn release_one(
        &self,
        engine_id: &EngineId,
        request_id: &str,
        progress: Option<RequestProgress>,
    ) -> AbortRecorded {
        let Some(index) = engine_id.engine_index() else {
            return AbortRecorded::None;
        };
        let mut routing = self.routing.lock();
        let Some(rank) = routing.ranks.get_mut(&index) else {
            return AbortRecorded::None;
        };
        let mut recorded = AbortRecorded::None;
        let mut cleared_idle = false;
        if let Some(entry) = rank.inflight.remove(request_id) {
            if let Some(progress) = progress {
                cleared_idle = rank.idle == Idle::Confirmed;
                recorded = rank.record_abort(request_id, entry, progress, Instant::now());
            }
        }
        if rank.inflight.is_empty() {
            if progress.is_none() && rank.idle == Idle::AwaitingReservation {
                rank.confirm_idle();
            } else if progress.is_none() && rank.idle == Idle::Confirmed {
                rank.idle_until = None;
            }
            if let Some(ReceivedLoad { load, .. }) = routing.load.get_mut(&index) {
                zero_queue_counts(load);
            }
        }
        if cleared_idle {
            routing.clear_active_kv_usage(index);
        }
        recorded
    }

    #[cfg(test)]
    fn mark_abort_queued(
        &self,
        engine_id: &EngineId,
        request_id: &str,
        recorded: AbortRecorded,
        queued_at: Instant,
    ) {
        if recorded == AbortRecorded::None {
            return;
        }
        let Some(index) = engine_id.engine_index() else {
            return;
        };
        if let Some(rank) = self.routing.lock().ranks.get_mut(&index) {
            rank.mark_abort_queued(request_id, recorded, queued_at);
        }
    }

    fn mark_abort_admitted(
        &self,
        engine_id: &EngineId,
        request_id: &str,
        recorded: AbortRecorded,
        admitted_at: Instant,
    ) {
        if recorded == AbortRecorded::None {
            return;
        }
        let Some(index) = engine_id.engine_index() else {
            return;
        };
        let moved = self
            .routing
            .lock()
            .ranks
            .get_mut(&index)
            .is_some_and(|rank| {
                rank.mark_abort_admitted(request_id, recorded, admitted_at);
                rank.reconcile_cached_idle(P::load_stats_cache_window())
            });
        if moved {
            self.loads_moved();
        }
    }

    /// Locks `registry` then `routing`, matching `route_batch`, keyed by `(seq, attempt)` so a
    /// stale rolled-back Add cannot mark a newer same-ID retry admitted.
    fn mark_admitted(&self, engine_id: &EngineId, request_id: &str, seq: u64, attempt: u64) {
        let mut cleared_idle = false;
        {
            let mut registry = self.registry.lock();
            let mut routing = self.routing.lock();
            let at = Instant::now();
            registry.mark_queued(request_id, attempt, at);
            if let Some(index) = engine_id.engine_index() {
                if let Some(rank) = routing.ranks.get_mut(&index) {
                    if let Some(entry) = rank.inflight.get_mut(request_id) {
                        if entry.seq == seq {
                            entry.admitted_at = Some(at);
                            cleared_idle = rank.idle == Idle::Confirmed;
                            rank.idle = Idle::Unknown;
                            rank.last_idle_report = None;
                        }
                    }
                }
                if cleared_idle {
                    routing.clear_active_kv_usage(index);
                }
            }
        }
        if cleared_idle {
            self.loads_moved();
        }
    }

    /// Reserving before enqueueing keeps the upstream's 100k-message queue from bypassing the
    /// bound; a single oversized frame is allowed only while the budget is empty.
    async fn reserve_input(&self, bytes: usize) -> Arc<InputCredit> {
        loop {
            let released = self.input_budget.released.notified();
            {
                let limit = *self.input_queue_limit.lock();
                let mut used = self.input_budget.used.lock();
                if used.frames == 0
                    || (used.frames < limit.frames
                        && used.bytes <= limit.bytes
                        && bytes <= limit.bytes.saturating_sub(used.bytes))
                {
                    used.frames += 1;
                    used.bytes += bytes;
                    return Arc::new(InputCredit {
                        budget: self.input_budget.clone(),
                        bytes,
                    });
                }
            }
            released.await;
        }
    }

    async fn send_to_engine(
        &self,
        engine_id: &EngineId,
        request_type: Bytes,
        payload: Vec<u8>,
        aux_frames: Vec<Bytes>,
    ) -> Result<()> {
        self.send_frame(engine_id, request_type, payload, aux_frames, None)
            .await
    }

    async fn send_add_to_engine(
        &self,
        engine_id: &EngineId,
        add_ack: (String, u64, u64),
        payload: Vec<u8>,
        aux_frames: Vec<Bytes>,
        owned_queue: bool,
        at_send: AtSend<'_>,
    ) -> Result<()> {
        let bytes = aux_frames.iter().fold(payload.len(), |total, frame| {
            total.saturating_add(frame.len())
        });
        self.admit_add(bytes)?;
        let (done_tx, done_rx) = (!owned_queue).then(oneshot::channel).unzip();
        let (request_id, seq, attempt) = add_ack;
        {
            // An explicit abort may retire this attempt during encoding. Order
            // the ownership check and enqueue together against that abort.
            let mut registry = self.registry.lock();
            registry.ensure_open()?;
            let Some(entry) = registry
                .requests
                .get_mut(&request_id)
                .filter(|e| e.attempt == attempt)
            else {
                return Err(Error::RequestStreamClosed { request_id });
            };
            self.queue_frame_inner(
                (
                    engine_id,
                    Some(InputAck::Add {
                        request_id,
                        seq,
                        attempt,
                    }),
                ),
                P::add_frame(),
                payload,
                aux_frames,
                done_tx,
                Some(bytes),
            )?;
            entry.enqueued = true;
        }
        at_send();
        if let Some(done) = done_rx {
            self.await_writes([done]).await?;
        }
        Ok(())
    }

    fn admit_add(&self, bytes: usize) -> Result<()> {
        if self.input_tx.is_closed() {
            // The writer is gone and left what it never took counted: the
            // enqueue reports the client closed.
            return Ok(());
        }
        let send_timeout = *self.send_timeout.lock();
        let writing_since = *self.writing_since.lock();
        let oldest_waiting = self.waiting_since.lock().front().copied();
        let blocked = [writing_since, oldest_waiting]
            .into_iter()
            .flatten()
            .any(|since| since.elapsed() >= send_timeout);
        if !blocked {
            return Ok(());
        }
        let limit = *self.input_queue_limit.lock();
        let frames = self.waiting_adds.load(Ordering::Acquire);
        let waiting = self.waiting_add_bytes.load(Ordering::Acquire);
        if frames < limit.frames && waiting.saturating_add(bytes) <= limit.bytes {
            return Ok(());
        }
        if self.refused.fetch_add(1, Ordering::AcqRel) == 0 {
            warn!(
                frames,
                bytes = waiting,
                limit_frames = limit.frames,
                limit_bytes = limit.bytes,
                "engine input blocked (a write or the oldest waiting add pending a send \
                 window) and its queue at the bound; refusing new requests until it drains"
            );
        }
        Err(Error::EngineInputFull {
            frames,
            bytes: waiting,
            request_bytes: bytes,
            limit_frames: limit.frames,
            limit_bytes: limit.bytes,
        })
    }

    async fn send_frame(
        &self,
        engine_id: &EngineId,
        request_type: Bytes,
        payload: Vec<u8>,
        aux_frames: Vec<Bytes>,
        counted: Option<usize>,
    ) -> Result<()> {
        let done = self.queue_write(engine_id, request_type, payload, aux_frames, counted)?;
        self.await_writes([done]).await
    }

    fn queue_write(
        &self,
        engine_id: &EngineId,
        request_type: Bytes,
        payload: Vec<u8>,
        aux_frames: Vec<Bytes>,
        counted: Option<usize>,
    ) -> Result<oneshot::Receiver<Result<()>>> {
        let (done_tx, done_rx) = oneshot::channel();
        self.queue_frame(
            engine_id,
            request_type,
            payload,
            aux_frames,
            Some(done_tx),
            counted,
        )?;
        Ok(done_rx)
    }

    async fn await_writes(
        &self,
        pending: impl IntoIterator<Item = oneshot::Receiver<Result<()>>>,
    ) -> Result<()> {
        let timeout = *self.send_timeout.lock();
        let accepted = async {
            for done in pending {
                done.await.map_err(|_writer_gone| Error::ClientClosed {
                    message: "the engine input writer ended".to_string(),
                })??;
            }
            Ok::<(), Error>(())
        };
        match tokio::time::timeout(timeout, accepted).await {
            Ok(result) => result,
            Err(_elapsed) => {
                warn!(
                    ?timeout,
                    "engine did not accept a request frame within the send window; \
                     failing this request, the frame is delivered when the engine reads again"
                );
                Err(Error::EngineInputBlocked { timeout })
            }
        }
    }

    fn queue_frame(
        &self,
        engine_id: &EngineId,
        request_type: Bytes,
        payload: Vec<u8>,
        aux_frames: Vec<Bytes>,
        done: Option<oneshot::Sender<Result<()>>>,
        counted: Option<usize>,
    ) -> Result<()> {
        self.queue_frame_inner(
            (engine_id, None),
            request_type,
            payload,
            aux_frames,
            done,
            counted,
        )
    }

    fn queue_frame_inner(
        &self,
        (engine_id, ack): (&EngineId, Option<InputAck>),
        request_type: Bytes,
        payload: Vec<u8>,
        aux_frames: Vec<Bytes>,
        done: Option<oneshot::Sender<Result<()>>>,
        counted: Option<usize>,
    ) -> Result<()> {
        let bytes = aux_frames.iter().try_fold(payload.len(), |used, frame| {
            used.checked_add(frame.len())
                .ok_or_else(|| Error::EngineInputBytesFull {
                    retained_bytes: self.retained_input_bytes.load(Ordering::Relaxed),
                    request_bytes: usize::MAX,
                    limit_bytes: self.input_byte_limit.load(Ordering::Relaxed),
                })
        })?;
        // Control messages must still pass when the data budget is full.
        let retained = RetainedInput::reserve(
            &self.retained_input_bytes,
            bytes,
            if counted.is_some() {
                self.input_byte_limit.load(Ordering::Relaxed)
            } else {
                usize::MAX
            },
        )?;
        // Held across the send so queue times are in the order the writer pops the frames.
        let mut waiting_since = counted.map(|_| self.waiting_since.lock());
        if let (Some(bytes), Some(waiting_since)) = (counted, waiting_since.as_mut()) {
            self.waiting_adds.fetch_add(1, Ordering::AcqRel);
            self.waiting_add_bytes.fetch_add(bytes, Ordering::AcqRel);
            waiting_since.push_back(Instant::now());
        }
        self.input_tx
            .send(InputWork::Frame(InputFrame {
                retained,
                engine_id: engine_id.clone(),
                request_type,
                payload: payload.into(),
                aux_frames,
                done,
                counted,
                ack,
            }))
            .map_err(|_writer_gone| {
                if let (Some(bytes), Some(waiting_since)) = (counted, waiting_since.as_mut()) {
                    self.waiting_adds.fetch_sub(1, Ordering::AcqRel);
                    self.waiting_add_bytes.fetch_sub(bytes, Ordering::AcqRel);
                    waiting_since.pop_back();
                }
                Error::ClientClosed {
                    message: "the engine input writer ended".to_string(),
                }
            })
    }

    /// No rank is excluded, not even the holder: a rank that skips an update keeps a lower
    /// `current_wave`, and the group's wave numbers must stay identical.
    fn queue_start_wave_writes(&self, wave: u64) -> Result<Vec<oneshot::Receiver<Result<()>>>> {
        let Some((frame, payload)) = P::encode_start_wave(wave)? else {
            return Ok(Vec::new());
        };
        self.engines
            .iter()
            .map(|engine| {
                self.queue_write(
                    &engine.engine_id,
                    frame.clone(),
                    payload.clone(),
                    Vec::new(),
                    None,
                )
            })
            .collect()
    }

    fn queue_start_wave(&self, wave: u64) -> Result<()> {
        let Some((frame, payload)) = P::encode_start_wave(wave)? else {
            return Ok(());
        };
        for engine in &self.engines {
            self.queue_frame(
                &engine.engine_id,
                frame.clone(),
                payload.clone(),
                Vec::new(),
                None,
                None,
            )?;
        }
        Ok(())
    }

    /// The wake is unconditional and bumps the wave: ranks increment `current_wave` as they park
    /// and obey only a wave at or above their own, so the last known number would be dropped.
    async fn wake_group(&self) -> Result<()> {
        let Some(pending) = self.queue_next_wave(|wave| self.queue_start_wave_writes(wave)) else {
            return Ok(());
        };
        self.await_writes(pending?).await
    }

    /// `queue` runs under the clock's lock so wakes reach the input queue in numbered order; it
    /// only queues frames (no lock of its own, no wait).
    fn queue_next_wave<T>(&self, queue: impl FnOnce(u64) -> Result<T>) -> Option<Result<T>> {
        let state = self.wave.as_ref()?;
        let mut current = state.lock();
        *current = current.saturating_add(1);
        Some(queue(*current))
    }

    fn observe_wave(&self, event: WaveEvent, engine_index: u32) {
        let Some(state) = self.wave.as_ref() else {
            warn!(
                ?event,
                engine_index, "wave notification from independent ranks; ignoring"
            );
            return;
        };
        match event {
            // The group parked itself, incrementing its own `current_wave` on the way out; track
            // that so the next wake names a wave the ranks will still accept.
            WaveEvent::Complete(wave) => {
                let advanced = {
                    let mut current = state.lock();
                    let next = (*current).max(wave.saturating_add(1));
                    let advanced = next > *current;
                    *current = next;
                    advanced
                };
                // A drain while a handed prompt has no output may have raced its submit, the holder
                // reading the add after its peers parked. Capped: each round resets the watchdog.
                if advanced && self.registry.lock().take_rewake() {
                    self.queue_wake(wave, "a prompt pending through a drained wave");
                }
            }
            WaveEvent::Start(wave) => {
                {
                    let mut current = state.lock();
                    *current = (*current).max(wave);
                }
                self.queue_wake(wave, "the requested wave");
            }
        }
    }

    fn queue_wake(&self, wave: u64, why: &str) {
        let queued = self
            .queue_next_wave(|next| self.queue_start_wave(next))
            .unwrap_or(Ok(()));
        if let Err(error) = queued {
            warn!(%error, wave, "failed to queue the wake for {why}");
        }
    }

    /// Keep the registry locked until any Abort is queued so a retry cannot overtake it.
    fn cancel_request(
        &self,
        engine_id: &EngineId,
        id: &str,
        cause: Cancellation,
    ) -> Result<Option<oneshot::Receiver<Result<()>>>> {
        let mut registry = self.registry.lock();
        let wire = match cause {
            Cancellation::Explicit => registry.retry_ids.get(id).cloned(),
            _ => None,
        };
        let id = wire.as_deref().unwrap_or(id);
        let entry = registry.requests.get(id);
        let progress = entry.map(|e| e.progress).unwrap_or_default();
        let abort = match cause {
            Cancellation::Explicit => {
                let target = self
                    .engines
                    .iter()
                    .position(|e| e.engine_id == *engine_id)
                    .ok_or(zeromq::ZmqError::Other("abort target is not connected"))?;
                if entry
                    .and_then(|e| e.engine_position)
                    .is_some_and(|pos| pos != target)
                {
                    return Ok(None);
                }
                entry.is_none_or(|e| e.enqueued)
            }
            Cancellation::StreamDropped(attempt) => {
                if entry.is_none_or(|e| e.attempt != attempt) {
                    return Ok(None);
                }
                true
            }
            Cancellation::Rollback { attempt, abort } => {
                if entry.is_none_or(|e| e.attempt != attempt)
                    && !registry.drained_attempts.remove(&attempt)
                {
                    return Ok(None);
                }
                abort
            }
        };
        let recorded = self.release_one(engine_id, id, abort.then_some(progress));
        let (tx, done) = (abort && matches!(cause, Cancellation::Explicit))
            .then(oneshot::channel)
            .unzip();
        let queued = if abort {
            self.queue_abort(engine_id, id, recorded, tx)
        } else {
            Ok(())
        };
        registry.retire(id);
        drop(registry);
        self.loads_moved();
        queued.map(|()| done)
    }

    fn queue_abort(
        &self,
        engine_id: &EngineId,
        request_id: &str,
        recorded: AbortRecorded,
        done: Option<oneshot::Sender<Result<()>>>,
    ) -> Result<()> {
        let payload = P::encode_abort(request_id)?;
        let ack = (recorded != AbortRecorded::None).then(|| InputAck::Abort {
            request_id: request_id.to_string(),
            recorded,
        });
        let mut routing = self.routing.lock();
        let queued_at = Instant::now();
        self.queue_frame_inner(
            (engine_id, ack),
            P::abort_frame(),
            payload,
            Vec::new(),
            done,
            None,
        )?;
        if let Some(rank) = engine_id
            .engine_index()
            .and_then(|i| routing.ranks.get_mut(&i))
        {
            rank.mark_abort_queued(request_id, recorded, queued_at);
        }
        Ok(())
    }
}

fn connection_layout<P: EngineProtocol>(layouts: &[P::Layout]) -> P::Layout {
    let Some(first) = layouts.first() else {
        return P::Layout::default();
    };
    let shared = P::shared_layout(layouts);
    if layouts.iter().any(|layout| layout != first) {
        warn!(
            ?shared,
            "the engines of this connection declare different layouts: each is sent its \
             requests in the form it declared, and every output is read in the `shared` form \
             logged here; an engine whose outputs are laid out otherwise is not read"
        );
    }
    shared
}

/// Direct ZMQ connection to a same-host engine (one or more DP ranks behind one shared transport),
/// generic over the engine's wire protocol `P`.
pub struct Client<P: EngineProtocol> {
    inner: Arc<ClientInner<P>>,
    tasks: Vec<JoinHandle<()>>,
}

impl<P: EngineProtocol> Client<P> {
    /// Build a client over a connected transport, spawning the input writer, the output loop and
    /// the dispatcher.
    pub fn new(transport: ConnectedTransport) -> Self {
        Self::build(transport, None)
    }

    fn build(transport: ConnectedTransport, admitted_load_keys: Option<HashSet<u32>>) -> Self {
        let ConnectedTransport {
            engines,
            input_send,
            mut input_events,
            mut input_recv,
            output_socket,
            ..
        } = transport;

        // A lockstep group keeps its data-parallel size at handshake, while independent ranks are
        // reconfigured to a size of one before they answer.
        let lockstep = engines
            .iter()
            .any(|engine| engine.ready_response.data_parallel_size > 1);
        let engine_layouts: Vec<P::Layout> = engines
            .iter()
            .map(|engine| {
                let layout = P::read_layout(&engine.ready_response);
                info!(
                    engine_id = ?engine.engine_id,
                    ?layout,
                    "engine's wire layout declared at the handshake"
                );
                layout
            })
            .collect();
        let layout = connection_layout::<P>(&engine_layouts);

        let (abort_tx, abort_rx) = mpsc::unbounded_channel();
        let (input_tx, input_rx) = mpsc::unbounded_channel();
        let inner = Arc::new(ClientInner {
            input_tx,
            send_timeout: Mutex::new(ENGINE_SEND_TIMEOUT),
            input_death_timeout: Mutex::new(ENGINE_INPUT_DEATH_TIMEOUT),
            input_queue_limit: Mutex::new(InputQueueLimit {
                frames: ENGINE_INPUT_QUEUE_FRAMES,
                bytes: ENGINE_INPUT_QUEUE_BYTES,
            }),
            input_budget: Arc::new(InputBudget::default()),
            waiting_adds: AtomicUsize::new(0),
            waiting_add_bytes: AtomicUsize::new(0),
            waiting_since: Mutex::new(VecDeque::new()),
            retained_input_bytes: Arc::new(AtomicUsize::new(0)),
            input_byte_limit: AtomicUsize::new(ENGINE_INPUT_RETAINED_BYTES),
            writing_since: Mutex::new(None),
            refused: AtomicUsize::new(0),
            rank_output_gens: (0..engines.len()).map(|_| 0.into()).collect(),
            engines,
            admitted_load_keys,
            engine_layouts,
            registry: Mutex::new(RequestRegistry::default()),
            routing: Mutex::new(RoutingState::default()),
            load_changed: watch::channel(()).0,
            closed_tx: watch::channel(false).0,
            scan_start: AtomicUsize::new(0),
            wave: lockstep.then(|| Mutex::new(0)),
            abort_tx,
            next_call_id: AtomicI64::new(1),
            output_clock: Instant::now(),
            last_output_ms: AtomicU64::new(0),
            last_scheduler_output_ms: AtomicU64::new(0),
            last_progress_ms: AtomicU64::new(0),
            step_reports_since_ms: AtomicU64::new(0),
            steps_reported: AtomicBool::new(false),
            kv_transfer_wanted: AtomicBool::new(false),
            cache_hits_wanted: AtomicBool::new(false),
            load_signal: OnceLock::new(),
        });

        // A disconnect queued before an identity's last accept belongs to a replaced earlier
        // connection and is not this link's; one after it is the engine's own loss.
        let mut gone: HashSet<Bytes> = HashSet::new();
        while let Ok(event) = input_events.try_recv() {
            match event {
                zeromq::SocketEvent::Accepted(_, peer) => {
                    gone.remove(&peer[..]);
                }
                zeromq::SocketEvent::Disconnected(peer) => {
                    info!(
                        ?peer,
                        "an input peer disconnected before this link was admitted"
                    );
                    gone.insert(Bytes::from(peer));
                }
                _ => {}
            }
        }
        let lost_at_admission = inner
            .engines
            .iter()
            .map(|engine| &engine.engine_id)
            .find(|engine_id| gone.contains(&engine_id[..]))
            .cloned();

        let writer_inner = inner.clone();
        #[expect(
            clippy::disallowed_methods,
            reason = "background tasks are aborted on client drop"
        )]
        let input_task = tokio::spawn(async move {
            tokio::select! {
                () = run_input_writer::<P>(input_send, input_rx, writer_inner.clone()) => {}
                () = async {
                    // Polling the receive half drives read-side EOF detection even
                    // when no more writes are sent to a disconnected engine.
                    loop {
                        match input_recv.recv().await {
                            Ok(message) => trace!(
                                frames = message.len(),
                                "ignoring unexpected post-registration input message"
                            ),
                            Err(error) => {
                                warn!(%error, "input receiver ended; idle disconnect detection stopped");
                                break;
                            }
                        }
                    }
                    std::future::pending::<()>().await;
                } => {}

                () = async {
                    if let Some(engine_id) = lost_at_admission {
                        warn!(
                            ?engine_id,
                            "an engine of this link disconnected while the handshake admitted it"
                        );
                        writer_inner.fail_in_flight(Arc::new(Error::EngineCoreDead));
                        return;
                    }
                    while let Some(event) = input_events.next().await {
                        let zeromq::SocketEvent::Disconnected(peer) = event else {
                            continue;
                        };
                        if !writer_inner
                            .engines
                            .iter()
                            .any(|engine| engine.engine_id[..] == peer[..])
                        {
                            info!(
                                ?peer,
                                "an input peer that is not an engine of this link disconnected; ignored"
                            );
                            continue;
                        }
                        warn!(?peer, "engine input transport disconnected after queue admission");
                        writer_inner.fail_in_flight(Arc::new(Error::EngineCoreDead));
                        return;
                    }
                    // Monitor closure alone does not prove engine death.
                    std::future::pending::<()>().await;
                } => {}
            }
        });
        let (out_tx, out_rx) = mpsc::channel(256);
        #[expect(
            clippy::disallowed_methods,
            reason = "background tasks are aborted on client drop"
        )]
        let output_task = tokio::spawn(run_output_loop_stamped::<P>(output_socket, out_tx, layout));
        #[expect(
            clippy::disallowed_methods,
            reason = "background tasks are aborted on client drop"
        )]
        let dispatch_task = tokio::spawn(run_dispatcher::<P>(out_rx, abort_rx, inner.clone()));

        Self {
            inner,
            tasks: vec![input_task, output_task, dispatch_task],
        }
    }

    /// The engines connected on this transport.
    pub fn engines(&self) -> &[ConnectedEngine] {
        &self.inner.engines
    }

    /// Whether the connection is still live.
    pub fn is_alive(&self) -> bool {
        self.inner.registry.lock().closed.is_none()
    }

    /// A receiver that turns `true` once the connection closes terminally.
    pub fn closed(&self) -> watch::Receiver<bool> {
        self.inner.closed_tx.subscribe()
    }

    /// Bound how long a submit, abort or utility call waits for zeromq to accept its frame in the
    /// local peer queue (`ENGINE_SEND_TIMEOUT` by default).
    pub fn set_send_timeout(&self, timeout: Duration) {
        *self.inner.send_timeout.lock() = timeout;
    }

    /// Bound how long admission to a full zeromq peer queue may stall before the engine is treated
    /// as dead and the client closes (`ENGINE_INPUT_DEATH_TIMEOUT` by default).
    pub fn set_input_death_timeout(&self, timeout: Duration) {
        *self.inner.input_death_timeout.lock() = timeout;
    }

    /// Bound how long the engine may stay silent with requests in flight, past its prefill
    /// allowance, before it is treated as dead ([`ENGINE_SILENCE_DEATH_TIMEOUT`] by default).
    pub fn set_silence_death_timeout(&self, timeout: Duration) {
        self.inner.registry.lock().silence_window = timeout;
    }

    /// Set the prefill rate the silence watchdog allows for the prompt tokens the engine has
    /// accepted ([`ENGINE_PREFILL_TOKENS_PER_SEC`] by default).
    pub fn set_prefill_tokens_per_sec(&self, tokens_per_sec: u64) {
        self.inner.registry.lock().prefill_tokens_per_sec = tokens_per_sec;
    }

    /// Bound the frames and payload bytes of add-requests waiting behind a blocked input, past
    /// which a new one fails at once with [`Error::EngineInputFull`].
    pub fn set_input_queue_limit(&self, frames: usize, bytes: usize) {
        *self.inner.input_queue_limit.lock() = InputQueueLimit { frames, bytes };
        self.inner.input_budget.released.notify_one();
    }

    /// Bound logical payload bytes queued or being sent by this client (8 GiB by default, capped at
    /// usize::MAX).
    pub fn set_input_byte_limit(&self, bytes: usize) {
        self.inner.input_byte_limit.store(bytes, Ordering::Relaxed);
    }

    /// The latest per-rank load for one engine index (DP routing signal), if any batch has been
    /// seen from it yet.
    pub fn engine_load(&self, engine_index: u32) -> Option<EngineLoad> {
        self.engine_load_observation(engine_index)
            .map(|(load, _)| load)
    }

    /// A receiver woken on each change to the cached engine loads and on connection shutdown.
    pub fn load_updates(&self) -> watch::Receiver<()> {
        self.inner.load_changed.subscribe()
    }

    /// The rank's latest load and when this client received it.
    pub fn engine_load_observation(
        &self,
        engine_index: u32,
    ) -> Option<(EngineLoad, std::time::Instant)> {
        let routing = self.inner.routing.lock();
        if routing.closed {
            return None;
        }
        Some(routing.observed(engine_index, *routing.load.get(&engine_index)?))
    }

    /// Latest load and receipt time for every reported engine, sorted by engine index.
    pub fn engine_load_observations(&self) -> Vec<(u32, EngineLoad, std::time::Instant)> {
        let routing = self.inner.routing.lock();
        if routing.closed {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(routing.load.len());
        for (&index, &received) in &routing.load {
            let (load, received_at) = routing.observed(index, received);
            out.push((index, load, received_at));
        }
        drop(routing);
        out.sort_unstable_by_key(|(index, _, _)| *index);
        out
    }

    /// Latest reported load, receipt time, sample age, and measurement instant (`None` if cold).
    pub fn engine_load_sample(&self, index: u32, aging: IdleAging) -> Option<EngineLoadSample> {
        let routing = self.inner.routing.lock();
        if routing.closed {
            return None;
        }
        let mut received = *routing.load.get(&index)?;
        let measured_at = Instant::now();
        let now = measured_at.into_std();
        let rank = routing.ranks.get(&index);
        let idle = rank.is_some_and(|r| r.idle == Idle::Confirmed);
        received.load = routing.observed(index, received).0;
        let zero_while_idle = aging == IdleAging::ZeroWhileIdle;
        let age = if zero_while_idle && idle && rank.is_some_and(|r| r.inflight.is_empty()) {
            Duration::ZERO
        } else if let Some(since) = rank.filter(|_| zero_while_idle).and_then(|r| r.idle_until) {
            now.saturating_duration_since(since.max(received.received_at))
        } else {
            now.saturating_duration_since(received.received_at)
                .saturating_add(P::load_stats_cache_window())
        };
        Some(EngineLoadSample {
            load: received.load,
            received_at: received.received_at,
            kv_measured_at: received.kv_measured_at,
            kv_fresh: received.kv_fresh,
            age,
            measured_at,
        })
    }

    /// The KV-transfer samples each rank reported since the last call, sorted by engine index, with
    /// no entry for a rank that reported none.
    pub fn take_kv_transfer(&self) -> Vec<(u32, KvTransferStats)> {
        let taken = std::mem::take(&mut self.inner.routing.lock().kv_transfer);
        let mut reports: Vec<(u32, KvTransferStats)> = taken
            .into_iter()
            .filter(|(_, stats)| !stats.is_empty())
            .collect();
        reports.sort_unstable_by_key(|(engine_index, _)| *engine_index);
        reports
    }

    /// The cached prompt tokens by source each rank reported since the last call, by engine index.
    pub fn take_cache_hits(&self) -> Vec<(u32, CacheHits)> {
        let taken = std::mem::take(&mut self.inner.routing.lock().cache_hits);
        let mut reports: Vec<(u32, CacheHits)> = taken.into_iter().collect();
        reports.sort_unstable_by_key(|(engine_index, _)| *engine_index);
        reports
    }

    /// Pending per-rank step telemetry deltas and KV-transfer durations since the last call.
    pub fn take_step_metrics(&self) -> Vec<(u32, StepMetrics)> {
        let map = std::mem::take(&mut self.inner.routing.lock().step_metrics);
        let mut out: Vec<_> = map.into_iter().collect();
        out.sort_unstable_by_key(|(i, _)| *i);
        out
    }

    /// Cumulative step telemetry for `engine_index`, if any has arrived.
    pub fn step_telemetry(&self, engine_index: u32) -> Option<StepTelemetry> {
        let routing = self.inner.routing.lock();
        routing.step_telemetry.get(&engine_index).copied()
    }

    /// How long the engine has produced nothing while this client holds
    /// requests in flight on it that the engine reports on every step
    /// ([`EngineProtocol::reported_every_step`]): the time since its last
    /// output batch of any kind (a token, a completion, a stats-only step)
    /// or sign of progress noted outside its output wire
    /// ([`Self::note_progress`]), counted from the dispatch of the first such
    /// request after a spell without one; `None` while none is in flight. A
    /// request the engine reports at intervals (one that does not stream, one
    /// streamed every so
    /// many tokens) is quiet while healthy, so it counts no silence of its
    /// own, though its prompt counts in [`Self::prefill_pending_tokens`]
    /// (its prefill silences the rest). A frozen engine keeps its connection
    /// open and its last load report standing, so this is the first sign of
    /// it: the servicer puts it on the load record it pushes
    /// (`EngineLoad.engine_silence_ms`) for the gateway's wedge rule, with
    /// [`Self::reports_steps`] beside it to say whether the silence is the
    /// scheduler's own.
    pub fn output_silence(&self) -> Option<Duration> {
        if self.inner.registry.lock().reported_every_step() == 0 {
            return None;
        }
        let since = Duration::from_millis(
            self.inner
                .last_output_ms
                .load(Ordering::Relaxed)
                .max(self.inner.last_progress_ms.load(Ordering::Relaxed))
                .max(self.inner.step_reports_since_ms.load(Ordering::Relaxed)),
        );
        Some(self.inner.output_clock.elapsed().saturating_sub(since))
    }

    /// When the engine last sent an output batch of any kind (a token, a completion, a stats-only
    /// step), to the millisecond; `None` before the first.
    pub fn last_output_at(&self) -> Option<Instant> {
        let millis = self.inner.last_output_ms.load(Ordering::Relaxed);
        (millis > 0).then(|| self.inner.output_clock + Duration::from_millis(millis))
    }

    /// When the engine last sent a scheduler output batch (a token, a completion, or a stats-only
    /// step), to the millisecond; `None` before the first. Control-only frames (utility replies,
    /// DP wave notices) do not advance it.
    pub fn last_scheduler_output_at(&self) -> Option<Instant> {
        let millis = self.inner.last_scheduler_output_ms.load(Ordering::Relaxed);
        (millis > 0).then(|| self.inner.output_clock + Duration::from_millis(millis))
    }

    /// Output batches received from `index`, including token-only batches (`0` if none).
    pub fn rank_output_generation(&self, index: u32) -> u64 {
        let p = self
            .inner
            .engines
            .iter()
            .position(|x| x.engine_id.engine_index() == Some(index));
        p.map_or(0, |p| {
            self.inner.rank_output_gens[p].load(Ordering::Acquire)
        })
    }

    /// Whether the engine reports every scheduler step: it has sent a stats-only step, or
    /// [`Self::note_reports_steps`] was called.
    pub fn reports_steps(&self) -> bool {
        self.inner.steps_reported.load(Ordering::Relaxed)
    }

    /// Mark the engine as reporting every scheduler step, for a launcher that knows its scheduler
    /// statistics are on, so [`Self::reports_steps`] holds before the first stats-only step.
    pub fn note_reports_steps(&self) {
        self.inner.steps_reported.store(true, Ordering::Relaxed);
        self.inner.loads_moved();
    }

    /// Keep the KV-transfer samples the engines report from now on, for [`Self::take_kv_transfer`].
    pub fn keep_kv_transfer(&self) {
        self.inner.kv_transfer_wanted.store(true, Ordering::Relaxed);
    }

    /// Sum cached prompt tokens by source and buffer step-telemetry deltas from now on.
    pub fn keep_cache_hits(&self) {
        self.inner.cache_hits_wanted.store(true, Ordering::Relaxed);
    }

    /// Tell `signal` at every write that may move the figures a load reader
    /// reads here ([`Self::engine_load`], [`Self::output_silence`],
    /// [`Self::reports_steps`], [`Self::prefill_pending_tokens`]): a request
    /// handed to an engine, every batch routed, a request released, a sign of
    /// progress. A reader that pushes those figures (the servicer's load
    /// records) waits on it instead of polling them. The first signal handed
    /// over is the one told.
    pub fn signal_loads(&self, signal: LoadSignal) {
        let _ = self.inner.load_signal.set(signal);
    }

    /// Never moves [`Self::last_output_at`]: a health probe waits for the engine to speak on its
    /// wire.
    pub fn note_progress(&self) {
        let now = Instant::now();
        self.inner
            .last_progress_ms
            .store(self.inner.clock_ms().max(1), Ordering::Relaxed);
        let mut registry = self.inner.registry.lock();
        registry.output_seen(now);
        registry.work_resumes(now);
        drop(registry);
        self.inner.loads_moved();
    }

    /// Prompt tokens of the requests the engine has accepted that have produced no output yet: its
    /// prefill work in hand.
    pub fn prefill_pending_tokens(&self) -> u64 {
        self.inner.registry.lock().prefill_pending_tokens()
    }

    /// Use a fresh id per disaggregated prefill dispatch: a successful KV handoff can outlive its
    /// terminal output on the stream.
    pub async fn submit(&self, request: P::Request) -> Result<RequestStream<P>> {
        self.submit_with_aux(request, Vec::new()).await
    }

    /// The payload is frame 0, so the first aux frame is frame 1; the request's own encoding must
    /// not reference aux frames of its own.
    pub async fn submit_with_aux(
        &self,
        request: P::Request,
        extra_aux_frames: Vec<Bytes>,
    ) -> Result<RequestStream<P>> {
        self.submit_inner(request, extra_aux_frames, false).await
    }

    /// [`submit_with_aux`](Self::submit_with_aux) running `at_send` once the request's frame is
    /// queued for the input writer: a request refused here before that never runs it.
    pub async fn submit_with_aux_at_send(
        &self,
        request: P::Request,
        extra_aux_frames: Vec<Bytes>,
        at_send: AtSend<'_>,
    ) -> Result<RequestStream<P>> {
        self.submit_encoded(
            request,
            extra_aux_frames,
            SHARED,
            at_send,
            |req, layout, _| P::encode_add(req, layout),
        )
        .await
    }

    /// [`submit_with_aux_at_send`](Self::submit_with_aux_at_send) charging `prefill_tokens` for
    /// the selected engine (`None` uses [`EngineProtocol::prompt_tokens`]) to
    /// [`Self::prefill_pending_tokens`] and the silence-death prefill allowance.
    pub async fn submit_with_prefill_tokens(
        &self,
        request: P::Request,
        extra_aux_frames: Vec<Bytes>,
        prefill_tokens: impl FnOnce(&EngineId) -> Option<u64>,
        at_send: AtSend<'_>,
    ) -> Result<RequestStream<P>> {
        self.submit_encoded(
            request,
            extra_aux_frames,
            (false, prefill_tokens),
            at_send,
            |req, layout, _| P::encode_add(req, layout),
        )
        .await
    }

    async fn submit_inner(
        &self,
        request: P::Request,
        extra_aux_frames: Vec<Bytes>,
        owned_queue: bool,
    ) -> Result<RequestStream<P>> {
        let at_send = &mut || ();
        self.submit_encoded(
            request,
            extra_aux_frames,
            (owned_queue, |_| None),
            at_send,
            |req, layout, _| P::encode_add(req, layout),
        )
        .await
    }

    async fn submit_encoded(
        &self,
        mut request: P::Request,
        extra_aux_frames: Vec<Bytes>,
        (owned_queue, prefill_tokens): (bool, impl FnOnce(&EngineId) -> Option<u64>),
        at_send: AtSend<'_>,
        encode: impl FnOnce(&P::Request, &P::Layout, &ConnectedEngine) -> Result<(Vec<u8>, Vec<Bytes>)>,
    ) -> Result<RequestStream<P>> {
        P::validate(&request)?;
        let mut request_id = P::request_id(&request).to_string();
        // Register before selecting: registration rejects a duplicate id, and a reservation taken
        // before it could collide with the live request's slot and release it on rollback.
        let every_step = P::reported_every_step(&request);
        let (receiver, attempt, caller_id, position, inflight_seq) = {
            let mut registry = self.inner.registry.lock();
            // Late output can arrive even after the next Add reaches the engine.
            // Give the retry its own wire key, keeping the caller's id on the stream.
            let mut caller_id = None;
            let routing = self.inner.routing.lock();
            if routing.ranks.values().any(|r| r.pending_id(&request_id)) {
                let generation = registry.next_attempt;
                let salt = registry.requests.hasher().hash_one(generation);
                let wire = format!("smg-{salt:016x}-{generation}-{request_id}");
                if registry.requests.contains_key(&request_id)
                    || registry.retry_ids.contains_key(&request_id)
                    || routing
                        .ranks
                        .values()
                        .any(|r| r.pending_aborts.contains_key(&wire))
                {
                    return Err(Error::DuplicateRequestId { request_id });
                }
                let Some(id) = P::retry_id_mut(&mut request) else {
                    return Err(
                        if routing
                            .ranks
                            .values()
                            .any(|r| r.pending_aborts.contains_key(&request_id))
                        {
                            Error::CancellationPending { request_id }
                        } else {
                            Error::CancellationCapacity
                        },
                    );
                };
                id.clone_from(&wire);
                caller_id = Some(std::mem::replace(&mut request_id, wire));
            }
            drop(routing);
            let quiet = registry.reported_every_step() == 0;
            let receiver =
                registry.register(request_id.clone(), P::prompt_tokens(&request), every_step)?;
            if let Some(id) = &caller_id {
                if let Some(entry) = registry.requests.get_mut(&request_id) {
                    entry.id = FrameStr::from(id.as_str());
                }
                registry.retry_ids.insert(id.clone(), request_id.clone());
            }
            let attempt = registry.attempt_of(&request_id);
            if quiet && every_step {
                self.inner
                    .step_reports_since_ms
                    .store(self.inner.clock_ms(), Ordering::Relaxed);
            }
            // Reserve before releasing the registry lock so an abort can
            // never retire the registration before its slot exists.
            let (position, seq) = match self.inner.select_engine(
                P::data_parallel_rank(&request),
                &request_id,
                KvRetention {
                    on_finish: P::retains_kv_on_finish(&request),
                    on_abort: P::retains_kv_on_abort(&request),
                },
            ) {
                Ok(selected) => selected,
                Err(error) => {
                    registry.retire(&request_id);
                    return Err(error);
                }
            };
            if let Some(entry) = registry.requests.get_mut(&request_id) {
                entry.engine_position = Some(position);
            }
            (receiver, attempt, caller_id, position, seq)
        };

        let mut guard = SubmitGuard {
            inner: &self.inner,
            engine_id: self.inner.engines[position].engine_id.clone(),
            request_id,
            attempt,
            armed: true,
        };
        let prefill = prefill_tokens(&guard.engine_id);
        self.inner.loads_moved();
        let (payload, mut aux_frames) = match encode(
            &request,
            &self.inner.engine_layouts[position],
            &self.inner.engines[position],
        ) {
            Ok(encoded) => encoded,
            Err(error) => {
                guard.take_back(false);
                return Err(error);
            }
        };
        aux_frames.extend(extra_aux_frames);
        if let Err(error) = self
            .inner
            .send_add_to_engine(
                &guard.engine_id,
                (guard.request_id.clone(), inflight_seq, attempt),
                payload,
                aux_frames,
                owned_queue,
                at_send,
            )
            .await
        {
            // An unaccepted frame is still queued, so the abort queues behind it; a frame refused
            // at the bound or by the socket never reached the engine, so nothing is aborted.
            guard.take_back(!owned_queue && matches!(error, Error::EngineInputBlocked { .. }));
            return Err(error);
        }
        self.inner
            .registry
            .lock()
            .handed(&guard.request_id, attempt, prefill);
        self.inner.loads_moved();

        if !owned_queue {
            if let Err(error) = self.inner.wake_group().await {
                guard.take_back(true);
                return Err(error);
            }
        }

        let (engine_id, request_id) = guard.complete();
        Ok(RequestStream {
            request_id,
            caller_id,
            engine_id,
            attempt,
            receiver,
            abort_tx: self.inner.abort_tx.clone(),
            last_output_window: None,
            finished: false,
        })
    }

    /// Explicitly abort an in-flight request on its selected engine.
    pub async fn abort(&self, engine_id: &EngineId, request_id: &str) -> Result<()> {
        if let Some(done) =
            self.inner
                .cancel_request(engine_id, request_id, Cancellation::Explicit)?
        {
            self.inner.await_writes([done]).await?;
        }
        Ok(())
    }

    /// Wait until queued stream-drop aborts are handed to the input socket or the client stops.
    #[cfg(any(test, feature = "test-util"))]
    pub async fn flush_aborts(&self) {
        let mut closed = self.closed();
        let (tx, rx) = oneshot::channel();
        if self.inner.abort_tx.send(AbortWork::Flush(tx)).is_err() {
            return;
        }
        tokio::select! {
            _ = rx => {}
            _ = closed.wait_for(|&stopped| stopped) => {}
        }
    }

    #[cfg(any(test, feature = "test-util"))]
    pub async fn hold_input_credit(&self) -> Arc<dyn Send + Sync> {
        self.set_input_queue_limit(1, usize::MAX);
        self.inner.reserve_input(1).await
    }

    /// Send one engine a message under the protocol's add frame that the engine consumes itself:
    /// nothing answers it, and no stream or in-flight slot is taken.
    pub async fn notify(&self, engine_id: &EngineId, payload: Vec<u8>) -> Result<()> {
        self.inner
            .send_to_engine(engine_id, P::add_frame(), payload, Vec::new())
            .await
    }

    /// Send one engine a message it consumes itself under a request-type frame of the caller's
    /// choosing, with `aux_frames` after the payload; nothing answers it.
    pub async fn send_typed(
        &self,
        engine_id: &EngineId,
        request_type: Bytes,
        payload: Vec<u8>,
        aux_frames: Vec<Bytes>,
    ) -> Result<()> {
        self.send_typed_at_send(engine_id, request_type, payload, aux_frames, &mut || ())
            .await
    }

    /// [`send_typed`](Self::send_typed) running `at_send` once the frame is queued for the input
    /// writer: a frame refused here before that never runs it.
    pub async fn send_typed_at_send(
        &self,
        engine_id: &EngineId,
        request_type: Bytes,
        payload: Vec<u8>,
        aux_frames: Vec<Bytes>,
        at_send: AtSend<'_>,
    ) -> Result<()> {
        let bytes = aux_frames.iter().fold(payload.len(), |total, frame| {
            total.saturating_add(frame.len())
        });
        self.inner.admit_add(bytes)?;
        let done =
            self.inner
                .queue_write(engine_id, request_type, payload, aux_frames, Some(bytes))?;
        at_send();
        self.inner.await_writes([done]).await
    }
}

impl Client<TokenSpeedProtocol> {
    /// As [`Self::new`], storing load, KV-transfer and cache-hit reports (and waking
    /// [`Self::load_updates`]) only for `keys`; request cleanup still follows the engine index.
    pub fn with_load_keys(transport: ConnectedTransport, keys: HashSet<u32>) -> Self {
        Self::build(transport, Some(keys))
    }

    /// Submit a generation tagged with `session_id` as its cache owner.
    pub async fn submit_with_cache_session(
        &self,
        request: <TokenSpeedProtocol as EngineProtocol>::Request,
        session_id: &str,
    ) -> Result<TokenSpeedStream> {
        self.submit_with_cache_session_at_send(request, session_id, &mut || ())
            .await
    }

    /// [`submit_with_cache_session`](Self::submit_with_cache_session) running `at_send` once the
    /// request's frame is queued for the input writer.
    pub async fn submit_with_cache_session_at_send(
        &self,
        request: <TokenSpeedProtocol as EngineProtocol>::Request,
        session_id: &str,
        at_send: AtSend<'_>,
    ) -> Result<TokenSpeedStream> {
        self.submit_encoded(request, Vec::new(), SHARED, at_send, |req, _, engine| {
            if !TokenSpeedProtocol::supports_cache_session_id(&engine.ready_response) {
                return Err(Error::UnsupportedField {
                    context: "the connected TokenSpeed engine's declared request layout",
                    field: "cache_session_id",
                });
            }
            req.encode_for_session(session_id)
        })
        .await
    }

    /// Enqueue a control call before any subsequent submit, without waiting for the engine on the
    /// caller's path.
    pub fn queue_utility<'a>(
        &self,
        engine_id: &EngineId,
        method: &'a str,
        args: &[OpaqueValue],
        timeout: Duration,
    ) -> Result<impl std::future::Future<Output = Result<OpaqueValue>> + Send + use<'a>> {
        let (frame, payload, pending) = self.prepare_utility(method, args)?;
        self.inner
            .queue_frame(engine_id, frame, payload, Vec::new(), None, None)?;
        Ok(pending.reply(method, timeout))
    }
}

impl Client<SglangProtocol> {
    /// Only callers that retain the stream until safe termination may use this path; writer failure
    /// never manufactures native completion.
    pub async fn submit_owned(
        &self,
        request: <SglangProtocol as EngineProtocol>::Request,
    ) -> Result<RequestStream<SglangProtocol>> {
        self.submit_inner(request, Vec::new(), true).await
    }

    /// A successful enqueue is not a native release acknowledgement.
    pub fn abort_retaining_output(&self, engine_id: &EngineId, request_id: &str) -> Result<()> {
        self.inner
            .queue_abort(engine_id, request_id, AbortRecorded::None, None)
    }
}

impl<P: EngineProtocol> Drop for Client<P> {
    fn drop(&mut self) {
        for task in &self.tasks {
            task.abort();
        }
    }
}

impl<P: EngineProtocol> Client<P> {
    /// The engine still runs a call whose reply comes late; that reply is just dropped.
    pub async fn call_utility(
        &self,
        engine_id: &EngineId,
        method: &str,
        args: Vec<OpaqueValue>,
        timeout: Duration,
    ) -> Result<OpaqueValue> {
        let (frame, payload, pending) = self.prepare_utility(method, &args)?;
        self.inner
            .send_to_engine(engine_id, frame, payload, Vec::new())
            .await?;
        pending.reply(method, timeout).await
    }

    fn prepare_utility(
        &self,
        method: &str,
        args: &[OpaqueValue],
    ) -> Result<(Bytes, Vec<u8>, PendingUtilityCall<P>)> {
        let call_id = self.inner.next_call_id.fetch_add(1, Ordering::Relaxed);
        let Some((frame, payload)) = P::encode_utility(call_id, method, args)? else {
            return Err(Error::UtilityUnsupported {
                method: method.to_owned(),
            });
        };
        let receiver = self.inner.registry.lock().register_utility(call_id)?;
        let pending = PendingUtilityCall {
            inner: Arc::clone(&self.inner),
            call_id,
            receiver,
        };
        Ok((frame, payload, pending))
    }
}

struct PendingUtilityCall<P: EngineProtocol> {
    inner: Arc<ClientInner<P>>,
    call_id: i64,
    receiver: oneshot::Receiver<Result<OpaqueValue>>,
}

impl<P: EngineProtocol> PendingUtilityCall<P> {
    async fn reply(mut self, method: &str, timeout: Duration) -> Result<OpaqueValue> {
        match tokio::time::timeout(timeout, &mut self.receiver).await {
            Ok(Ok(outcome)) => outcome,
            Ok(Err(_closed)) => Err(Error::ClientClosed {
                message: "client closed while a utility call was pending".to_string(),
            }),
            Err(_elapsed) => Err(Error::UtilityTimeout {
                method: method.to_string(),
                timeout,
            }),
        }
    }
}

impl<P: EngineProtocol> Drop for PendingUtilityCall<P> {
    fn drop(&mut self) {
        self.inner
            .registry
            .lock()
            .utility_calls
            .remove(&self.call_id);
    }
}

const ENGINE_SEND_TIMEOUT: Duration = Duration::from_secs(10);

/// A hard engine death sends no `ENGINE_CORE_DEAD` sentinel, and a bound PULL socket never errors
/// when its PUSH peer vanishes.
pub const ENGINE_SILENCE_DEATH_TIMEOUT: Duration = Duration::from_secs(300);

fn deadline(at: Instant, after: Duration) -> Instant {
    at.checked_add(after).unwrap_or_else(far_future)
}

fn far_future() -> Instant {
    Instant::now() + Duration::from_secs(30 * 365 * 24 * 60 * 60)
}

/// The default prefill rate the silence watchdog allows the engine: a lower bound for a healthy
/// engine, not an estimate of its speed.
pub const ENGINE_PREFILL_TOKENS_PER_SEC: u64 = 2_000;

const DRAIN_REWAKES_PER_PROMPT: u8 = 3;
const SHARED: (bool, fn(&EngineId) -> Option<u64>) = (false, |_| None);

const ENGINE_INPUT_DEATH_TIMEOUT: Duration = ENGINE_SILENCE_DEATH_TIMEOUT;

const ENGINE_INPUT_RETAINED_BYTES: usize = 8usize.saturating_mul(1 << 30);

const ENGINE_INPUT_QUEUE_FRAMES: usize = 256;
const ENGINE_INPUT_QUEUE_BYTES: usize = 32 << 20;

const MAX_CONSECUTIVE_DECODE_ERRORS: u32 = 3;

struct Dispatcher<P: EngineProtocol> {
    inner: Arc<ClientInner<P>>,
    consecutive_decode_errors: u32,
    non_finite_kv: (Option<Instant>, u64),
}

enum Verdict {
    Keep(Instant),
    Dead,
}

impl<P: EngineProtocol> Dispatcher<P> {
    fn fix(
        (last, n): &mut (Option<Instant>, u64),
        i: u32,
        p: Option<ReceivedLoad>,
        t: Instant,
        mut load: EngineLoad,
    ) -> ReceivedLoad {
        let clamp = |v: f64| v.clamp(0.0, 1.0) + 0.0;
        let kv_fresh = load.kv_cache_usage.is_finite();
        let mut bad = !kv_fresh;
        let kv_measured_at = if kv_fresh {
            load.kv_cache_usage = clamp(load.kv_cache_usage);
            Some(t.into_std())
        } else if let Some(prev) = p.filter(|r| r.kv_measured_at.is_some()) {
            load.kv_cache_usage = prev.load.kv_cache_usage;
            prev.kv_measured_at
        } else {
            load.kv_cache_usage = 0.0;
            None
        };
        match load.active_kv_usage {
            Some(v) if v.is_finite() => load.active_kv_usage = Some(clamp(v)),
            Some(_) => (bad, load.active_kv_usage) = (true, p.and_then(|x| x.load.active_kv_usage)),
            None => {}
        }
        if bad {
            if last.is_none_or(|at| t.saturating_duration_since(at) >= Duration::from_secs(60)) {
                warn!(engine_index = i, suppressed = *n, "non-finite KV usage");
                (*last, *n) = (Some(t), 0);
            } else {
                *n = n.saturating_add(1);
            }
        }
        ReceivedLoad {
            load,
            received_at: t.into_std(),
            kv_measured_at,
            kv_fresh,
        }
    }

    fn arm_window(&self, now: Instant) -> Instant {
        self.inner.registry.lock().next_tick(now)
    }

    fn output_seen(&self, now: Instant) -> Instant {
        let mut registry = self.inner.registry.lock();
        registry.output_seen(now);
        registry.next_tick(now)
    }

    fn route_batch(&mut self, batch: EngineBatch<P::Output>, received_at: Instant) -> Instant {
        self.consecutive_decode_errors = 0;
        let inner = &self.inner;
        let control_only = (batch.utility.is_some() || batch.wave.is_some())
            && batch.outputs.is_empty()
            && batch.finished_request_ids.is_empty()
            && batch.load.is_none();
        inner.note_output(!control_only);
        // An empty batch is a stats-only step report only with a load tail; without one it is the
        // engine's bare liveness signal, an output but no step report.
        if batch.outputs.is_empty() && batch.finished_request_ids.is_empty() && batch.load.is_some()
        {
            inner.steps_reported.store(true, Ordering::Relaxed);
        }
        let has_step =
            batch.preemptions > 0 || batch.eager_step.is_some() || batch.kv_transfer.is_some();
        let cache_hits = batch
            .cache_hits
            .filter(|_| inner.cache_hits_wanted.load(Ordering::Relaxed));
        let raw_counts = batch.load.map(|load| {
            (
                load.num_running,
                load.num_waiting.saturating_add(load.num_skipped_waiting),
            )
        });
        let raw_zero_kv = batch.load.is_some_and(|l| l.kv_cache_usage == 0.0);
        // Only connected engines own entries in `routing.load`, `kv_transfer`, `cache_hits` and
        // `ranks`, keeping every per-rank map bounded by connected ranks.
        let engine_pos = inner
            .engines
            .iter()
            .position(|engine| engine.engine_id.engine_index() == Some(batch.engine_index));
        let held = engine_pos.is_some();
        let keys = inner.admitted_load_keys.as_ref();
        let admitted = keys.map_or(held, |k| k.contains(&batch.engine_index));
        if batch.load.is_some() || has_step || cache_hits.is_some() {
            if admitted {
                let mut routing = inner.routing.lock();
                if routing.closed {
                    drop(routing);
                    return inner.registry.lock().next_tick(Instant::now());
                }
                if let Some(load) = batch.load {
                    if let Some(rank) = routing.ranks.get_mut(&batch.engine_index) {
                        rank.idle_until = None;
                        if load.num_running > 0
                            || load.num_waiting > 0
                            || load.num_skipped_waiting > 0
                        {
                            rank.idle = Idle::Unknown;
                            rank.last_idle_report = None;
                        }
                    }
                    let (idx, prev) = (
                        batch.engine_index,
                        routing.load.get(&batch.engine_index).copied(),
                    );
                    let fixed = Self::fix(&mut self.non_finite_kv, idx, prev, received_at, load);
                    routing.load.insert(idx, fixed);
                }
                if has_step {
                    let at = received_at.into_std();
                    let mut step = StepTelemetry {
                        preemptions: batch.preemptions,
                        eager_steps: u64::from(batch.eager_step == Some(true)),
                        last_step_eager: batch.eager_step.map(|e| (e, at)),
                        ..StepTelemetry::default()
                    };
                    let kv = batch.kv_transfer.as_deref();
                    if inner.cache_hits_wanted.load(Ordering::Relaxed) {
                        let m = routing.step_metrics.entry(batch.engine_index).or_default();
                        if let Some(stats) = kv {
                            let cap = MAX_PENDING_TRANSFER_DURATIONS;
                            let d = stats.fold_into(&mut step, at, Some((&mut m.durations, cap)));
                            m.dropped_durations = m.dropped_durations.saturating_add(d);
                        }
                        m.telemetry.merge(step);
                    } else if let Some(stats) = kv {
                        stats.fold_into(&mut step, at, None);
                    }
                    let slot = routing
                        .step_telemetry
                        .entry(batch.engine_index)
                        .or_default();
                    slot.merge(step);
                }
                let kv_transfer = batch
                    .kv_transfer
                    .filter(|_| inner.kv_transfer_wanted.load(Ordering::Relaxed));
                if let Some(transfers) = kv_transfer {
                    routing
                        .kv_transfer
                        .entry(batch.engine_index)
                        .or_default()
                        .merge(*transfers);
                }
                if let Some(hits) = cache_hits {
                    routing
                        .cache_hits
                        .entry(batch.engine_index)
                        .or_default()
                        .merge(&hits);
                }
            } else {
                trace!(
                    engine_index = batch.engine_index,
                    "report for an unadmitted engine index; dropping"
                );
            }
        }
        if let Some(event) = batch.wave {
            inner.observe_wave(event, batch.engine_index);
        }
        let mut finished: HashMap<FrameStr, (bool, bool)> = batch
            .finished_request_ids
            .into_iter()
            .map(|id| (id, (false, false)))
            .collect();
        for output in &batch.outputs {
            if output.finished() {
                let normal = output.completed_normally();
                let finish = finished.entry(output.request_id_shared()).or_default();
                finish.0 |= normal;
                finish.1 |= normal && output.retains_kv_on_finish();
            }
        }
        let mut registry = inner.registry.lock();
        if registry.closed.is_some() {
            return registry.next_tick(Instant::now());
        }
        if let Some(reply) = batch.utility {
            registry.resolve_utility(reply);
        }
        let now = Instant::now();
        // Lock order matches `watchdog_verdict` (`registry` -> `routing`).
        inner.release_finished(
            BatchAccounting {
                engine_index: batch.engine_index,
                held,
                raw_counts,
                raw_zero_kv,
                received_at,
            },
            &registry,
            finished
                .iter()
                .map(|(id, &(normal, handoff))| (id.as_str(), normal, handoff)),
            batch
                .outputs
                .iter()
                .filter(|output| !output.finished())
                .map(|output| (output.request_id(), output.generated_tokens())),
        );
        for output in batch.outputs {
            registry.route(output, received_at);
        }
        registry.remove_queued(finished.keys().map(FrameStr::as_str), received_at);
        registry.work_resumes(now);
        let next = registry.next_tick(now);
        drop(registry);
        if let Some(pos) = engine_pos {
            inner.rank_output_gens[pos].fetch_add(1, Ordering::Release);
        }
        if admitted && raw_counts.is_some() {
            inner.load_changed.send_replace(());
        }
        inner.loads_moved();
        next
    }

    fn output_error(&mut self, error: Error) -> ControlFlow<()> {
        if matches!(error, Error::EngineCoreDead | Error::Transport(_)) {
            warn!(%error, "engine transport failed; failing all in-flight requests");
            self.fail_all(error);
            return ControlFlow::Break(());
        }
        self.consecutive_decode_errors += 1;
        if self.consecutive_decode_errors >= MAX_CONSECUTIVE_DECODE_ERRORS {
            warn!(
                error = %error.logged(),
                consecutive_decode_errors = self.consecutive_decode_errors,
                "engine output undecodable repeatedly; failing all in-flight requests"
            );
            self.fail_all(Error::Decode {
                target_type: "engine output",
                message: format!(
                    "{} consecutive output messages undecodable",
                    self.consecutive_decode_errors
                ),
            });
            return ControlFlow::Break(());
        }
        warn!(error = %error.logged(), "ignoring undecodable engine output");
        ControlFlow::Continue(())
    }

    fn forward_abort(&self, engine_id: EngineId, request_id: String, attempt: u64) {
        if let Err(error) = self.inner.cancel_request(
            &engine_id,
            &request_id,
            Cancellation::StreamDropped(attempt),
        ) {
            warn!(%error, %request_id, "failed to queue abort");
        }
    }

    fn watchdog_verdict(&self, now: Instant) -> Verdict {
        let mut registry = self.inner.registry.lock();
        let window = registry.silence_window;
        if registry.requests.is_empty() && registry.unanswered_before < window {
            return Verdict::Keep(now + window);
        }
        let unexplained = registry.unexplained_for(now);
        if unexplained < window {
            return Verdict::Keep(registry.next_tick(now));
        }
        warn!(
            prefill_pending_tokens = registry.prefill_pending_tokens(),
            "no engine output through {unexplained:?} of in-flight requests past \
             the prefill allowance for the prompt it was handed (the window: \
             {window:?}); treating engine as dead"
        );
        registry.fail_all(Arc::new(Error::EngineCoreDead));
        self.inner.close_routing();
        drop(registry);
        self.inner.loads_moved();
        self.inner.load_changed.send_replace(());
        Verdict::Dead
    }

    fn stream_ended(&self) {
        self.fail_all(Error::ClientClosed {
            message: "engine output stream ended".to_string(),
        });
    }

    fn fail_all(&self, error: Error) {
        self.inner.fail_in_flight(Arc::new(error));
    }
}

async fn run_dispatcher<P: EngineProtocol>(
    mut out_rx: mpsc::Receiver<(Instant, Result<EngineBatch<P::Output>>)>,
    mut abort_rx: mpsc::UnboundedReceiver<AbortWork>,
    inner: Arc<ClientInner<P>>,
) {
    // Positive-liveness watchdog: only output from the engine, or a sign of
    // its progress a caller reported from outside the wire
    // (`Client::note_progress`), resets it. The aborts this loop also
    // handles are the client's own
    // events and say nothing about the engine; a steady trickle of them (a
    // gateway retrying into a stalled engine) must not keep a silent engine
    // alive.
    let (window, busy_started) = {
        let registry = inner.registry.lock();
        (registry.silence_window, registry.busy_started.clone())
    };
    let watchdog = tokio::time::sleep_until(Instant::now() + window);
    tokio::pin!(watchdog);
    let mut dispatcher = Dispatcher {
        inner,
        consecutive_decode_errors: 0,
        non_finite_kv: (None, 0),
    };
    loop {
        tokio::select! {
            () = busy_started.notified() => {
                let next = dispatcher.arm_window(Instant::now());
                watchdog.as_mut().reset(next);
            }
            output = out_rx.recv() => {
                let Some((received_at, output)) = output else { break };
                let next = dispatcher.output_seen(Instant::now());
                watchdog.as_mut().reset(next);
                match output {
                    Ok(batch) => {
                        let next = dispatcher.route_batch(batch, received_at);
                        watchdog.as_mut().reset(next);
                    }
                    Err(error) => match dispatcher.output_error(error) {
                        ControlFlow::Continue(()) => {}
                        ControlFlow::Break(()) => return,
                    },
                }
            }
            abort = abort_rx.recv() => {
                if let Some(work) = abort {
                    match work {
                        AbortWork::Abort(engine_id, request_id, attempt) => {
                            dispatcher.forward_abort(engine_id, request_id, attempt);
                        }
                        #[cfg(any(test, feature = "test-util"))]
                        AbortWork::Flush(tx) => {
                            let _ = dispatcher.inner.input_tx.send(InputWork::Flush(tx));
                        }
                    }
                }
            }
            () = &mut watchdog => {
                match dispatcher.watchdog_verdict(Instant::now()) {
                    Verdict::Keep(next) => watchdog.as_mut().reset(next),
                    Verdict::Dead => return,
                }
            }
        }
    }
    dispatcher.stream_ended();
}

async fn run_input_writer<P: EngineProtocol>(
    mut input_send: RouterSendHalf,
    mut frames: mpsc::UnboundedReceiver<InputWork>,
    inner: Arc<ClientInner<P>>,
) {
    while let Some(work) = frames.recv().await {
        #[cfg(any(test, feature = "test-util"))]
        let frame = match work {
            InputWork::Frame(frame) => frame,
            InputWork::Flush(tx) => {
                let _ = tx.send(());
                continue;
            }
        };
        #[cfg(not(any(test, feature = "test-util")))]
        let InputWork::Frame(frame) = work;
        if let Some(bytes) = frame.counted {
            inner.waiting_adds.fetch_sub(1, Ordering::AcqRel);
            inner.waiting_add_bytes.fetch_sub(bytes, Ordering::AcqRel);
            inner.waiting_since.lock().pop_front();
        }
        let death_timeout = *inner.input_death_timeout.lock();
        *inner.writing_since.lock() = Some(Instant::now());
        let write = async {
            let bytes = frame.retained.bytes;
            let credit = inner.reserve_input(bytes).await;
            if let Some(InputAck::Add {
                ref request_id,
                seq,
                attempt,
            }) = frame.ack
            {
                inner.mark_admitted(&frame.engine_id, request_id, seq, attempt);
            }
            send_message(
                &mut input_send,
                &frame.engine_id,
                credit.wrap(frame.request_type),
                credit.wrap(frame.payload),
                frame
                    .aux_frames
                    .into_iter()
                    .map(|bytes| credit.wrap(bytes))
                    .collect(),
            )
            .await?;
            Ok::<Instant, Error>(Instant::now())
        };
        let result = tokio::time::timeout(death_timeout, write).await;
        drop(frame.retained);
        *inner.writing_since.lock() = None;
        let result = match result {
            Ok(result) => result,
            Err(_elapsed) => {
                warn!(
                    timeout = ?death_timeout,
                    "local zeromq admission stalled for the whole death window; \
                     treating engine as dead"
                );
                inner.fail_in_flight(Arc::new(Error::EngineCoreDead));
                if let Some(done) = frame.done {
                    let _ = done.send(Err(Error::EngineCoreDead));
                }
                return;
            }
        };
        if let Ok(admitted_at) = result {
            if let Some(InputAck::Abort {
                request_id,
                recorded,
            }) = frame.ack
            {
                inner.mark_abort_admitted(&frame.engine_id, &request_id, recorded, admitted_at);
            }
        }
        let result = result.map(|_| ());
        let send_timeout = *inner.send_timeout.lock();
        let still_behind = inner
            .waiting_since
            .lock()
            .front()
            .is_some_and(|since| since.elapsed() >= send_timeout);
        if result.is_ok() && !still_behind {
            let refused = inner.refused.swap(0, Ordering::AcqRel);
            if refused > 0 {
                warn!(
                    refused,
                    "zeromq accepted a frame locally again; requests were refused while admission was \
                     blocked and the queue at the bound"
                );
            }
        }
        match frame.done {
            Some(done) => {
                if let Err(Err(error)) = done.send(result) {
                    warn!(%error, "engine input write failed after its caller stopped waiting");
                }
            }
            None => {
                if let Err(error) = result {
                    warn!(%error, "failed to write an owned request or queued control");
                    if matches!(error, Error::EngineCoreDead | Error::Transport(_)) {
                        inner.fail_in_flight(Arc::new(error));
                        return;
                    }
                }
            }
        }
    }
}

struct SubmitGuard<'a, P: EngineProtocol> {
    inner: &'a ClientInner<P>,
    engine_id: EngineId,
    request_id: String,
    attempt: u64,
    armed: bool,
}

impl<P: EngineProtocol> SubmitGuard<'_, P> {
    fn take_back(&mut self, abort: bool) {
        self.armed = false;
        if let Err(error) = self.inner.cancel_request(
            &self.engine_id,
            &self.request_id,
            Cancellation::Rollback {
                attempt: self.attempt,
                abort,
            },
        ) {
            warn!(%error, request_id = %self.request_id, "failed to queue rollback abort");
        }
    }

    fn complete(mut self) -> (EngineId, String) {
        self.armed = false;
        (self.engine_id.clone(), std::mem::take(&mut self.request_id))
    }
}

impl<P: EngineProtocol> Drop for SubmitGuard<'_, P> {
    fn drop(&mut self) {
        if self.armed {
            self.take_back(true);
        }
    }
}

/// Stream of outputs for one submitted request.
pub struct RequestStream<P: EngineProtocol> {
    request_id: String,
    caller_id: Option<String>,
    engine_id: EngineId,
    attempt: u64,
    receiver: OutputReceiver<P::Output>,
    abort_tx: mpsc::UnboundedSender<AbortWork>,
    last_output_window: Option<(Instant, Instant)>,
    finished: bool,
}

impl<P: EngineProtocol> RequestStream<P> {
    /// The id the caller submitted this request under, which may differ from the id on the wire.
    pub fn request_id(&self) -> &str {
        self.caller_id.as_deref().unwrap_or(&self.request_id)
    }

    /// The data-parallel rank the request went to (the engine's index, see
    /// [`EngineId::engine_index`]); `None` for an engine whose identity names no index.
    pub fn engine_index(&self) -> Option<u32> {
        self.engine_id.engine_index()
    }

    /// The ZMQ identity of the engine serving this request.
    pub fn engine_id(&self) -> &EngineId {
        &self.engine_id
    }

    /// `(admitted_at, received_at)` captured on the input writer and PULL socket for the last output.
    pub fn output_window(&self) -> Option<(Instant, Instant)> {
        self.last_output_window
    }
}

impl<P: EngineProtocol> Stream for RequestStream<P> {
    type Item = Result<P::Output>;

    fn poll_next(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Self::Item>> {
        use std::task::Poll;
        if self.finished {
            return Poll::Ready(None);
        }
        match self.receiver.poll_recv(cx) {
            Poll::Ready(Some(Ok((output, admitted_at, received_at)))) => {
                self.last_output_window = Some((admitted_at, received_at));
                if output.finished() {
                    self.finished = true;
                }
                Poll::Ready(Some(Ok(output)))
            }
            Poll::Ready(Some(Err(error))) => {
                self.finished = true;
                Poll::Ready(Some(Err(error)))
            }
            // A clean end here is indistinguishable from a completed generation, so a dropped
            // sender is surfaced as an error.
            Poll::Ready(None) => {
                self.finished = true;
                Poll::Ready(Some(Err(Error::RequestStreamClosed {
                    request_id: self.request_id().to_owned(),
                })))
            }
            Poll::Pending => Poll::Pending,
        }
    }
}

impl<P: EngineProtocol> Drop for RequestStream<P> {
    fn drop(&mut self) {
        if !self.finished {
            self.receiver.close();
            let _ = self.abort_tx.send(AbortWork::Abort(
                self.engine_id.clone(),
                self.request_id.clone(),
                self.attempt,
            ));
        }
    }
}

#[cfg(test)]
mod tests;
