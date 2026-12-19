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
        EngineLoad, EngineOutput, EngineProtocol, UtilityReply, WaveEvent,
    },
    transport::{
        run_output_loop_stamped, send_message, ConnectedEngine, ConnectedTransport, EngineId,
    },
};

/// The vLLM EngineCore connector (the original engine surface).
pub type EngineCoreClient = Client<VllmProtocol>;
/// The per-request output stream for the vLLM EngineCore connector.
pub type EngineCoreStream = RequestStream<VllmProtocol>;
/// The TokenSpeed connector.
pub type TokenSpeedClient = Client<TokenSpeedProtocol>;
/// The per-request output stream for the TokenSpeed connector.
pub type TokenSpeedStream = RequestStream<TokenSpeedProtocol>;
/// The SGLang connector.
pub type SglangClient = Client<SglangProtocol>;
/// The per-request output stream for the SGLang connector.
pub type SglangStream = RequestStream<SglangProtocol>;
/// The TensorRT-LLM connector.
pub type TrtllmClient = Client<TrtllmProtocol>;
/// The per-request output stream for the TensorRT-LLM connector.
pub type TrtllmStream = RequestStream<TrtllmProtocol>;

/// Run for a submit's caller once the request's frame is queued for the input
/// writer, past every refusal of the client: a refused request never runs it.
pub type AtSend<'a> = &'a mut (dyn FnMut() + Send);

/// Per-request output channels are unbounded on purpose. The dispatcher fans
/// one engine tick out to every request in it while holding the registry lock,
/// so a bounded channel would let one slow consumer stall delivery for every
/// other request on the transport — and backpressuring further, into the
/// output PULL socket, would wedge the engine itself. Unboundedness is not
/// unbounded memory: a request's queue is capped by its own generation
/// (`max_tokens` outputs), each output in it carries its request's own id
/// rather than a view of the step frame it was decoded from
/// ([`EngineOutput::own_request_id`]), a dropped stream auto-aborts it on the
/// engine, and the buffer is freed with the stream.
type OutputSender<O> = mpsc::UnboundedSender<Result<O>>;
type OutputReceiver<O> = mpsc::UnboundedReceiver<Result<O>>;

/// Routes engine outputs to per-request streams and utility replies to their
/// callers, and tracks what is in flight. Requests are keyed by `request_id`,
/// utility calls by the call id this client issued; closing fails both.
struct RequestRegistry<O> {
    closed: Option<Arc<Error>>,
    next_attempt: u64,
    /// Only guards still registered at dispatcher failure may roll back a queued Add.
    drained_attempts: HashSet<u64>,
    requests: HashMap<String, InFlight<O>>,
    /// Caller id to wire id, only for live retries of a cancelled request.
    retry_ids: HashMap<String, String>,
    utility_calls: HashMap<i64, UtilitySender>,
    /// When `requests` last went from empty to non-empty, while it is
    /// non-empty: the start of the busy period the engine is in.
    in_flight_since: Option<Instant>,
    /// When `requests` last went from non-empty to empty, while it is empty.
    idle_since: Option<Instant>,
    /// The in-flight time of the busy periods that ended since the engine's
    /// last output; with the current one, the engine's unanswered work (see
    /// [`Self::unexplained_for`]).
    unanswered_before: Duration,
    /// The silence watchdog's window ([`ENGINE_SILENCE_DEATH_TIMEOUT`] unless
    /// [`Client::set_silence_death_timeout`] changed it): how long the engine
    /// may be silent past its prefill work in hand ([`Self::work_end`])
    /// before it is dead, and the idle spell after which the count starts
    /// over.
    silence_window: Duration,
    /// The prefill rate the watchdog allows the engine for the prompt tokens
    /// it is handed ([`ENGINE_PREFILL_TOKENS_PER_SEC`] unless
    /// [`Client::set_prefill_tokens_per_sec`] changed it); zero allows
    /// nothing.
    prefill_tokens_per_sec: u64,
    /// When the engine's prefill work in hand is due to be done at the
    /// allowed rate: each prompt handed to the engine queues its allowance
    /// behind the work before it once its frame is accepted
    /// ([`Self::handed`]; an add that fails or is refused before that queues
    /// none), an output restarts the figure from the prompt still pending
    /// then, and a prompt withdrawn before its first output leaves its
    /// allowance in place until it passes (the engine may be mid-way through
    /// it, and nothing on a token-batch wire says otherwise). Silence before
    /// this instant is explained; only the in-flight time past it counts
    /// toward the window (see [`Self::unexplained_for`]).
    work_end: Instant,
    /// Signalled when `requests` goes from empty to non-empty: the dispatcher
    /// re-arms the silence watchdog for the remainder of the window the
    /// engine's unexplained silence has left, not a whole one.
    busy_started: Arc<Notify>,
    /// Prompt tokens of the requests handed to the engine that have produced
    /// no output yet: the engine's prefill work in hand, as the servicer
    /// reports it and as the silence watchdog allows for it. A prompt counts
    /// from the moment its frame is accepted ([`Self::handed`]); one whose
    /// add failed or was refused before that never did.
    prefill_pending: u64,
    /// Registered requests the engine reports on every step it decodes: the
    /// silence [`Client::output_silence`] counts is theirs. A request the
    /// engine reports at intervals is quiet while healthy and counts none.
    every_step: usize,
}

/// Progress recorded during the existing stream lookup and copied on cancellation.
#[derive(Clone, Copy, Default)]
struct RequestProgress {
    started: bool,
    generated: bool,
}

/// One registered request: its output stream, whether the engine reports it
/// on every step ([`EngineProtocol::reported_every_step`]), whether the
/// engine has accepted its add frame ([`RequestRegistry::handed`]) and, until
/// its first output, the prompt the engine still has to prefill for it.
struct InFlight<O> {
    sender: OutputSender<O>,
    /// Monotonic registration attempt id fencing stale dropped-stream aborts
    /// from retiring or aborting a newer same-id submission.
    attempt: u64,
    /// The request's own id, copied once at registration and shared by
    /// every output it is handed at dispatch in place of the step frame's
    /// view (the first hand-over adds the shared header; a terminal output
    /// takes the id itself).
    id: FrameStr,
    prompt_tokens: u64,
    /// Only batches received since this Add reached the writer can belong to it.
    admitted_at: Option<Instant>,
    engine_position: Option<usize>,
    enqueued: bool,
    handed: bool,
    progress: RequestProgress,
    /// How many times a lockstep group that drained while this prompt was
    /// still unanswered was woken again on its behalf
    /// ([`RequestRegistry::take_rewake`]): [`DRAIN_REWAKES_PER_PROMPT`] at
    /// most, so a holder whose add is late through more than one wave is
    /// still served and a prompt the holder never schedules ends by the
    /// silence watchdog instead of cycling waves.
    rewakes: u8,
    every_step: bool,
}

/// Completes one utility call with its value, or the error that ended it.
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
    /// Keep pre-enqueue shutdown distinct from a stream lost after admission.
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

    /// Register a new request of `prompt_tokens`, reported by the engine on
    /// every step or at intervals (`every_step`), returning the receiver for
    /// its output stream. The busy period and the every-step count start
    /// here; the prompt joins the prefill work in hand when the engine
    /// accepts its frame ([`Self::handed`]).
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
            // A busy period begins. After a whole window idle, the ones before
            // it say nothing about the engine now: the count starts over.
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
        // The request's own copy of its id, outside any frame: every output
        // it is handed shares it in place of the step frame's view.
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

    /// The engine accepted the request's add frame: its prompt is prefill
    /// work in hand from now, counted as pending and queued behind the work
    /// before it at the allowed rate. Nothing for a request already answered
    /// (its first output overtook the hand-over), already gone, or handed
    /// before; a registered prompt whose add fails or is refused before this
    /// point (no engine for its rank, a frame refused at a blocked input's
    /// bound) retires with nothing to take out of the bound.
    fn handed(&mut self, request_id: &str, attempt: u64) {
        let Some(entry) = self.requests.get_mut(request_id) else {
            return;
        };
        if entry.attempt != attempt || entry.handed {
            return;
        }
        entry.handed = true;
        if entry.progress.started {
            return;
        }
        let prompt_tokens = entry.prompt_tokens;
        self.prefill_pending = self.prefill_pending.saturating_add(prompt_tokens);
        // The prompt's prefill queues behind the work in hand.
        let allowance = self.prefill_allowance(prompt_tokens);
        self.work_end = deadline(self.work_end.max(Instant::now()), allowance);
    }

    /// The request's prompt is prefilled (its first output came, or it is
    /// gone before one): it no longer counts as pending prefill, if it did
    /// (a prompt the engine was never handed did not).
    fn prefilled(&mut self, entry: &mut InFlight<O>) {
        if !entry.progress.started {
            entry.progress.started = true;
            if entry.handed {
                self.prefill_pending = self.prefill_pending.saturating_sub(entry.prompt_tokens);
            }
        }
    }

    /// Drop a request's entry, settling its pending prefill and its place in
    /// the silence count. A request gone before its first output (aborted,
    /// its stream dropped) leaves its prefill allowance in the work in hand
    /// until it passes: the engine may be mid-way through it, and a client
    /// that gives up on a long prompt mid-prefill must not turn the
    /// allowance it had into a verdict; one the engine was never handed (its
    /// add failed or was refused) queued none. The last one ends the busy
    /// period, whose in-flight time past the work in hand counts as
    /// unexplained until the engine's next output.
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

    /// The engine answered (an output of any kind, or a sign of progress
    /// noted outside its output wire): nothing in flight is unanswered any
    /// more, and the busy period, if one is on, counts from `now`. The work
    /// in hand is read again once the batch is routed, or at once for a note
    /// ([`Self::work_resumes`]).
    fn output_seen(&mut self, now: Instant) {
        self.unanswered_before = Duration::ZERO;
        if self.in_flight_since.is_some() {
            self.in_flight_since = Some(now);
        }
    }

    /// The engine's prefill work in hand after an output, from `now`: the
    /// allowance for the prompt still pending prefill once the batch that
    /// came is routed (a prompt whose first token it carried is done; one
    /// that got nothing yet may be next). Read after the routing, so the
    /// figure is the pending set the batch left.
    fn work_resumes(&mut self, now: Instant) {
        self.work_end = deadline(now, self.prefill_allowance(self.prefill_pending));
    }

    /// How long the engine has had requests in flight, past its prefill work
    /// in hand, since its last output: the busy period it is in from the
    /// later of its start and the work's end, and the ones that ended since
    /// (their time past the work in hand then), unless a whole window idle
    /// separated them from it. The silence watchdog's measure of the
    /// engine's silence: a request registered just before the watchdog's
    /// tick has a whole window to answer past its prefill, while a core that
    /// reads every request and answers none is given up on even when every
    /// request is abandoned before the window.
    fn unexplained_for(&self, now: Instant) -> Duration {
        self.unanswered_before
            + self.in_flight_since.map_or(Duration::ZERO, |since| {
                now.saturating_duration_since(since.max(self.work_end))
            })
    }

    /// Deliver one output to its request stream; drop the entry when terminal.
    ///
    /// The lookup key stays borrowed from the output, so the hot path — a
    /// non-terminal token batch — never allocates one and performs a single
    /// map lookup, including the admission timestamp check.
    fn route(&mut self, mut output: O, received_at: Instant) {
        if output.finished() {
            if !self.is_queued_for_engine(output.request_id(), received_at) {
                trace!(
                    request_id = output.request_id(),
                    "terminal output for unknown/unadmitted request; dropping"
                );
                return;
            }
            // Terminal: retire the entry before handing the output over, while
            // its request id is still borrowable.
            if let Some(entry) = self.retire(output.request_id()) {
                // The entry is owned here: its id moves, nothing is cloned.
                output.own_request_id(entry.id);
                let _ = entry.sender.send(Ok(output));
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
            // The first output: the prompt is prefilled (one that overtook the
            // hand-over was never counted).
            entry.progress.started = true;
            if entry.handed {
                self.prefill_pending = self.prefill_pending.saturating_sub(entry.prompt_tokens);
            }
        }
        entry.progress.generated |= output.generated_tokens();
        // The queued output keeps the request's id, not the step frame.
        output.own_request_id(entry.id.clone());
        // Keep the entry registered if the stream was dropped: `RequestStream::drop`
        // has already queued `forward_abort`, which retires the registration and
        // releases the rank's in-flight slot atomically so a same-ID retry cannot
        // register in the gap and suppress that abort.
        let _ = entry.sender.send(Ok(output));
    }

    /// Attempt id of the currently registered request, if any.
    fn attempt_of(&self, request_id: &str) -> u64 {
        self.requests
            .get(request_id)
            .map_or(0, |entry| entry.attempt)
    }

    /// Mark a registered request as admitted to the input writer so engine
    /// outputs for its id can now be routed to it.
    fn mark_queued(&mut self, request_id: &str, attempt: u64, at: Instant) {
        if let Some(entry) = self.requests.get_mut(request_id) {
            if entry.attempt == attempt {
                entry.admitted_at = Some(at);
            }
        }
    }

    /// Whether `request_id` is registered and has already been admitted by the
    /// input writer (false for unknown ids and for unadmitted same-id retries).
    fn is_queued_for_engine(&self, request_id: &str, received_at: Instant) -> bool {
        self.requests
            .get(request_id)
            .is_some_and(|entry| entry.admitted_at.is_some_and(|at| at <= received_at))
    }

    /// Remove finished/aborted request ids reported out-of-band by the engine,
    /// skipping any unadmitted same-id retry whose Add frame has not been
    /// admitted by the input writer yet.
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

    /// Prompt tokens of the in-flight requests without a first output yet.
    fn prefill_pending_tokens(&self) -> u64 {
        self.prefill_pending
    }

    /// Whether a prompt the engine was handed is still unanswered with a
    /// drain re-wake left to spend: a request whose add frame the engine
    /// accepted, whose first output has not come, and on whose behalf fewer
    /// than [`DRAIN_REWAKES_PER_PROMPT`] wakes went out after a drain. Every
    /// such prompt spends one here, so one wake covers them all and a prompt
    /// never answered buys that many re-wakes and no more.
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

    /// How long the engine may take to prefill `tokens` at the allowed rate
    /// (`prefill_tokens_per_sec`); zero when nothing is allowed.
    fn prefill_allowance(&self, tokens: u64) -> Duration {
        if self.prefill_tokens_per_sec == 0 || tokens == 0 {
            return Duration::ZERO;
        }
        let millis = u128::from(tokens) * 1_000 / u128::from(self.prefill_tokens_per_sec);
        Duration::from_millis(u64::try_from(millis).unwrap_or(u64::MAX))
    }

    /// When the silence watchdog checks next: when the unexplained silence
    /// reaches the window, counted from the latest of now, the busy period's
    /// start and the end of the prefill work in hand, and within a window at
    /// most, so the figures are re-read at least once a window.
    fn next_tick(&self, now: Instant) -> Instant {
        let left = self
            .silence_window
            .saturating_sub(self.unexplained_for(now));
        let from = self
            .in_flight_since
            .map_or(now, |since| now.max(since).max(self.work_end));
        deadline(from, left).min(deadline(now, self.silence_window))
    }

    /// In-flight requests the engine reports on every step it decodes.
    fn reported_every_step(&self) -> usize {
        self.every_step
    }

    /// Register a utility call, returning the receiver its reply resolves.
    fn register_utility(&mut self, call_id: i64) -> Result<oneshot::Receiver<Result<OpaqueValue>>> {
        self.ensure_open()?;
        let (sender, receiver) = oneshot::channel();
        self.utility_calls.insert(call_id, sender);
        Ok(receiver)
    }

    /// Complete the call waiting on `reply.call_id`. A reply nobody waits for
    /// (a timed-out call, or one of vLLM's unprompted negative-id notices) is
    /// dropped.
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

    /// Fail every in-flight request and pending utility call with a shared
    /// error and close the registry.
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

/// Transfer blocks can outlive a successful prefill or a cancelled receive.
#[derive(Clone, Copy)]
struct KvRetention {
    on_finish: bool,
    on_abort: bool,
}

/// One in-flight request tracked per rank inside `RankAccounting`.
#[derive(Clone, Copy)]
struct InflightRequest {
    retention: KvRetention,
    admitted_at: Option<Instant>,
    /// Per-rank sequence stamped at selection (before `send_add_to_engine`),
    /// strictly greater than `abort_seq` for any abort queued earlier.
    seq: u64,
}

/// One locally aborted request awaiting engine acknowledgement or reconciliation.
#[derive(Clone, Copy)]
struct PendingAbort {
    /// Monotonic per-rank cancellation generation identifying this specific
    /// abort so an older writer acknowledgement cannot stamp a newer
    /// cancellation of the same id.
    abort_gen: u64,
    /// Sequence of the Add, distinct from the later Abort's enqueue.
    add_seq: u64,
    /// An output for this Add precedes any subsequent snapshot on the same FIFO.
    observed: bool,
    /// A cancelled receive can still own blocks until it generates tokens.
    receiving: bool,
    /// Exact sender information takes precedence over a filter collision.
    on_finish: bool,
    /// Per-rank sequence stamped once the abort frame is queued to the FIFO
    /// input writer (`u64::MAX` while the abort frame is still being enqueued).
    abort_seq: u64,
    /// Instant of the abort (or latest nonterminal output observed for it).
    aborted_at: Instant,
    /// Instant captured right after `send_message` hands the abort frame to
    /// zeromq (`None` while queued behind a blocked writer); required before a
    /// stats-only `(0, 0)` snapshot can reconcile the abort.
    admitted_at: Option<Instant>,
}

/// Only explicit cancels name a caller id. Internal events own a particular
/// wire attempt and must not retire a later use of the same id.
enum Cancellation {
    Explicit,
    StreamDropped(u64),
    Rollback { attempt: u64, abort: bool },
}

/// Where a local cancellation recorded its pending-abort state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AbortRecorded {
    /// Request was no longer in flight (e.g. already finished).
    None,
    /// Recorded under `request_id` in `RankAccounting::pending_aborts` with
    /// this cancellation generation.
    Tracked(u64),
    /// Collapsed into `RankAccounting::pending_aborts_overflow` for this
    /// overflow epoch and cancellation generation.
    Overflow { epoch: u64, abort_gen: u64 },
}

/// Per-batch signals passed from `Dispatcher::route_batch` to `ClientInner::release_finished`.
struct BatchAccounting {
    engine_index: u32,
    held: bool,
    raw_counts: Option<(u64, u64)>,
    received_at: Instant,
}

/// Bounded membership for wire ids that may still be in use. A match
/// protects against reuse but cannot acknowledge an engine completion.
#[derive(Default)]
struct IdFilter {
    hash: RandomState,
    words: Vec<u64>,
}

impl IdFilter {
    // Four 16-bit positions in an 8 KiB filter allocated on first use.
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

/// A reservation can delay publishing an idle report until the Add is
/// either admitted (discard the report) or withdrawn (publish it).
#[derive(Default, Clone, Copy, PartialEq, Eq)]
enum Idle {
    #[default]
    Unknown,
    AwaitingReservation,
    Confirmed,
}

/// Per-rank in-flight, abort, and idle-KV accounting inside `RoutingState`.
#[derive(Default)]
struct RankAccounting {
    /// Monotonic per-rank counter ordering request selections and queued aborts.
    seq: u64,
    /// Monotonic per-rank cancellation generation assigned to each `PendingAbort`.
    next_abort_gen: u64,
    /// Monotonic per-rank overflow epoch incremented each time
    /// `pending_aborts_overflow` clears, scoping overflow acks.
    overflow_epoch: u64,
    /// Highest Add proven by a nonterminal output on this rank's FIFO.
    highest_observed_seq: u64,
    /// Highest finished submission sequence. Retries have distinct wire ids
    /// while a cancellation is pending, including during overflow.
    highest_finished_seq: u64,
    /// Live in-flight requests keyed by id so racing retirements (explicit
    /// abort, dropped stream, engine terminal output, finished-id report) are
    /// idempotent.
    inflight: HashMap<String, InflightRequest>,
    /// Locally aborted request ids awaiting explicit engine finish ack (DP>1)
    /// or reconciliation on an authoritative idle snapshot (vLLM DP=1, SGLang).
    /// Bounded by `MAX_PENDING_ABORTS_PER_RANK`; overflow records the latest
    /// abort metadata in `pending_aborts_overflow`.
    pending_aborts: HashMap<String, PendingAbort>,
    pending_aborts_overflow: Option<PendingAbort>,
    /// Queue overflow resets independently of outstanding transfer leases.
    overflow_ids: IdFilter,
    lease_ids: IdFilter,
    /// Prefill markers beyond the exact map survive stats-only reconciliation
    /// until a later completion proves their aborts were processed.
    overflow_prefills: IdFilter,
    last_prefill_abort: u64,
    /// Number of overflowed local aborts whose abort frame has not yet been
    /// queued to the input writer; `pending_aborts_overflow.abort_seq` stays
    /// `u64::MAX` until this reaches zero.
    overflow_unqueued: usize,
    /// Number of overflowed local aborts whose abort frame has not yet been
    /// admitted to zeromq by the input writer; `pending_aborts_overflow.admitted_at`
    /// stays `None` until this reaches zero.
    overflow_unadmitted: usize,
    /// Locally cancelled transfer-backed request ids mapped to their abort
    /// metadata (bounded by `MAX_PENDING_ABORTS_PER_RANK`) so a racing normal
    /// terminal output still marks `kv_pinned_by_transfer`. Additional
    /// markers go to `overflow_prefills`.
    transfer_backed_aborts: HashMap<String, PendingAbort>,
    /// Whether a completed prefill or cancelled receive may still pin KV blocks.
    /// Preserves measured `kv_cache_usage` while idle until the engine reports
    /// `kv_cache_usage == 0.0` or resets.
    kv_pinned_by_transfer: bool,
    idle: Idle,
    /// Receipt instant and zero-KV flag of the last clean `(0, 0)` report while
    /// no handed work remained; re-checked if the input writer publishes
    /// `admitted_at` after the engine's idle reply arrived.
    last_idle_report: Option<(Instant, bool)>,
}

impl RankAccounting {
    /// Advance and return the monotonic per-rank event sequence.
    fn next_seq(&mut self) -> u64 {
        self.seq = self.seq.saturating_add(1);
        self.seq
    }

    /// Reserve an unhanded in-flight slot for `request_id` with its own
    /// transfer-retention policy (kept separate from unresolved cancellation
    /// metadata in `transfer_backed_aborts`), returning its reservation `seq`.
    fn reserve(&mut self, request_id: &str, retention: KvRetention) -> u64 {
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

    /// Record a locally cancelled request id in bounded abort maps with
    /// `abort_seq = u64::MAX` until its abort frame is queued to the input writer.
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
        // While a live Add is running it blocks reconciliation. Only need its
        // sequence here if it leaves the in-flight set without a terminal.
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
            // A reconciled prefill's marker does not belong to this new Add.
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

    /// Stamp `abort_seq` once the abort frame for `request_id` is queued to the
    /// FIFO input writer, establishing happens-before against later selections.
    /// `queued_at` is captured before enqueuing to `input_tx` so it never
    /// postdates the writer's `admitted_at` or an engine reply.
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

    /// Stamp `admitted_at` once the input writer hands the abort frame to
    /// zeromq so stats-only `(0, 0)` snapshots cannot reconcile an abort that is
    /// still queued behind a blocked writer.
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

    /// Reconcile pending aborts against an authoritative idle snapshot
    /// (`handed_empty && !live_aborted && counts_idle`).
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
            // Only a normal terminal can establish a prefill pin. A receive
            // can still hold blocks without a terminal.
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
        // Retain unresolved transfer-backed abort markers until matching
        // retirement or a causally newer completion proves via FIFO input
        // ordering that the engine already processed the abort.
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

    /// Re-run reconciliation against a stats-only `(0, 0)` snapshot that
    /// arrived while the writer was publishing `admitted_at`.
    /// Returns `true` if the rank becomes idle.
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

    /// Apply idle evidence from a completion, a fresh or cached idle report,
    /// or the rollback of the last reservation. Return whether loads changed.
    fn confirm_idle(&mut self) -> bool {
        if self.idle == Idle::Confirmed
            || !self.is_pending_aborts_empty()
            || self.kv_pinned_by_transfer
        {
            return false;
        }
        if self.inflight.is_empty() {
            self.idle = Idle::Confirmed;
            true
        } else {
            self.idle = Idle::AwaitingReservation;
            false
        }
    }

    /// Whether no locally aborted request awaits engine acknowledgement or
    /// reconciliation.
    fn is_pending_aborts_empty(&self) -> bool {
        self.pending_aborts.is_empty() && self.pending_aborts_overflow.is_none()
    }
}

/// Zero queue and resident-token counters on a rank whose in-flight set just
/// emptied; `kv_cache_usage` stays as reported (prefix pages outlive requests).
fn zero_queue_counts(load: &mut EngineLoad) {
    load.num_running = 0;
    load.num_waiting = 0;
    load.num_resident_tokens = load.num_resident_tokens.map(|_| 0);
    load.num_waiting_uncached_tokens = load.num_waiting_uncached_tokens.map(|_| 0);
}

/// The DP routing signal: what the engines report and what this client knows
/// it put there. Both maps live under one mutex because every reader and every
/// writer touches them together — two mutexes made the acquisition order an
/// invariant nothing enforced, and selection (load then in-flight) taking it
/// opposite to release (in-flight then load) deadlocked the client.
#[derive(Default)]
struct RoutingState {
    /// Latest per-rank load, keyed by engine index. Reported values only —
    /// `select_engine` never mutates this map; its reservations live in
    /// `ranks`.
    load: HashMap<u32, ReceivedLoad>,
    /// The KV-transfer samples each rank's connector reported since the last
    /// [`Client::take_kv_transfer`], folded per engine index once a taker
    /// asked for them ([`Client::keep_kv_transfer`]): the engine reports
    /// them with its steps, the servicer logs them per interval.
    kv_transfer: HashMap<u32, KvTransferStats>,
    /// The prompt tokens each rank's admissions found cached, by source, summed
    /// since the last [`Client::take_cache_hits`] once a taker asked for them
    /// ([`Client::keep_cache_hits`]). A fixed array per engine index, so a
    /// taker that stops taking grows nothing.
    cache_hits: HashMap<u32, CacheHits>,
    /// Per-rank in-flight floor, abort tracking, and idle-KV state, keyed by
    /// engine index.
    ranks: HashMap<u32, RankAccounting>,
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

/// Track up to 512 named cancellations per rank in one map so every
/// exact match records its own observation, completion and writer sequence.
/// Beyond this limit a filter can fence reuse but cannot prove completion.
const MAX_PENDING_ABORTS_PER_RANK: usize = 512;

/// Writer-admission hook attached to an Add or Abort frame.
enum InputAck {
    /// Add-request identity marked admitted in `registry` and `routing` right
    /// before the input writer hands the frame to zeromq.
    Add {
        request_id: String,
        seq: u64,
        attempt: u64,
    },
    /// Abort metadata notified once the input writer hands the abort frame to
    /// zeromq.
    Abort {
        request_id: String,
        recorded: AbortRecorded,
    },
}

#[derive(Debug, Clone, Copy)]
struct ReceivedLoad {
    load: EngineLoad,
    received_at: std::time::Instant,
}

/// One frame queued for the engines' shared input socket.
struct InputFrame {
    retained: RetainedInput,
    engine_id: EngineId,
    request_type: Bytes,
    payload: Bytes,
    aux_frames: Vec<Bytes>,
    /// Where the caller waits for the write's result; `None` for a frame no
    /// caller waits on (owned requests, dispatcher aborts and wakes).
    done: Option<oneshot::Sender<Result<()>>>,
    /// The payload bytes the queue bound counts while the frame waits:
    /// `Some` for an add-request, `None` for a control frame.
    counted: Option<usize>,
    /// Admission hook run by the input writer (`None` for other control frames).
    ack: Option<InputAck>,
}

/// Logical payload bytes held by queued frames and the active input writer.
/// Shared allocations can count more than once. This excludes transport-owned
/// references after local admission, codec/kernel buffers, and process RSS.
struct RetainedInput {
    total: Arc<AtomicUsize>,
    bytes: usize,
}

impl RetainedInput {
    /// Reserve atomically, rejecting both budget exhaustion and integer overflow.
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
    /// Release on send completion, failure, or destruction of queued/active work.
    fn drop(&mut self) {
        self.total.fetch_sub(self.bytes, Ordering::Relaxed);
    }
}

/// The bound on add-request frames waiting behind a blocked input (see
/// [`ClientInner::admit_add`]).
#[derive(Clone, Copy, Default)]
struct InputQueueLimit {
    frames: usize,
    bytes: usize,
}

/// Logical payloads still owned by zeromq, including its pending writer message.
/// Codec/kernel buffers are separate; an oversized message may occupy an empty
/// budget alone, preserving support for tensors larger than the byte limit.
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
    /// Return both credits exactly once, after every frame owner has gone away.
    fn drop(&mut self) {
        let mut used = self.budget.used.lock();
        used.frames -= 1;
        used.bytes -= self.bytes;
        drop(used);
        self.budget.released.notify_one();
    }
}

/// Carry queue credit through zeromq's Bytes clones without copying the payload.
struct BudgetedBytes {
    bytes: Bytes,
    _credit: Arc<InputCredit>,
}

impl AsRef<[u8]> for BudgetedBytes {
    /// Preserve the original bytes and wire representation.
    fn as_ref(&self) -> &[u8] {
        &self.bytes
    }
}

impl InputCredit {
    /// Attach ownership accounting to one frame; clones share the same credit.
    fn wrap(self: &Arc<Self>, bytes: Bytes) -> Bytes {
        Bytes::from_owner(BudgetedBytes {
            bytes,
            _credit: self.clone(),
        })
    }
}

struct ClientInner<P: EngineProtocol> {
    /// Frames for the shared input ROUTER socket, in submission order. The
    /// input writer ([`run_input_writer`]) owns the socket and writes them one
    /// at a time, so a caller that stopped waiting never cancels a write.
    input_tx: mpsc::UnboundedSender<InputFrame>,
    /// How long a caller waits for local zeromq queue admission:
    /// [`ENGINE_SEND_TIMEOUT`] unless [`Client::set_send_timeout`] changed it.
    send_timeout: Mutex<Duration>,
    /// How long queue admission may stall before the client closes:
    /// [`ENGINE_INPUT_DEATH_TIMEOUT`] unless [`Client::set_input_death_timeout`]
    /// changed it.
    input_death_timeout: Mutex<Duration>,
    /// The bound on waiting add-requests: [`ENGINE_INPUT_QUEUE_FRAMES`] and
    /// [`ENGINE_INPUT_QUEUE_BYTES`] unless [`Client::set_input_queue_limit`]
    /// changed it.
    input_queue_limit: Mutex<InputQueueLimit>,
    /// Separate bounded allowance for payload references handed to zeromq.
    input_budget: Arc<InputBudget>,
    /// Add-request frames waiting in the input queue (not the one being
    /// written) and their payload bytes, for the bound.
    waiting_adds: AtomicUsize,
    waiting_add_bytes: AtomicUsize,
    /// When each waiting add-request was queued, oldest first: one entry per
    /// frame `waiting_adds` counts, pushed in the order the frames enter the
    /// input queue and popped as the writer takes them.
    waiting_since: Mutex<VecDeque<Instant>>,
    /// Logical payload bytes held by queued frames and the active write.
    retained_input_bytes: Arc<AtomicUsize>,
    /// Data allowance: [`ENGINE_INPUT_RETAINED_BYTES`] unless
    /// [`Client::set_input_byte_limit`] changed it. Controls bypass this limit.
    input_byte_limit: AtomicUsize,
    /// When the input writer began the write it is in, if any: a write
    /// pending for a whole send window is the sign of a blocked input.
    writing_since: Mutex<Option<Instant>>,
    /// Add-requests refused by the bound since the engine last accepted a
    /// frame, for one log line when it does.
    refused: AtomicUsize,
    engines: Vec<ConnectedEngine>,
    /// What `P` read off each engine's handshake, in the order of `engines`:
    /// an add-request is framed with the layout of the engine it goes to.
    engine_layouts: Vec<P::Layout>,
    registry: Mutex<RequestRegistry<P::Output>>,
    routing: Mutex<RoutingState>,
    load_changed: watch::Sender<()>,
    /// Rotates the selection scan start so all-zero ties (cold start, fresh
    /// stats) don't systematically favor the first engine.
    scan_start: AtomicUsize,
    /// Wave clock for a lockstep engine group (see [`WaveEvent`] for what a
    /// wave is), mirroring the `current_wave` vLLM's DP coordinator keeps.
    /// `None` when the ranks step independently (dense DP, DP=1) and so never
    /// pause together.
    wave: Option<Mutex<u64>>,
    /// Auto-abort channel fed by dropped streams.
    abort_tx: mpsc::UnboundedSender<(EngineId, String, u64)>,
    /// Issues utility call ids; the engine echoes one on its reply. Positive
    /// only: vLLM reserves negative ids for notices it sends unprompted.
    next_call_id: AtomicI64,
    /// The engine's last output of any kind (a token, a completion, a
    /// stats-only step), in milliseconds on `output_clock`; 0 before the
    /// first. Read by [`Client::last_output_at`] and, beside
    /// `step_reports_since_ms` and `last_progress_ms`, by
    /// [`Client::output_silence`].
    output_clock: Instant,
    last_output_ms: AtomicU64,
    /// The engine's last sign of progress noted outside its output wire (a
    /// live KV-event batch, [`Client::note_progress`]), in milliseconds on
    /// `output_clock`; 0 before the first. Read beside `last_output_ms` by
    /// [`Client::output_silence`], never by [`Client::last_output_at`]: a
    /// probe that waits for the engine to speak on its wire is not answered
    /// by a block it stored.
    last_progress_ms: AtomicU64,
    /// When the first request the engine reports every step was dispatched
    /// after a spell without one, in milliseconds on `output_clock`: the
    /// silence such a request sees counts from its own dispatch, not from an
    /// output the engine gave before it had anything to say.
    step_reports_since_ms: AtomicU64,
    /// The engine has sent a scheduler step without any token (a stats-only
    /// step report): its silence is then the scheduler's own, not a prefill
    /// in progress. Read by [`Client::reports_steps`].
    steps_reported: AtomicBool,
    /// A taker wants the KV-transfer samples the engines report
    /// ([`Client::keep_kv_transfer`]). Until one does, the dispatcher folds
    /// none, so a client nobody drains (the gateway's direct lane) keeps no
    /// growing series. Read by the dispatcher on every batch.
    kv_transfer_wanted: AtomicBool,
    /// A taker wants the cached prompt tokens by source the engines report
    /// ([`Client::keep_cache_hits`]). Until one does, the dispatcher sums
    /// none. Read by the dispatcher on every batch.
    cache_hits_wanted: AtomicBool,
    /// Told at every write that may move the figures a load reader reads
    /// ([`Client::signal_loads`]); unset until a reader hands one over.
    load_signal: OnceLock<LoadSignal>,
}

impl<P: EngineProtocol> ClientInner<P> {
    /// Pick the engine for a request: by `data_parallel_rank` if set, else the
    /// least-loaded engine. An SMG-pinned rank is authoritative; it is matched
    /// against the engine's ZMQ index (Python `EngineCoreProc`'s 2-byte
    /// identity), which is version-independent — unlike the `data_parallel_rank`
    /// field, which not every vLLM version sends in `EngineCoreReadyResponse`.
    ///
    /// Unpinned requests use vLLM's own frontend DP scoring
    /// (`DPLBAsyncMPClient.get_core_engine_for_request`), single-client form:
    /// an engine's score is the greater of this client's exact in-flight count
    /// and the reported `waiting + running` (the floor survives stale
    /// snapshots), plus a KV-pressure penalty — a queue on a KV-bound engine
    /// drains slowly, so `waiting` is scaled up as `kv_cache_usage` passes
    /// 50%. The scan start rotates so all-zero ties don't always resolve to
    /// the first engine.
    ///
    /// Selection RESERVES the choice: `request_id` is recorded as in flight
    /// here, under the same lock the scores were read with, so a burst between
    /// load reports spreads across ranks instead of dogpiling one snapshot.
    /// Reported load is never mutated — reservations live only in `ranks`,
    /// and every failed submit path must release its reservation via
    /// `Self::release_one`. (vLLM additionally bumps its report cache because
    /// multiple client processes share its engines; this connector is the
    /// sole client of its group, so the in-flight floor already covers it.)
    ///
    /// Returns `(position, seq)`: the engine's position in `engines` (also its
    /// place in `engine_layouts`) and the rank reservation sequence for
    /// writer-admission matching (`0` if the engine identity has no index).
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
                    let mut score = own.max(reported.num_waiting + reported.num_running) as f64;
                    if reported.num_waiting > 0 {
                        score += reported.num_waiting as f64
                            * 6.0
                            * (reported.kv_cache_usage - 0.5).max(0.0);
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

    /// Milliseconds on `output_clock` now.
    fn clock_ms(&self) -> u64 {
        u64::try_from(self.output_clock.elapsed().as_millis()).unwrap_or(u64::MAX)
    }

    /// Stamp an output from the engine now: never 0, which
    /// [`Client::last_output_at`] reads as no output yet, so a batch within
    /// the clock's first millisecond reads as its first.
    fn note_output(&self) {
        self.last_output_ms
            .store(self.clock_ms().max(1), Ordering::Relaxed);
    }

    /// A rank's load, the in-flight registry or the engine's silence may have
    /// moved: tell the load signal, when a reader handed one over.
    fn loads_moved(&self) {
        if let Some(signal) = self.load_signal.get() {
            signal.bump();
        }
    }

    /// The engine is gone: fail every in-flight request and pending utility
    /// call with `error`, closing the registry, forget the ranks' in-flight
    /// sets, and tell the load signal (the silence count and the prefill
    /// backlog went with them), whether or not anyone reads the failed
    /// streams.
    fn fail_in_flight(&self, error: Arc<Error>) {
        self.registry.lock().fail_all(error);
        self.routing.lock().ranks.clear();
        self.loads_moved();
        self.load_changed.send_replace(());
    }

    /// Retire engine-finished request ids from a rank. Idempotent: an id
    /// already retired by a racing path is simply absent.
    ///
    /// Engines without idle heartbeats may send their last report before
    /// the final request retires. This client routes every request, so it
    /// can clear the queue counts when the rank drains. Keep KV usage as
    /// reported because cached pages can outlive requests.
    /// Report zero active KV usage only after the engine confirms the rank
    /// is idle and no pending abort or prefill transfer still pins blocks.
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
            received_at,
        } = batch;
        if !held {
            return;
        }
        let mut routing = self.routing.lock();
        let zero_kv = raw_counts.is_some()
            && routing
                .load
                .get(&engine_index)
                .is_some_and(|report| report.load.kv_cache_usage == 0.0);
        let rank = routing.ranks.entry(engine_index).or_default();
        // Nonterminal outputs for a locally aborted id prove it is still
        // running on the engine; refresh its timestamp and block reconciliation.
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
            // Only a normal terminal output means the prefill actually finished
            // and pinned blocks; an abort or request error (or an out-of-band
            // finished_requests entry after a local abort) freed blocks right away.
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
        // Reconcile pending aborts only when no handed request remains in
        // flight, no pending abort produced nonterminal output in this batch,
        // and the engine's snapshot is idle past any backend load-tail cache
        // window and causally postdates the abort.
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
        if retains_kv {
            rank.kv_pinned_by_transfer = true;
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
    }

    /// Record a pending abort when the engine may hold the Add. A local
    /// rollback instead preserves idle evidence from earlier completions.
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
        if let Some(entry) = rank.inflight.remove(request_id) {
            if let Some(progress) = progress {
                recorded = rank.record_abort(request_id, entry, progress, Instant::now());
            }
        }
        if rank.inflight.is_empty() {
            if progress.is_none() && rank.idle == Idle::AwaitingReservation {
                rank.confirm_idle();
            }
            if let Some(ReceivedLoad { load, .. }) = routing.load.get_mut(&index) {
                zero_queue_counts(load);
            }
        }
        recorded
    }

    /// Simulate FIFO enqueue without the transport in cancellation tests.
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

    /// Stamp `admitted_at` once the input writer hands an abort frame to zeromq,
    /// reconciling any idle report that raced publication.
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

    /// Mark a request admitted to the engine right before `send_message` across
    /// both `registry` and `routing` atomically (matching `route_batch`'s
    /// `registry -> routing` lock order), keyed by `(seq, attempt)` so a stale
    /// rolled-back Add frame cannot mark a newer same-ID retry admitted.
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
            }
        }
        if cleared_idle {
            self.loads_moved();
        }
    }

    /// Wait for room in the transport-owned payload budget. The single input
    /// writer reserves before enqueueing, so the upstream's 100k-message queue
    /// cannot bypass SMG's frame/byte bound. A single oversized frame is allowed
    /// only while this budget is empty; every following frame waits for release.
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

    /// Queue a frame in submission order and wait for local zeromq admission.
    /// Completion is not a transport flush or engine acknowledgement. Once the
    /// transport-owned payload budget fills, the send timeout fails this request while the
    /// independent writer continues; the input-death timeout closes the client
    /// if admission remains stalled. Output silence detects admitted requests
    /// that never produce output, and the input monitor detects disconnects.
    /// Cancelling a caller does not retract its frame; its Abort follows its Add.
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

    /// Admit an Add and transfer the frame to the writer, running `at_send`
    /// once the frame is queued for it. A managed owner can take the output stream
    /// as soon as the frame is queued.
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

    /// Admit an add-request of `bytes` to the input queue. Free while the
    /// zeromq accepts frames locally; once admission has stalled for a whole
    /// send window (the transport-owned payload budget is full), or the oldest
    /// waiting add-request has waited a whole window behind writes that each
    /// finished inside one (an input that accepts, but slower than the adds
    /// come), a request that would take the waiting
    /// add-requests past the queue bound is refused at once with
    /// [`Error::EngineInputFull`]: it is better served elsewhere than parked
    /// here for the death window, and the frames already waiting keep their
    /// order behind the blocked one. A request larger than the byte bound on
    /// its own is refused the same way, with nothing waiting: the bound is
    /// what may be parked, and a request refused at once is retried elsewhere
    /// a whole window sooner than one that waits; the error names the
    /// request's size. The check is not synchronized with the
    /// queue, so a burst can overshoot the bound by a few frames; a burst the
    /// engine drains within a send window is never refused by this check.
    /// Independently,
    /// enqueueing enforces [`Client::set_input_byte_limit`] even on healthy
    /// engines and can return [`Error::EngineInputBytesFull`].
    fn admit_add(&self, bytes: usize) -> Result<()> {
        if self.input_tx.is_closed() {
            // The writer is gone and left what it never took counted: the
            // enqueue reports the client closed.
            return Ok(());
        }
        let send_timeout = *self.send_timeout.lock();
        // The write in progress pending a whole window, or the oldest add
        // waiting behind the writes for one.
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

    /// Queue a frame and wait for local zeromq admission; `counted` is the
    /// payload size the queue bound tracks for an add-request.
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

    /// Queue a frame for the input writer, returning where the write's result
    /// arrives (see [`Self::queue_frame`]).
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

    /// Wait at most the send window for the engines to accept the writes
    /// queued as `pending`, all of them. Past the window the caller's request
    /// fails with [`Error::EngineInputBlocked`]; the frames stay queued and
    /// are delivered when the engine reads again.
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

    /// Queue a frame for the input writer, behind every frame queued before
    /// it; `done`, if any, receives the result of the write, and `counted`
    /// bytes are held against the queue bound until the writer takes the
    /// frame. Independently reserves payload bytes through the active write
    /// against [`Client::set_input_byte_limit`]; `counted: None` controls bypass
    /// that limit but still contribute to the retained total.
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
        // Held across the send, so the queue times are in the order the frames
        // enter the input queue, which is the order the writer pops them.
        let mut waiting_since = counted.map(|_| self.waiting_since.lock());
        if let (Some(bytes), Some(waiting_since)) = (counted, waiting_since.as_mut()) {
            self.waiting_adds.fetch_add(1, Ordering::AcqRel);
            self.waiting_add_bytes.fetch_add(bytes, Ordering::AcqRel);
            waiting_since.push_back(Instant::now());
        }
        self.input_tx
            .send(InputFrame {
                retained,
                engine_id: engine_id.clone(),
                request_type,
                payload: payload.into(),
                aux_frames,
                done,
                counted,
                ack,
            })
            .map_err(|_writer_gone| {
                // A failed enqueue was never popped by the writer. Return its
                // waiting charge here; RetainedInput returns payload bytes.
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

    /// Queue a START_DP_WAVE for `wave` to every rank, returning where each
    /// write's result arrives. Does nothing for a protocol without a wave
    /// protocol.
    ///
    /// No rank is excluded, not even the one already holding the request: a
    /// rank that skips an update keeps a lower `current_wave` than its peers,
    /// and the group's wave numbers must stay identical for
    /// [`Self::wake_group`]'s ordering argument to hold.
    ///
    /// Every rank's frame is queued before any is waited for: a window that
    /// runs out (a frame is blocked ahead in the queue) then never leaves the
    /// group half woken; the wake reaches every rank when the engine reads
    /// again.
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

    /// [`Self::queue_start_wave_writes`] without a result to wait for: the
    /// dispatcher's wake, which must keep routing the output of every rank
    /// while a frame ahead in the queue is blocked.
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

    /// Wake a paused lockstep group so the rank now holding a request can make
    /// progress: its peers must be stepping too, because every rank joins the
    /// same all-reduce. Upstream vLLM has a DP coordinator process broadcast the
    /// restart; SMG owns rank selection, so it sends the same signal over the
    /// input socket each rank already listens on. A no-op for independent
    /// ranks.
    ///
    /// The wake is UNCONDITIONAL for a lockstep group. Gating it on the
    /// tracked `running` flag raced the drain: between the ranks agreeing to
    /// park and this client processing their `wave_complete`, a submit would
    /// see a stale "running" state and skip the wake. Without a coordinator
    /// nothing else wakes the holder's peers: the holder steps on its own
    /// request and blocks alone in the all-reduce, stranding the request
    /// until the silence watchdog killed the group.
    ///
    /// The wave number is a logical clock this client owns, bumped on every
    /// wake, and an engine only obeys a wave at or above its own. Bumping is
    /// what makes the wake reliable across that same drain window: the ranks
    /// increment `current_wave` themselves as they park, so re-sending the
    /// number we last knew about would land *below* theirs and be dropped on
    /// the floor — a lost wake, whose peers then never join the holder's
    /// all-reduce, hanging the group until vLLM's own RPC timeout kills the
    /// engine. Bumping keeps us ahead: every rank sits at the last number we
    /// broadcast plus at most one self-increment (a second needs another wave,
    /// which needs another wake), so `last + 1` is never stale.
    ///
    /// Bumping alone does not cover a wake that lands on SOME ranks before the
    /// park and on others after it: the early readers adopt it while still
    /// running and then park past it, the late readers start the wave without
    /// them. [`Self::observe_wave`] closes that hole by re-waking when the
    /// group reports a park while a prompt it was handed is still unanswered
    /// ([`RequestRegistry::take_rewake`]).
    ///
    /// The wake is numbered and queued under the clock's lock
    /// ([`Self::queue_next_wave`]), so every rank reads the wakes in
    /// numbering order: a re-wake numbered after this one can never overtake
    /// it in a rank's input. Only the wait for the engines to accept the
    /// frames happens outside it.
    async fn wake_group(&self) -> Result<()> {
        let Some(pending) = self.queue_next_wave(|wave| self.queue_start_wave_writes(wave)) else {
            return Ok(());
        };
        self.await_writes(pending?).await
    }

    /// Bump the group's wave clock for a wake and hand the new number to
    /// `queue`, which queues the wake, all under the clock's lock: wakes
    /// reach the input queue in the order they are numbered. `queue` only
    /// queues frames (no lock of its own, no wait). `None` for independent
    /// ranks.
    fn queue_next_wave<T>(&self, queue: impl FnOnce(u64) -> Result<T>) -> Option<Result<T>> {
        let state = self.wave.as_ref()?;
        let mut current = state.lock();
        *current = current.saturating_add(1);
        Some(queue(*current))
    }

    /// Fold a wave notification from an engine into the group's clock. Never
    /// waits on the engine: the dispatcher calls this between outputs.
    fn observe_wave(&self, event: WaveEvent, engine_index: u32) {
        let Some(state) = self.wave.as_ref() else {
            warn!(
                ?event,
                engine_index, "wave notification from independent ranks; ignoring"
            );
            return;
        };
        match event {
            // The group drained the wave and parked itself, incrementing its
            // own `current_wave` on the way out; track that so the next wake
            // names a wave the ranks will still accept.
            WaveEvent::Complete(wave) => {
                let advanced = {
                    let mut current = state.lock();
                    let next = (*current).max(wave.saturating_add(1));
                    let advanced = next > *current;
                    *current = next;
                    advanced
                };
                // A drain reported while a prompt the group was handed has no
                // output yet is the drain racing a submit: the holder's peers
                // read the wake while they were still stepping (a no-op) and
                // the group agreed to park before the holder's loop had read
                // the add, which an engine's input thread hands over later
                // than a wake (it decodes and preprocesses the request
                // first). The holder then reads the add alone and blocks in
                // the group's collective; without a DP coordinator nobody
                // wakes its peers again, and the silence watchdog ends the
                // group. So the group is woken once more, at a fresh wave.
                // Every rank reports the drain: the report that moves the
                // clock wakes, the rest find it moved. A few times per
                // prompt (`DRAIN_REWAKES_PER_PROMPT`): the holder's add can
                // still be unread at the re-woken wave's first finish-sync
                // (a large add slowly preprocessed, the input thread starved
                // by the dummy steps), and the group parks again; a prompt
                // the holder never schedules (an add the engine dropped
                // while staying alive) buys those extra rounds, then the
                // group stays parked and the silence watchdog ends it as it
                // did before; every frame of a round would otherwise reset
                // the watchdog and the group would cycle waves for good.
                // Nothing pending, nothing sent: an idle group stays parked.
                if advanced && self.registry.lock().take_rewake() {
                    self.queue_wake(wave, "a prompt pending through a drained wave");
                }
            }
            // A rank took a request for an already-drained wave and is asking
            // for the rest of the group to catch up.
            WaveEvent::Start(wave) => {
                {
                    let mut current = state.lock();
                    *current = (*current).max(wave);
                }
                self.queue_wake(wave, "the requested wave");
            }
        }
    }

    /// Queue a wake of the whole group at a fresh wave, from the dispatcher:
    /// for every rank and not awaited, since a frame blocked ahead in the
    /// input queue must not park the dispatcher (the output of every rank
    /// keeps flowing), and the wake reaches the whole group when the engine
    /// reads again. `wave` and `why` name the notification it answers.
    fn queue_wake(&self, wave: u64, why: &str) {
        let queued = self
            .queue_next_wave(|next| self.queue_start_wave(next))
            .unwrap_or(Ok(()));
        if let Err(error) = queued {
            warn!(%error, wave, "failed to queue the wake for {why}");
        }
    }

    /// Retire the registration and its rank reservation together. Keep the
    /// registry locked until any Abort is queued so a retry cannot overtake it.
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
                // A delayed abort for a different connected rank is stale.
                // An unknown peer is a transport error even for a live id.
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
                // An unregistered id may still need a wire abort. An Add
                // still being encoded can be withdrawn entirely locally.
                entry.is_none_or(|e| e.enqueued)
            }
            Cancellation::StreamDropped(attempt) => {
                if entry.is_none_or(|e| e.attempt != attempt) {
                    return Ok(None);
                }
                true
            }
            Cancellation::Rollback { attempt, abort } => {
                // Shutdown may drain a parked submit whose Add is still queued.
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

    /// Serialize abort enqueue and its sequence stamp with rank reservations.
    /// A later Add must see the abort's sequence even if the caller stops polling.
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

/// The layout a connection's outputs are decoded with, of the `layouts` its
/// engines declared: what they declared for the optional output columns `P`
/// knows. The ranks of one connection run one engine build and declare one
/// layout; a group that disagrees is read at the default layout (none of the
/// optional columns) rather than a column at the wrong position on some
/// rank, and says so once. Its requests need no such agreement: each is
/// framed with the layout of the engine it goes to.
fn connection_layout<P: EngineProtocol>(layouts: &[P::Layout]) -> P::Layout {
    let Some(first) = layouts.first() else {
        return P::Layout::default();
    };
    if layouts.iter().all(|layout| layout == first) {
        first.clone()
    } else {
        warn!(
            "the engines of this connection declare different layouts: each is sent its \
             requests in the form it declared, and the optional output columns are not read"
        );
        P::Layout::default()
    }
}

/// Direct ZMQ connection to a same-host engine (one or more DP ranks behind one
/// shared transport), generic over the engine's wire protocol `P`.
pub struct Client<P: EngineProtocol> {
    inner: Arc<ClientInner<P>>,
    tasks: Vec<JoinHandle<()>>,
}

impl<P: EngineProtocol> Client<P> {
    /// Build a client over a connected transport, spawning the input writer,
    /// the output loop and the dispatcher. Background tasks are aborted when
    /// the client is dropped, but already admitted zeromq frames may still arrive.
    /// Transport-owned payloads have a separate allowance with the same limits.
    /// Codec and kernel buffers are not included in either allowance.
    pub fn new(transport: ConnectedTransport) -> Self {
        let ConnectedTransport {
            engines,
            input_send,
            mut input_events,
            mut input_recv,
            output_socket,
            ..
        } = transport;

        // Only a group whose ranks step in lockstep pauses as a unit and needs
        // waking. The engines report which they are at handshake: a lockstep
        // group keeps its data-parallel size, while independent ranks are
        // reconfigured to a size of one before they answer.
        let lockstep = engines
            .iter()
            .any(|engine| engine.ready_response.data_parallel_size > 1);
        // Every rank's declaration is logged with its id at the handshake: on
        // a running connection that is the one place that tells which form
        // the wire takes, and which rank fell behind when they disagree.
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
            engines,
            engine_layouts,
            registry: Mutex::new(RequestRegistry::default()),
            routing: Mutex::new(RoutingState::default()),
            load_changed: watch::channel(()).0,
            scan_start: AtomicUsize::new(0),
            wave: lockstep.then(|| Mutex::new(0)),
            abort_tx,
            next_call_id: AtomicI64::new(1),
            output_clock: Instant::now(),
            last_output_ms: AtomicU64::new(0),
            last_progress_ms: AtomicU64::new(0),
            step_reports_since_ms: AtomicU64::new(0),
            steps_reported: AtomicBool::new(false),
            kv_transfer_wanted: AtomicBool::new(false),
            cache_hits_wanted: AtomicBool::new(false),
            load_signal: OnceLock::new(),
        });

        // The input monitor was opened when the frontend bound the input
        // socket, before the handshake, and holds every peer event since.
        // Read from the start, a disconnect queued there would pass for the
        // fresh engine's transport loss; which of them are this link's, the
        // order per identity tells. A connection under an identity the
        // socket already holds replaces the earlier one, in the peer map and
        // in the receive queue, before its accept is reported, and a replaced
        // connection's end is never read again. So the data socket of a
        // previous engine generation, which dialed this frontend's new bind
        // by itself and closed when that generation was replaced, under the
        // identity the next generation registers with, is a disconnect
        // before the accept of the connection that carried the registration:
        // not this link's, and read off here, else it would end a client
        // whose engine, having handshaken once, never dials again. A
        // disconnect after an engine's last accept is that engine's own
        // loss: on a link of several engines, one that registered first can
        // go away while the handshake still waits for the others, and the
        // monitor arm below, armed at the admission, would never see a
        // second event for a peer the socket has forgotten. Such a loss ends
        // the link at its admission, as the arm ends it on a loss after.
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

        // Input writer: the one owner of the input socket's send half.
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
                        // The monitor reports every peer of the shared input
                        // socket; only this link's engines are its loss.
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
        // Transport output loop: decode raw frames -> EngineBatch channel.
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

    /// Whether the connection is still live. Becomes false once the dispatcher
    /// observes `ENGINE_CORE_DEAD`, a transport failure, or the output stream
    /// closing, or once local queue admission has stalled for
    /// `ENGINE_INPUT_DEATH_TIMEOUT`. No RPC — this is a local liveness flag.
    pub fn is_alive(&self) -> bool {
        self.inner.registry.lock().closed.is_none()
    }

    /// Bound how long a submit, abort or utility call waits for zeromq to
    /// accept its frame in the local peer queue (`ENGINE_SEND_TIMEOUT` by
    /// default). Past it the call fails with [`Error::EngineInputBlocked`];
    /// the frame is still delivered when the engine reads again.
    pub fn set_send_timeout(&self, timeout: Duration) {
        *self.inner.send_timeout.lock() = timeout;
    }

    /// Bound how long admission to a full zeromq peer queue may stall before
    /// the engine is treated as dead (`ENGINE_INPUT_DEATH_TIMEOUT` by
    /// default): the requests in flight fail and the client closes.
    pub fn set_input_death_timeout(&self, timeout: Duration) {
        *self.inner.input_death_timeout.lock() = timeout;
    }

    /// Bound how long the engine may have requests in flight, in total since
    /// its last output and past the prefill allowance for the prompt it was
    /// handed (the rate [`Self::set_prefill_tokens_per_sec`] allows), before
    /// it is treated as dead ([`ENGINE_SILENCE_DEATH_TIMEOUT`] by default).
    pub fn set_silence_death_timeout(&self, timeout: Duration) {
        self.inner.registry.lock().silence_window = timeout;
    }

    /// The prefill rate the silence watchdog allows the engine
    /// ([`ENGINE_PREFILL_TOKENS_PER_SEC`] by default): the prompt tokens the
    /// engine is handed queue up as prefill work in hand at this rate, from
    /// the moment it accepts a request's frame (an add it never accepted
    /// queues nothing), and only its silence past that work counts toward
    /// the window, so a batch
    /// of long prompts on a wire that says nothing through a prefill is not
    /// read as a dead engine. A prompt withdrawn before its first output
    /// leaves its allowance in hand until it passes. Zero allows nothing:
    /// the bound is the silence window alone.
    pub fn set_prefill_tokens_per_sec(&self, tokens_per_sec: u64) {
        self.inner.registry.lock().prefill_tokens_per_sec = tokens_per_sec;
    }

    /// Bound the add-requests that may wait behind a blocked input before new
    /// ones are refused at once with [`Error::EngineInputFull`]
    /// (`ENGINE_INPUT_QUEUE_FRAMES` frames and `ENGINE_INPUT_QUEUE_BYTES`
    /// payload bytes by default). The same limits independently bound frames
    /// still owned by zeromq. That budget admits one oversized message alone;
    /// it is released by transport ownership, never by caller cancellation.
    pub fn set_input_queue_limit(&self, frames: usize, bytes: usize) {
        *self.inner.input_queue_limit.lock() = InputQueueLimit { frames, bytes };
        self.inner.input_budget.released.notify_one();
    }

    /// Bound logical payload bytes queued or being sent by this client (8 GiB
    /// by default, capped at usize::MAX). Unlike the blocked-queue limit, this
    /// check is unconditional and atomic; oversized adds are refused with
    /// [`Error::EngineInputBytesFull`]. Control frames bypass the limit but count
    /// toward usage. Cancellation of a caller does not release its queued frame.
    /// Lowering the limit does not evict existing work. This is not an RSS cap:
    /// transport-owned frames after admission have their own separate budget,
    /// and codec/kernel buffers and allocations before enqueueing are excluded.
    pub fn set_input_byte_limit(&self, bytes: usize) {
        self.inner.input_byte_limit.store(bytes, Ordering::Relaxed);
    }

    /// The latest per-rank load for one engine index (DP routing signal), if
    /// any batch has been seen from it yet. Derives `active_kv_usage = Some(0.0)`
    /// while the rank is confirmed idle so rank resets clear it automatically.
    pub fn engine_load(&self, engine_index: u32) -> Option<EngineLoad> {
        self.engine_load_observation(engine_index)
            .map(|(load, _)| load)
    }

    /// Changes to cached engine reports, including connection shutdown.
    pub fn load_updates(&self) -> watch::Receiver<()> {
        self.inner.load_changed.subscribe()
    }

    /// The rank's latest load and when this client received it. Reading a
    /// cached report does not move its observation time.
    pub fn engine_load_observation(
        &self,
        engine_index: u32,
    ) -> Option<(EngineLoad, std::time::Instant)> {
        let routing = self.inner.routing.lock();
        let ReceivedLoad {
            mut load,
            received_at,
        } = *routing.load.get(&engine_index)?;
        if routing
            .ranks
            .get(&engine_index)
            .is_some_and(|rank| rank.idle == Idle::Confirmed)
        {
            load.active_kv_usage = Some(0.0);
        }
        Some((load, received_at))
    }

    /// The KV-transfer samples every rank's connector reported since the last
    /// call, by engine index in order, nothing for a rank that reported none:
    /// the servicer takes them on its stats tick and logs them in the
    /// engine's own words ([`KvTransferStats::summary`]).
    pub fn take_kv_transfer(&self) -> Vec<(u32, KvTransferStats)> {
        let taken = std::mem::take(&mut self.inner.routing.lock().kv_transfer);
        let mut reports: Vec<(u32, KvTransferStats)> = taken
            .into_iter()
            .filter(|(_, stats)| !stats.is_empty())
            .collect();
        reports.sort_unstable_by_key(|(engine_index, _)| *engine_index);
        reports
    }

    /// The prompt tokens every rank's admissions found cached, by source, since
    /// the last call, by engine index in order, nothing for a rank that
    /// reported none: the servicer takes them at each metrics scrape.
    pub fn take_cache_hits(&self) -> Vec<(u32, CacheHits)> {
        let taken = std::mem::take(&mut self.inner.routing.lock().cache_hits);
        let mut reports: Vec<(u32, CacheHits)> = taken.into_iter().collect();
        reports.sort_unstable_by_key(|(engine_index, _)| *engine_index);
        reports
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

    /// When the engine last sent an output batch of any kind (a token, a
    /// completion, a stats-only step), to the millisecond; `None` before
    /// the first. Read whether or not anything is in flight, and never moved
    /// by a dispatch: a caller that submitted a request of its own at some
    /// instant reads a later one here as the engine having spoken since,
    /// whichever request it spoke for (the servicers' deep health probe).
    pub fn last_output_at(&self) -> Option<Instant> {
        let millis = self.inner.last_output_ms.load(Ordering::Relaxed);
        (millis > 0).then(|| self.inner.output_clock + Duration::from_millis(millis))
    }

    /// Whether the engine's wire reports every scheduler step: it has shown
    /// a scheduler step without any token (a stats-only step report, which
    /// vLLM sends every step while its stats logging is on), or the launcher
    /// that started the engine said so ([`Self::note_reports_steps`]). From
    /// then on [`Self::output_silence`] is the scheduler's silence. A wire
    /// that carries token batches only (SGLang, TokenSpeed) never sets it,
    /// and its silence may be a prefill in progress, which the gateway
    /// allows for.
    pub fn reports_steps(&self) -> bool {
        self.inner.steps_reported.load(Ordering::Relaxed)
    }

    /// The engine's wire reports every scheduler step, as the launcher that
    /// started the engine knows (its scheduler statistics are on): hold
    /// [`Self::reports_steps`] from now rather than from the first stats-only
    /// step batch, so an engine that freezes before its first batch after
    /// the servicer connected is judged on the step-reporting path too. A
    /// client told nothing is classified by what its wire shows.
    pub fn note_reports_steps(&self) {
        self.inner.steps_reported.store(true, Ordering::Relaxed);
        self.inner.loads_moved();
    }

    /// Keep the KV-transfer samples the engines report from now on, for
    /// [`Self::take_kv_transfer`]: the taker announces itself and drains on
    /// its own interval (the servicer's stats tick). A client without a
    /// taker folds nothing, whatever its engines report, so nothing grows
    /// behind the routing lock of a client nobody drains.
    pub fn keep_kv_transfer(&self) {
        self.inner.kv_transfer_wanted.store(true, Ordering::Relaxed);
    }

    /// Sum the cached prompt tokens by source the engines report from now on,
    /// for [`Self::take_cache_hits`]: the taker (the servicer, with its
    /// metrics endpoint on) announces itself once. A client without a taker
    /// sums nothing.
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

    /// A sign of the engine's progress from outside its output wire: a
    /// KV-event batch its publisher sent, read live and in sequence by the
    /// servicer's relay, which reports it here. It ends the engine's silence
    /// as an output of any kind does: [`Self::output_silence`] counts from
    /// it, and the silence watchdog counts its window from it, past the
    /// prefill work still in hand from `now`. So an engine that stores the
    /// blocks of a long prefill chunk by chunk is not given up on while it
    /// does, though its wire says nothing until the prompt's first token.
    /// Only the engine's own work belongs here: a replayed batch, a relay
    /// heartbeat or a process-alive poll is not progress, and a frozen
    /// scheduler is still given up on at the window past its allowance,
    /// counted from its last sign of life. [`Self::last_output_at`] does
    /// not move: it says when the engine last spoke on its wire, which is
    /// what a probe waits for.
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

    /// Prompt tokens of the requests the engine has accepted (their add
    /// frames handed over) that have produced no output yet: the engine's
    /// prefill work in hand, which the servicer puts on its
    /// load record (`EngineLoad.prefill_pending_tokens`) so a gateway can
    /// allow for it when it judges the engine's silence, whatever it has in
    /// flight on the engine itself.
    pub fn prefill_pending_tokens(&self) -> u64 {
        self.inner.registry.lock().prefill_pending_tokens()
    }

    /// Submit a request and return a stream of its outputs. The request is
    /// routed by `data_parallel_rank` (SMG-pinned) or, unpinned, to the
    /// least-loaded engine (see `ClientInner::select_engine`).
    /// Dropping the returned stream before it finishes aborts the request.
    /// Use a fresh id per disaggregated prefill dispatch: a successful KV
    /// handoff can outlive its terminal output on the stream.
    pub async fn submit(&self, request: P::Request) -> Result<RequestStream<P>> {
        self.submit_with_aux(request, Vec::new()).await
    }

    /// [`submit`](Self::submit) with `aux_frames` appended after the payload:
    /// vLLM's zero-copy tensor frames, which the payload references by index
    /// (the payload is frame 0, so the first of these is frame 1). The
    /// request's own encoding must not reference aux frames of its own.
    pub async fn submit_with_aux(
        &self,
        request: P::Request,
        extra_aux_frames: Vec<Bytes>,
    ) -> Result<RequestStream<P>> {
        self.submit_inner(request, extra_aux_frames, false).await
    }

    /// [`submit_with_aux`](Self::submit_with_aux) running `at_send` once
    /// the request's frame is queued for the input writer: a request refused
    /// here before that never runs it.
    pub async fn submit_with_aux_at_send(
        &self,
        request: P::Request,
        extra_aux_frames: Vec<Bytes>,
        at_send: AtSend<'_>,
    ) -> Result<RequestStream<P>> {
        self.submit_encoded(
            request,
            extra_aux_frames,
            false,
            at_send,
            |req, layout, _| P::encode_add(req, layout),
        )
        .await
    }

    /// Ordinary submission waits for socket admission. A managed owner instead
    /// takes the queued frame and its output registration together, without an
    /// await between enqueue and handoff: a send window cannot roll back native
    /// D work before P has finished transferring KV.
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
            owned_queue,
            at_send,
            |req, layout, _| P::encode_add(req, layout),
        )
        .await
    }

    async fn submit_encoded(
        &self,
        mut request: P::Request,
        extra_aux_frames: Vec<Bytes>,
        owned_queue: bool,
        at_send: AtSend<'_>,
        encode: impl FnOnce(&P::Request, &P::Layout, &ConnectedEngine) -> Result<(Vec<u8>, Vec<Bytes>)>,
    ) -> Result<RequestStream<P>> {
        P::validate(&request)?;
        let mut request_id = P::request_id(&request).to_string();
        // Register before selecting: registration is the admission gate (it
        // rejects a duplicate id), and in-flight slots are held by id, so a
        // reservation taken before that gate could collide with the live
        // request's own slot and release it on rollback.
        let every_step = P::reported_every_step(&request);
        let (receiver, attempt, caller_id, position, inflight_seq) = {
            let mut registry = self.inner.registry.lock();
            // Late output can arrive even after the next Add reaches the engine.
            // Give the retry its own wire key, keeping the caller's id on the stream.
            let mut caller_id = None;
            let routing = self.inner.routing.lock();
            if routing.ranks.values().any(|r| r.pending_id(&request_id)) {
                // A unique generation with a per-registry salt cannot repeat an
                // earlier retry key. Only exact matches can veto the new key.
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
            // The silence a request sees counts from its dispatch: an engine
            // with nothing it reports every step had nothing to say until
            // now.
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

        // From here on the submit holds the entry and the slot; the guard
        // gives both back, and aborts the request on the engine, whenever the
        // submit does not complete — including a caller that stops polling
        // while the frame waits for the engine.
        let mut guard = SubmitGuard {
            inner: &self.inner,
            engine_id: self.inner.engines[position].engine_id.clone(),
            request_id,
            attempt,
            armed: true,
        };
        // The registration may have started the engine's silence count
        // (`output_silence`): a load reader hears of it now, not after the
        // wait for the engine's admission below, which a full input can hold
        // for the whole send window.
        self.inner.loads_moved();
        // The ranks of a group that declare different layouts are each sent
        // the form their own handshake declared: one sent its peer's may not
        // decode it.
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
            // A frame the engine has not accepted is still queued for it: the
            // abort queues behind it, so the engine drops the request on
            // arrival instead of serving it for nobody. A frame refused at the
            // queue's bound, or by the socket, never reached the engine, so
            // nothing is there to abort.
            guard.take_back(!owned_queue && matches!(error, Error::EngineInputBlocked { .. }));
            return Err(error);
        }
        // Charge an accepted or owned queued prompt to the silence allowance.
        self.inner
            .registry
            .lock()
            .handed(&guard.request_id, attempt);
        self.inner.loads_moved();

        // SGLang has independent ranks. Ordinary submits still wake peers only
        // after the engine accepts the frame.
        if !owned_queue {
            if let Err(error) = self.inner.wake_group().await {
                // The request can never make progress with its peers asleep, so
                // take it back rather than leaving it stranded on the engine.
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
            finished: false,
        })
    }

    /// Explicitly abort an in-flight request on its selected engine.
    /// A different connected engine is a no-op so a delayed abort cannot
    /// cancel a retry on another rank. An unknown engine returns an error.
    pub async fn abort(&self, engine_id: &EngineId, request_id: &str) -> Result<()> {
        if let Some(done) =
            self.inner
                .cancel_request(engine_id, request_id, Cancellation::Explicit)?
        {
            self.inner.await_writes([done]).await?;
        }
        Ok(())
    }

    /// Hand one engine a notice under the protocol's add frame: a message of
    /// the engine's own request vocabulary that names a request already
    /// submitted to that engine and that the engine consumes itself (nothing
    /// answers it, no stream is opened, no registration or in-flight slot is
    /// taken). The caller encodes it; the frame is queued in order behind
    /// the frames before it, so a notice sent after a request's submit
    /// reaches the engine after that request.
    pub async fn notify(&self, engine_id: &EngineId, payload: Vec<u8>) -> Result<()> {
        self.inner
            .send_to_engine(engine_id, P::add_frame(), payload, Vec::new())
            .await
    }

    /// [`notify`](Self::notify) under a request-type frame of the caller's
    /// choosing, with `aux_frames` behind the payload: a message of the
    /// engine's vocabulary outside the add/abort pair that the engine consumes
    /// itself (an encode worker's encode request, the largest payload this
    /// wire carries). Nothing answers it, no stream is opened, no registration
    /// or in-flight slot is taken; the frame is admitted against the input
    /// queue bound and counted while it waits, as an add frame is (see
    /// `ClientInner::admit_add`): once a write has been pending a whole send
    /// window, or the oldest waiting frame has waited one (an engine that
    /// stopped reading, or reads slower than the frames come), a frame that
    /// would take the waiting payload past the bound is refused at once
    /// rather than parked and delivered later.
    /// The unconditional [`Self::set_input_byte_limit`] also applies, returning
    /// [`Error::EngineInputBytesFull`] even if input is not blocked.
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

    /// [`send_typed`](Self::send_typed) running `at_send` once the
    /// frame is queued for the input writer: a frame refused here before that
    /// never runs it.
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
    /// Submit a generation tagged with its cache owner on a worker that accepts the field.
    pub async fn submit_with_cache_session(
        &self,
        request: <TokenSpeedProtocol as EngineProtocol>::Request,
        session_id: &str,
    ) -> Result<TokenSpeedStream> {
        self.submit_with_cache_session_at_send(request, session_id, &mut || ())
            .await
    }

    /// [`submit_with_cache_session`](Self::submit_with_cache_session) running
    /// `at_send` once the request's frame is queued for the input writer.
    pub async fn submit_with_cache_session_at_send(
        &self,
        request: <TokenSpeedProtocol as EngineProtocol>::Request,
        session_id: &str,
        at_send: AtSend<'_>,
    ) -> Result<TokenSpeedStream> {
        self.submit_encoded(request, Vec::new(), false, at_send, |req, _, engine| {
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

    /// Enqueue a control call before any subsequent submit, without waiting
    /// for the engine on the caller's path. The returned future observes the
    /// engine's reply; dropping it retires the registration.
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
    /// Transfer a queued Add and its output registration to a native resource
    /// owner. Writer failure reaches that stream; it never manufactures native
    /// completion. Only callers that retain it until safe termination may use
    /// this path. Legacy submit keeps its original send-window rollback.
    pub async fn submit_owned(
        &self,
        request: <SglangProtocol as EngineProtocol>::Request,
    ) -> Result<RequestStream<SglangProtocol>> {
        self.submit_inner(request, Vec::new(), true).await
    }

    /// Queue cancellation behind Add without retiring its terminal observer.
    /// Controls bypass Add admission but retain the transport's FIFO and memory
    /// budget. A successful enqueue is not a native release acknowledgement.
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
    /// Run `method(*args)` on one rank and return its result (vLLM's
    /// `AsyncMPClient._call_utility_async`; the SGLang plugin's control
    /// call): the protocol frames the call and the reply resolves by call id.
    /// Waits at most `timeout`; the engine still runs a call whose reply comes
    /// late, that reply is just dropped. A protocol without control messages
    /// answers [`Error::UtilityUnsupported`] without touching the wire.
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

/// Removes a utility call's registry entry once its caller stops waiting.
struct PendingUtilityCall<P: EngineProtocol> {
    inner: Arc<ClientInner<P>>,
    call_id: i64,
    receiver: oneshot::Receiver<Result<OpaqueValue>>,
}

impl<P: EngineProtocol> PendingUtilityCall<P> {
    async fn reply(mut self, method: &str, timeout: Duration) -> Result<OpaqueValue> {
        match tokio::time::timeout(timeout, &mut self.receiver).await {
            Ok(Ok(outcome)) => outcome,
            // The registry closed and dropped the sender without an error item.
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

/// How long a caller waits for local zeromq admission of one request on the
/// input socket. A healthy engine drains its input continuously; a frame not
/// accepted in this window is behind input the engine is not reading, and the
/// caller's request fails with [`Error::EngineInputBlocked`] while the frame
/// stays queued for the engine's return (see [`ClientInner::send_to_engine`]).
/// The client itself stays up: its death is decided on the output side.
const ENGINE_SEND_TIMEOUT: Duration = Duration::from_secs(10);

/// If the engine has had requests in flight for this long, in total, since its
/// last output (one request's whole window, or a run of shorter ones it read
/// and never answered, with no window-long idle spell between them), with
/// nothing pending prefill, the dispatcher treats it as dead. A hard engine
/// death (SIGKILL/OOM) sends no `ENGINE_CORE_DEAD` sentinel, and a bound PULL
/// socket never errors when its PUSH peer vanishes. Input monitoring catches
/// disconnects, while silence also catches a connected engine that stalls.
/// Generous so a slow first token never trips it, while still bounding an
/// otherwise infinite hang.
///
/// The window is counted past the engine's prefill work in hand: the prompt
/// tokens it is handed queue up as work at [`ENGINE_PREFILL_TOKENS_PER_SEC`]
/// ([`Client::set_prefill_tokens_per_sec`]), and only the silence past that
/// work counts. A wire that reports every scheduler step is never silent
/// through a prefill; one that carries token batches only says nothing until
/// a prompt's first token, and a batch of million-token prompts is silent for
/// as long as their prefill takes, which no fixed window covers. A sign of
/// progress a caller reports from outside the wire, a KV-event batch the
/// engine published, ends the silence as an output does
/// ([`Client::note_progress`]):
/// a chunked prefill stores its blocks chunk by chunk, so an engine whose
/// publisher is on is not silent through one. Both figures are per client
/// ([`Client::set_silence_death_timeout`]); neither removes the watchdog:
/// without it a killed engine hangs its requests forever.
pub const ENGINE_SILENCE_DEATH_TIMEOUT: Duration = Duration::from_secs(300);

/// `at + after`, or an instant that never comes when the sum does not fit
/// (a window or an allowance of thousands of years means "no bound", not a
/// panic in the dispatcher).
fn deadline(at: Instant, after: Duration) -> Instant {
    at.checked_add(after).unwrap_or_else(far_future)
}

/// Thirty years out: past any deployment, within what every platform's
/// `Instant` holds.
fn far_future() -> Instant {
    Instant::now() + Duration::from_secs(30 * 365 * 24 * 60 * 60)
}

/// The prefill rate the silence watchdog allows the engine for the prompt
/// tokens pending prefill, by default: a bound on how slowly a healthy engine
/// may prefill, not an estimate of how fast it does. Deliberately low, a fifth
/// of the cold prior a gateway starts its own prefill allowance from (which it
/// then corrects by measuring; the connector measures nothing): at a million
/// tokens of context, attention costs many times what it does at a few
/// thousand, and chunked prefill interleaves a batch of such prompts so that
/// none of them produces a token until most of the batch is prefilled. The
/// cost of the guess is a slower verdict on a frozen engine, in proportion to
/// the prompt it was handed: 500 s per million pending prompt tokens on top of
/// the window, nothing with nothing pending.
pub const ENGINE_PREFILL_TOKENS_PER_SEC: u64 = 2_000;

/// How many times a lockstep group that drains while a prompt it was handed
/// is still unanswered is woken again on that prompt's behalf
/// (`ClientInner::observe_wave`, `RequestRegistry::take_rewake`). One round
/// covers the drain racing the submit's wake; the holder's input thread can
/// hand a large or slowly preprocessed add to its loop later still, past the
/// first finish-sync of the re-woken wave, and each wave the add is late
/// through costs one more. The cap keeps a prompt the holder never schedules
/// (an add the engine dropped while staying alive) to this many rounds of a
/// dummy wave before the group stays parked and the silence watchdog ends
/// it, as it did before the re-wake existed; each round's reports reset the
/// watchdog, so a larger cap defers that verdict by as many sync periods and
/// a smaller one gives up on a late add sooner.
const DRAIN_REWAKES_PER_PROMPT: u8 = 3;

/// How long local admission to a full zeromq peer queue may stall before the
/// engine is treated as dead. A pause the send window outlasts fails the
/// requests that arrive during it, and only them; a core that has read nothing
/// for this long is hung, not pausing, and the client closes so health checks
/// evict the worker. The input side's counterpart of the silence watchdog
/// above, with the same span, and like it independent of traffic: the output
/// watchdog needs requests in flight, which the requests a blocked input
/// failed are not.
const ENGINE_INPUT_DEATH_TIMEOUT: Duration = ENGINE_SILENCE_DEATH_TIMEOUT;

/// Default logical payload allowance for queued frames and the active writer.
const ENGINE_INPUT_RETAINED_BYTES: usize = 8usize.saturating_mul(1 << 30);

/// The bound on add-requests waiting behind a blocked input, in frames and in
/// payload bytes: once a send window has elapsed with a frame unaccepted, a
/// submission that would take the waiting add-requests past either is refused
/// at once instead of parking its payload for the death window (a gateway that
/// retries every send window would otherwise grow the queue for as long as the
/// engine does not read). A separate allowance with these same limits covers
/// payload references still owned by zeromq, including control messages. It
/// admits an oversized message only when empty. Codec/kernel buffers remain
/// outside these logical budgets; this is not an allocator/RSS limit. Control
/// frames bypass the waiting-Add limit but not the transport-owned allowance.
const ENGINE_INPUT_QUEUE_FRAMES: usize = 256;
const ENGINE_INPUT_QUEUE_BYTES: usize = 32 << 20;

/// Consecutive undecodable output messages tolerated before the client is
/// declared dead. One corrupt message is survivable, but an engine whose wire
/// schema this client cannot read never recovers: every dropped batch strands
/// the requests it carried, and the silence watchdog never fires because other
/// traffic keeps arriving. Failing those requests is strictly better than
/// hanging them.
const MAX_CONSECUTIVE_DECODE_ERRORS: u32 = 3;

/// The dispatcher's state between two arms of its loop ([`run_dispatcher`]):
/// the client it serves and the run of undecodable outputs. Each arm of the
/// loop is a method here, with the arm's statements in the arm's order; the
/// loop joins them with the silence watchdog they re-arm.
struct Dispatcher<P: EngineProtocol> {
    inner: Arc<ClientInner<P>>,
    /// Undecodable outputs in a row; a decoded batch starts the count over
    /// (see [`MAX_CONSECUTIVE_DECODE_ERRORS`]).
    consecutive_decode_errors: u32,
}

/// The silence watchdog's verdict at a tick ([`Dispatcher::watchdog_verdict`]).
enum Verdict {
    /// The engine is idle or its silence is explained: tick again at this
    /// instant.
    Keep(Instant),
    /// A whole window of unexplained silence: the in-flight requests are
    /// failed and the dispatcher ends.
    Dead,
}

impl<P: EngineProtocol> Dispatcher<P> {
    /// A busy period began. The engine has what is left of a window of
    /// unexplained silence to answer in, past its prefill work in hand, not a
    /// whole one: a tick that landed in the gap before this period waited a
    /// whole window, and the sum of the periods before it must not be waited
    /// out again. Returns the watchdog's next tick.
    fn arm_window(&self, now: Instant) -> Instant {
        self.inner.registry.lock().next_tick(now)
    }

    /// The engine sent something, a batch or bytes this client cannot read:
    /// its silence ends at `now`. Returns the watchdog's next tick.
    fn output_seen(&self, now: Instant) -> Instant {
        let mut registry = self.inner.registry.lock();
        registry.output_seen(now);
        registry.next_tick(now)
    }

    /// Route a decoded batch: the rank's load and wave event to the client,
    /// a utility reply to its caller, every output to its request's stream,
    /// and the finished requests out of the registry and the rank's in-flight
    /// set. Returns the watchdog's next tick, counted from the end of the
    /// prefill work the batch left pending.
    fn route_batch(&mut self, batch: EngineBatch<P::Output>, received_at: Instant) -> Instant {
        self.consecutive_decode_errors = 0;
        let inner = &self.inner;
        inner.note_output();
        // A batch with neither outputs nor finished requests is a stats-only
        // step report when it carries a load tail (the engine's wire reports
        // every step); without one it is the engine's bare liveness signal
        // (a scheduler answering a health probe it could not queue): an
        // output like any other, and no step report.
        if batch.outputs.is_empty() && batch.finished_request_ids.is_empty() && batch.load.is_some()
        {
            inner.steps_reported.store(true, Ordering::Relaxed);
        }
        let kv_transfer = batch
            .kv_transfer
            .filter(|_| inner.kv_transfer_wanted.load(Ordering::Relaxed));
        let cache_hits = batch
            .cache_hits
            .filter(|_| inner.cache_hits_wanted.load(Ordering::Relaxed));
        let raw_counts = batch.load.map(|load| (load.num_running, load.num_waiting));
        // Only connected engines own entries in `routing.load`, `kv_transfer`,
        // `cache_hits` and `ranks`, keeping every per-rank map bounded by
        // connected ranks.
        let held = inner
            .engines
            .iter()
            .any(|engine| engine.engine_id.engine_index() == Some(batch.engine_index));
        if batch.load.is_some() || kv_transfer.is_some() || cache_hits.is_some() {
            if held {
                let mut routing = inner.routing.lock();
                if let Some(load) = batch.load {
                    if let Some(rank) = routing.ranks.get_mut(&batch.engine_index) {
                        if load.num_running > 0 || load.num_waiting > 0 {
                            rank.idle = Idle::Unknown;
                            rank.last_idle_report = None;
                        }
                    }
                    routing.load.insert(
                        batch.engine_index,
                        ReceivedLoad {
                            load,
                            received_at: received_at.into_std(),
                        },
                    );
                }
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
                    "report for an index no engine holds; dropping"
                );
            }
        }
        if let Some(event) = batch.wave {
            inner.observe_wave(event, batch.engine_index);
        }
        // Unique id -> (normal completion, successful KV handoff).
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
        // Release finished ids and inspect nonterminal outputs by borrow (zero
        // allocation on streaming batches) before routing outputs and dropping
        // the registry guard. Lock order matches `watchdog_verdict` (`registry`
        // -> `routing`).
        inner.release_finished(
            BatchAccounting {
                engine_index: batch.engine_index,
                held,
                raw_counts,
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
        // The work in hand is what the batch left pending; the watchdog counts
        // from its end.
        registry.work_resumes(now);
        let next = registry.next_tick(now);
        drop(registry);
        if held && raw_counts.is_some() {
            inner.load_changed.send_replace(());
        }
        inner.loads_moved();
        next
    }

    /// The output loop reported an error. A transport failure or the dead
    /// sentinel ends the client at once. A single undecodable output is
    /// non-fatal; a run of [`MAX_CONSECUTIVE_DECODE_ERRORS`] means this client
    /// cannot read the engine, so it fails the in-flight requests rather than
    /// silently drop every output they wait for. `Break` once they are failed
    /// and the dispatcher ends.
    fn output_error(&mut self, error: Error) -> ControlFlow<()> {
        if matches!(error, Error::EngineCoreDead | Error::Transport(_)) {
            warn!(%error, "engine transport failed; failing all in-flight requests");
            self.fail_all(error);
            return ControlFlow::Break(());
        }
        self.consecutive_decode_errors += 1;
        if self.consecutive_decode_errors >= MAX_CONSECUTIVE_DECODE_ERRORS {
            warn!(
                %error,
                consecutive_decode_errors = self.consecutive_decode_errors,
                "engine output undecodable repeatedly; failing all in-flight requests"
            );
            // The requests in flight get a fixed text: the decode error names
            // what the last message held, which belongs to the log alone.
            self.fail_all(Error::Decode {
                target_type: "engine output",
                message: format!(
                    "{} consecutive output messages undecodable",
                    self.consecutive_decode_errors
                ),
            });
            return ControlFlow::Break(());
        }
        warn!(%error, "ignoring undecodable engine output");
        ControlFlow::Continue(())
    }

    /// A dropped stream's abort: retire the request here and forward the
    /// abort to its engine. Queued, never awaited: the frame goes out in order
    /// behind whatever the engine has not read yet, while the loop keeps
    /// routing the output of every rank. The input writer reports a write
    /// that failed.
    fn forward_abort(&self, engine_id: EngineId, request_id: String, attempt: u64) {
        if let Err(error) = self.inner.cancel_request(
            &engine_id,
            &request_id,
            Cancellation::StreamDropped(attempt),
        ) {
            warn!(%error, %request_id, "failed to queue abort");
        }
    }

    /// The watchdog's tick. The engine's unexplained silence is its in-flight
    /// time since its last output, past the prefill work it was handed, over
    /// the busy periods since. Short of a window it is a request still in its
    /// first step (one registered just before this tick, say) or a prefill
    /// still within its allowance; a whole window of it is a dead engine,
    /// however many requests it was spread over and whether or not one is in
    /// flight at this tick.
    fn watchdog_verdict(&self, now: Instant) -> Verdict {
        let mut registry = self.inner.registry.lock();
        let window = registry.silence_window;
        if registry.requests.is_empty() && registry.unanswered_before < window {
            // Idle, the busy periods since the last output short of a window:
            // silence is expected, keep waiting. The next busy period re-arms
            // this tick for what is left of the window (`busy_started`), so a
            // whole one here defers nothing.
            return Verdict::Keep(now + window);
        }
        let unexplained = registry.unexplained_for(now);
        if unexplained < window {
            return Verdict::Keep(registry.next_tick(now));
        }
        self.inner.routing.lock().ranks.clear();
        warn!(
            prefill_pending_tokens = registry.prefill_pending_tokens(),
            "no engine output through {unexplained:?} of in-flight requests past \
             the prefill allowance for the prompt it was handed (the window: \
             {window:?}); treating engine as dead"
        );
        registry.fail_all(Arc::new(Error::EngineCoreDead));
        drop(registry);
        self.inner.loads_moved();
        self.inner.load_changed.send_replace(());
        Verdict::Dead
    }

    /// The output stream ended: the output loop is gone, and with it every
    /// answer the in-flight requests wait for.
    fn stream_ended(&self) {
        self.fail_all(Error::ClientClosed {
            message: "engine output stream ended".to_string(),
        });
    }

    /// Fail every in-flight request and pending utility call with `error`
    /// ([`ClientInner::fail_in_flight`]).
    fn fail_all(&self, error: Error) {
        self.inner.fail_in_flight(Arc::new(error));
    }
}

/// Route decoded outputs to per-request streams and forward auto-abort requests
/// to their engines. Runs until the output channel closes or the engine dies.
async fn run_dispatcher<P: EngineProtocol>(
    mut out_rx: mpsc::Receiver<(Instant, Result<EngineBatch<P::Output>>)>,
    mut abort_rx: mpsc::UnboundedReceiver<(EngineId, String, u64)>,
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
                if let Some((engine_id, request_id, attempt)) = abort {
                    dispatcher.forward_abort(engine_id, request_id, attempt);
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

/// Admit frames to zeromq's local peer queue in FIFO order. Accepted frames
/// can remain in its background writer after this task or the client stops.
/// The input-death timeout bounds stalled admission to a full peer queue;
/// the input monitor separately detects asynchronous transport failures.
async fn run_input_writer<P: EngineProtocol>(
    mut input_send: RouterSendHalf,
    mut frames: mpsc::UnboundedReceiver<InputFrame>,
    inner: Arc<ClientInner<P>>,
) {
    while let Some(frame) = frames.recv().await {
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
        // Local queue admission resumed: an episode of refusals is over, once
        // no add waits behind the writes for a whole window either (an
        // input that accepts, but slower than the adds come, stays blocked).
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
            // A caller that stopped waiting has failed its request already; a
            // write that then failed is still an operator's business.
            Some(done) => {
                if let Err(Err(error)) = done.send(result) {
                    warn!(%error, "engine input write failed after its caller stopped waiting");
                }
            }
            None => {
                if let Err(error) = result {
                    warn!(%error, "failed to write an owned request or queued control");
                    if matches!(error, Error::EngineCoreDead | Error::Transport(_)) {
                        // The socket to the engine is gone, and with it the way
                        // to stop the requests it holds: fail what is in flight,
                        // as the output side does on a transport failure.
                        inner.fail_in_flight(Arc::new(error));
                        return;
                    }
                }
            }
        }
    }
}

/// What a submit holds for its request until it completes: the registry entry
/// and the engine's in-flight slot, with the add frame queued or delivered
/// once the send began. A submit that does not complete gives them back here
/// — explicitly on its failure paths, and from `Drop` when its caller stopped
/// polling it (the request's handler was cancelled while the frame waited for
/// the engine) — and, when the engine may hold or later read the add, aborts
/// the request on the engine so it is not served for nobody.
struct SubmitGuard<'a, P: EngineProtocol> {
    inner: &'a ClientInner<P>,
    engine_id: EngineId,
    request_id: String,
    attempt: u64,
    armed: bool,
}

impl<P: EngineProtocol> SubmitGuard<'_, P> {
    /// Give the entry and the slot back; `abort` when the engine may hold or
    /// later read the add frame.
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

    /// The submit completed: the stream takes the request over.
    fn complete(mut self) -> (EngineId, String) {
        self.armed = false;
        (self.engine_id.clone(), std::mem::take(&mut self.request_id))
    }
}

impl<P: EngineProtocol> Drop for SubmitGuard<'_, P> {
    fn drop(&mut self) {
        if self.armed {
            // Dropped at an await point, so the frame is queued or delivered.
            self.take_back(true);
        }
    }
}

/// Stream of outputs for one submitted request. Dropping it before the terminal
/// output aborts the request on the engine.
pub struct RequestStream<P: EngineProtocol> {
    /// Wire key for the drop event, even after the registration is gone.
    request_id: String,
    caller_id: Option<String>,
    engine_id: EngineId,
    attempt: u64,
    receiver: OutputReceiver<P::Output>,
    abort_tx: mpsc::UnboundedSender<(EngineId, String, u64)>,
    finished: bool,
}

impl<P: EngineProtocol> RequestStream<P> {
    /// The request id this stream tracks.
    pub fn request_id(&self) -> &str {
        self.caller_id.as_deref().unwrap_or(&self.request_id)
    }

    /// The data-parallel rank the request went to (the engine's index, see
    /// [`EngineId::engine_index`]); `None` for an engine whose identity
    /// names no index.
    pub fn engine_index(&self) -> Option<u32> {
        self.engine_id.engine_index()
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
            Poll::Ready(Some(Ok(output))) => {
                if output.finished() {
                    self.finished = true;
                }
                Poll::Ready(Some(Ok(output)))
            }
            Poll::Ready(Some(Err(error))) => {
                self.finished = true;
                Poll::Ready(Some(Err(error)))
            }
            // The sender was dropped without a terminal output — the client was
            // dropped out from under the stream, or the dispatcher stopped
            // tracking the request. Surface it as an error: a clean end here is
            // indistinguishable from a completed generation, and a truncated
            // response must not look complete to the caller.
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
            // Best-effort auto-abort; the dispatcher sends the Abort frame.
            let _ = self.abort_tx.send((
                self.engine_id.clone(),
                self.request_id.clone(),
                self.attempt,
            ));
        }
    }
}

#[cfg(test)]
mod tests;
