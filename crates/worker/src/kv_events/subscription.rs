//! The subscription task of one worker: connect, read the stream, reconnect
//! with backoff, hand the pushed load records on, say to the sink what the
//! stream brought, and say to it that the worker left.

use std::{
    collections::hash_map::RandomState,
    hash::{BuildHasher, Hasher},
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc, Weak,
    },
    time::{Duration, Instant},
};

use arc_swap::ArcSwap;
use futures::FutureExt as _;
use tokio::{
    sync::{oneshot, Semaphore},
    task::coop::cooperative,
};
use tracing::{debug, error, info, warn};

use super::{
    port::{BatchFacts, BatchOutcome, KvEventSink, ResyncReason, SnapshotChunk},
    roster::EngineRoster,
    stats::{kv_stream_error_slot, KvBatchDisposition, KvGapOutcome, KV_STREAM_ERRORS},
};
use crate::{
    common_proto::{kv_cache_event, EngineLoad, KvEventBatch, KvSnapshotChunk},
    connection::engine::{EngineConnection, LoadRecordStream},
    health::liveness,
    identity::{basic::Worker, endpoint::Endpoint},
    load::monitor::WorkerMonitor,
    metrics::writers::Metrics,
    registry::Generation,
    runtime::WorkerRuntime,
};

/// What a worker's stream is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SubscriptionKind {
    /// The worker's KV events to the sink, with the load records that ride
    /// them: a worker whose cache the host indexes.
    Events,
    /// The worker's load records alone
    /// (`SubscribeKvEventsRequest.loads_only`): a worker whose load the host
    /// reads and whose cache it does not index. A servicer that predates the
    /// field streams its events too; they are dropped.
    Loads,
}

/// A worker's place in a sink, as a host hands it to the worker's task: the
/// sink, and the worker's id in it.
pub type KvEventFeed<S> = (Arc<S>, <S as KvEventSink>::Id);

/// Where a load record pushed on a worker's event stream goes, as the
/// collector's streams hold it: the load monitor, or a sink of the host's
/// own. Such a sink takes the record as the monitor takes a poll, or drops
/// it. Held by this name, the sink brings nothing of the registry the load
/// monitor is built over.
///
/// The collector holds a sink weakly: its caller keeps the sink alive for
/// as long as records should reach it. A record that finds the sink gone
/// is dropped, and nothing counts it.
pub trait PushedLoadSink: Send + Sync {
    /// Take the record of `dp_rank` received at `received_at`
    /// ([`WorkerMonitor::apply_pushed_load`]).
    fn push_load(
        self: Arc<Self>,
        worker: &Arc<dyn Worker>,
        dp_rank: i32,
        record: &EngineLoad,
        received_at: Instant,
    );

    /// Clear prior width attestations when `worker`'s load stream connects
    /// ([`WorkerMonitor::reset_pushed_verification`]). A sink that forwards
    /// records to a monitor forwards this too; one that drops them does nothing.
    fn stream_connected(&self, worker: &Arc<dyn Worker>);
}

impl<G: Generation> PushedLoadSink for WorkerMonitor<G> {
    fn push_load(
        self: Arc<Self>,
        worker: &Arc<dyn Worker>,
        dp_rank: i32,
        record: &EngineLoad,
        received_at: Instant,
    ) {
        self.apply_pushed_load(worker, dp_rank, record, received_at);
    }

    fn stream_connected(&self, worker: &Arc<dyn Worker>) {
        self.reset_pushed_verification(worker);
    }
}

/// Initial reconnection delay after stream failure.
const INITIAL_RECONNECT_DELAY_MS: u64 = 100;

/// Resolves when the worker is heard from (see `WorkerRuntime::contact_wake`), or
/// never for a worker without a notifier.
async fn woken(wake: Option<&Arc<tokio::sync::Notify>>) {
    match wake {
        Some(notify) => notify.notified().await,
        None => std::future::pending().await,
    }
}

/// Take a contact noted before now (`notify_one` keeps one until it is
/// awaited), so that only a contact after this point ends a wait: a contact
/// from a stream that then failed says nothing about the worker now.
fn drain_contact(wake: Option<&Arc<tokio::sync::Notify>>) {
    if let Some(notify) = wake {
        let mut notified = std::pin::pin!(notify.notified());
        // Consumes a stored permit without waiting; a waiter it registered
        // instead goes away with the future.
        let _ = notified.as_mut().enable();
    }
}

/// How long a subscription call may take to answer with headers. A port that
/// accepts but does not serve yet (an engine still starting) hangs the call.
const SUBSCRIBE_DEADLINE: Duration = Duration::from_secs(2);

/// A contact with the worker while a subscription call is pending (a poll
/// answered, a probe passed) says the worker serves now: a call still without
/// an answer this long after the contact is abandoned and retried. A live
/// server answers in milliseconds, so the contacts of a healthy worker (every
/// token it streams is one) never cut a call short.
const SUBSCRIBE_RETRY_GRACE: Duration = Duration::from_millis(500);

/// The least a contact wake cuts a backoff wait to: a server that keeps
/// closing the stream of a worker that is otherwise talking must not be
/// hammered.
const RECONNECT_FLOOR: Duration = Duration::from_millis(INITIAL_RECONNECT_DELAY_MS);

/// Maximum backoff between subscription attempts. Kept short: a worker that
/// restarts is healthy again within a few seconds, and until the stream is
/// back the blocks it stores are invisible to the sink (the servicers resume
/// after the cursor and never resend them). A connect attempt is cheap.
const MAX_RECONNECT_DELAY_MS: u64 = 5_000;

/// A sink's removal of a worker can be CPU-bound and touch many blocks. Keep
/// it off Tokio workers and bound the removals that run at once during
/// fleet-wide drains.
pub const MAX_CONCURRENT_SINK_REMOVALS: usize = 4;
pub static SINK_REMOVAL_PERMITS: Semaphore = Semaphore::const_new(MAX_CONCURRENT_SINK_REMOVALS);

/// Result of processing a stream connection to completion.
enum StreamResult {
    /// Stream closed normally (server-side).
    Ended,
    /// Stream produced an error.
    Error(tonic::Status),
    /// Detected a gap in sequence numbers.
    GapDetected { expected: u64, received: u64 },
    /// A snapshot's count or next index did not match its opening chunk.
    MalformedSnapshot(SnapshotMismatch),
}

/// The opening chunk's count and the index the snapshot must carry next.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SnapshotProgress {
    count: u32,
    next_index: u32,
}

/// What a snapshot chunk was expected to continue and what arrived instead.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SnapshotMismatch {
    expected: Option<SnapshotProgress>,
    index: u32,
    count: u32,
}

/// The label a stream error is counted under: its gRPC status code.
fn error_class(code: tonic::Code) -> &'static str {
    KV_STREAM_ERRORS[kv_stream_error_slot(code)]
}

/// What a round of a worker's subscription asks the loop to do next.
enum Round {
    /// Start the next round at once.
    Again,
    /// Sleep the reconnect backoff first, then grow it.
    Backoff,
    /// The worker is leaving: end the task.
    Shutdown,
    /// The backend serves no KV events: end the task and say so.
    Unsupported,
    /// The backend's KV relay failed: fall back to loads until reconnect.
    RelayFailed,
}

/// How a subscribe call under its deadline came out.
enum Subscribed {
    /// The server answered with a stream.
    Stream(LoadRecordStream),
    /// The server refused, or did not answer within the deadline.
    Refused(tonic::Status),
    /// The worker was heard from on another path while the call hung; a
    /// fresh call will land.
    Contacted,
    /// The worker left while the call was pending.
    Shutdown,
}

/// How a stream was drained.
enum Drained {
    /// The stream ended as `result` says; `applied` is whether the sink took
    /// a batch of it.
    Ended { result: StreamResult, applied: bool },
    /// The worker left while the stream was open.
    Shutdown,
}

/// Per-subscriber seed mixed from process entropy and a monotonic counter, so
/// subscribers started together (in one process or across replicas) draw
/// independent reconnect waits.
fn random_seed() -> u64 {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let mut hasher = RandomState::new().build_hasher();
    hasher.write_u64(COUNTER.fetch_add(1, Ordering::Relaxed));
    hasher.finish()
}

/// One step of SplitMix64: full 2^64 period from any seed, including zero.
fn next_u64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Equal jitter: draw a wait in `[step_ms / 2, step_ms]` (inclusive) from a
/// uniform `u64`.
fn jittered_delay_ms(step_ms: u64, draw: u64) -> u64 {
    let floor = step_ms / 2;
    let span = step_ms - floor + 1;
    let offset = ((u128::from(draw) * u128::from(span)) >> 64) as u64;
    floor + offset
}

/// The reconnect backoff: each step doubles after a wait up to
/// [`MAX_RECONNECT_DELAY_MS`], and the wait slept at each step is drawn evenly
/// from `[step / 2, step]` so subscribers reconnecting after a shared failure
/// do not retry in lockstep. A stream that delivered a batch, or an explicit
/// reset, returns to the initial step.
pub(super) struct Backoff {
    step_ms: u64,
    delay_ms: u64,
    rng_state: u64,
}

impl Backoff {
    pub(super) fn new() -> Self {
        Self::with_seed(random_seed())
    }

    fn with_seed(seed: u64) -> Self {
        let mut backoff = Self {
            step_ms: INITIAL_RECONNECT_DELAY_MS,
            delay_ms: INITIAL_RECONNECT_DELAY_MS,
            rng_state: seed,
        };
        backoff.draw();
        backoff
    }

    fn draw(&mut self) {
        let sample = next_u64(&mut self.rng_state);
        self.delay_ms = jittered_delay_ms(self.step_ms, sample);
    }

    fn delay(&self) -> Duration {
        Duration::from_millis(self.delay_ms)
    }

    fn delay_ms(&self) -> u64 {
        self.delay_ms
    }

    #[cfg(test)]
    fn step_ms(&self) -> u64 {
        self.step_ms
    }

    fn grow(&mut self) {
        self.step_ms = self.step_ms.saturating_mul(2).min(MAX_RECONNECT_DELAY_MS);
        self.draw();
    }

    fn reset(&mut self) {
        self.step_ms = INITIAL_RECONNECT_DELAY_MS;
        self.draw();
    }
}

/// What a worker's stream feeds: a sink (its KV events, under the sink's id
/// for the worker, with the load records that ride them), or the worker
/// monitor alone (its load records, asked for with `loads_only`; a servicer
/// that predates the field streams its events too, which are dropped).
enum Role<'a, S: KvEventSink> {
    Index { sink: &'a S, id: S::Id },
    Loads,
}

impl<S: KvEventSink> Clone for Role<'_, S> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<S: KvEventSink> Copy for Role<'_, S> {}

impl<S: KvEventSink> Role<'_, S> {
    fn kind(self) -> SubscriptionKind {
        match self {
            Self::Index { .. } => SubscriptionKind::Events,
            Self::Loads => SubscriptionKind::Loads,
        }
    }

    /// The cursor to send when (re)subscribing: rank 0's last applied
    /// sequence as the sink holds it (the servicers replay rank 0's
    /// publisher), 0 where the sink has no cursor for it or the stream feeds
    /// no sink.
    fn resume_sequence(self) -> u64 {
        match self {
            Self::Index { sink, id } => sink.cursor(id, 0).map_or(0, |cursor| cursor.applied),
            Self::Loads => 0,
        }
    }
}

/// What one engine's subscription task holds for its whole life, borrowed by
/// every round: the carrier worker, its member roster, what its stream feeds
/// and its contact source.
struct WorkerSubscription<'a, S: KvEventSink> {
    worker: &'a Arc<dyn Worker>,
    worker_url: &'a str,
    roster: Arc<ArcSwap<EngineRoster>>,
    role: Role<'a, S>,
    model_id: &'a str,
    load_sink: Option<&'a Weak<dyn PushedLoadSink>>,
    wake: Option<&'a Arc<tokio::sync::Notify>>,
}

/// Sleep `delay`, unless the worker leaves first: `true` when it did. A
/// contact with the worker ends the sleep early, but never before
/// `RECONNECT_FLOOR`, and only one made after the sleep began: a contact
/// from a stream that then failed does not count.
async fn sleep_or_shutdown(
    delay: Duration,
    wake: Option<&Arc<tokio::sync::Notify>>,
    shutdown_rx: &mut oneshot::Receiver<()>,
) -> bool {
    drain_contact(wake);
    tokio::select! {
        () = tokio::time::sleep(delay) => false,
        () = async {
            tokio::time::sleep(delay.min(RECONNECT_FLOOR)).await;
            woken(wake).await;
        } => false,
        _ = &mut *shutdown_rx => true,
    }
}

/// Subscribe to the worker's KV events from `start_seq` (`Events`), or to
/// its load records alone (`Loads`), with `deadline` on the server's answer.
/// A live server answers a subscription with headers
/// at once; one that does not within the deadline is unreachable (a
/// half-open connection behind a partition), and must not hang the loop. A
/// contact with the worker on another path (a poll, a probe) while the call
/// hangs ends it after a grace period, so a fresh call lands; the worker's
/// removal ends it at once (without this arm a call that never answers,
/// retried at every contact, would keep the task alive past the removal).
async fn subscribe_with_deadline(
    backend_client: &dyn EngineConnection,
    start_seq: u64,
    kind: SubscriptionKind,
    dp_rank: Option<usize>,
    wake: Option<&Arc<tokio::sync::Notify>>,
    shutdown_rx: &mut oneshot::Receiver<()>,
    deadline: Duration,
) -> Subscribed {
    let call = async {
        match kind {
            SubscriptionKind::Events => backend_client
                .subscribe_kv_events(start_seq)
                .await
                .map(|stream| Box::pin(stream) as LoadRecordStream),
            SubscriptionKind::Loads => backend_client.subscribe_load_records_for(dp_rank).await,
        }
    };
    tokio::select! {
        attempt = tokio::time::timeout(deadline, call) => match attempt {
            Ok(Ok(stream)) => Subscribed::Stream(stream),
            Ok(Err(status)) => Subscribed::Refused(status),
            Err(_) => Subscribed::Refused(tonic::Status::unavailable(format!(
                "SubscribeKvEvents did not answer within {deadline:?}"
            ))),
        },
        () = async {
            woken(wake).await;
            tokio::time::sleep(SUBSCRIBE_RETRY_GRACE).await;
        } => Subscribed::Contacted,
        _ = &mut *shutdown_rx => Subscribed::Shutdown,
    }
}

/// The rounds of one worker's pushed stream, and the loop that runs them. It
/// keeps nothing: a subscription's state is its task's, and what a stream
/// brought is the sink's.
pub(super) struct Rounds;

impl Rounds {
    /// Tell the sink the worker left, when its subscription ends: on the
    /// blocking pool and under a fleet-wide bound, since the worker's blocks
    /// leave the sink's index inside the call.
    async fn remove_from_sink<S>(sink: Arc<S>, id: S::Id, worker_url: &str)
    where
        S: KvEventSink + 'static,
    {
        let Ok(permit) = SINK_REMOVAL_PERMITS.acquire().await else {
            error!(
                worker_url = %Endpoint::redacted_str(worker_url),
                "Index cleanup semaphore closed"
            );
            return;
        };
        let result = tokio::task::spawn_blocking(move || {
            let _permit = permit;
            sink.removed(id);
        })
        .await;

        if let Err(error) = result {
            error!(
                worker_url = %Endpoint::redacted_str(worker_url),
                %error,
                "Index worker cleanup task failed"
            );
        }
    }

    /// Main subscription loop for a single worker.
    ///
    /// With a `feed` (an events subscription: the sink and its id for the
    /// worker) it says to the sink what the stream brings and, on exit, that
    /// the worker left; without one it streams the worker's load records
    /// alone. Returns `true` when a failed-relay fallback disconnected and the
    /// caller should reopen events. A panic inside a round is an exit too: the
    /// sink hears that the worker left, then the panic goes on to the task that
    /// runs the loop.
    #[expect(
        clippy::too_many_arguments,
        reason = "subscription loop takes carrier, roster, feed, shutdown, load sink, and backoff"
    )]
    pub(super) async fn subscription_loop<S>(
        worker: Arc<dyn Worker>,
        worker_url: String,
        roster: Arc<ArcSwap<EngineRoster>>,
        feed: Option<KvEventFeed<S>>,
        model_id: String,
        shutdown_rx: &mut oneshot::Receiver<()>,
        load_sink: Option<Weak<dyn PushedLoadSink>>,
        backoff: &mut Backoff,
    ) -> bool
    where
        S: KvEventSink<Batch = KvEventBatch> + 'static,
    {
        let role = match &feed {
            Some((sink, id)) => Role::Index {
                sink: Arc::as_ref(sink),
                id: *id,
            },
            None => Role::Loads,
        };
        // A contact with the worker (a poll answered, a probe passed) ends the
        // reconnect backoff early: a worker that is back gets its stream back
        // at once instead of after the remaining delay.
        let wake = worker.runtime_state().map(|state| state.contact_wake());
        let subscription = WorkerSubscription {
            worker: &worker,
            worker_url: &worker_url,
            roster: Arc::clone(&roster),
            role,
            model_id: &model_id,
            load_sink: load_sink.as_ref(),
            wake: wake.as_ref(),
        };

        // A panic inside a round is held until the sink has heard that the
        // worker left: its blocks do not stay in the sink behind a task that
        // feeds it no more.
        let ended = std::panic::AssertUnwindSafe(Self::rounds_to_end(
            &subscription,
            shutdown_rx,
            backoff,
            true,
        ))
        .catch_unwind()
        .await;
        let events = feed.is_some();
        if let Some((sink, id)) = feed {
            Self::remove_from_sink(sink, id, &worker_url).await;
        }
        let end = match ended {
            Ok(end) => end,
            // On to the task that runs the loop, which reports it.
            Err(panic) => std::panic::resume_unwind(panic),
        };
        if !events {
            return false;
        }
        let retry_loads = match end {
            Round::Unsupported => true,
            Round::RelayFailed => false,
            _ => return false,
        };
        Self::set_unavailable(&worker, &worker_url, true);
        if load_sink.is_some() {
            let loads = WorkerSubscription::<S> {
                worker: &worker,
                worker_url: &worker_url,
                roster,
                role: Role::Loads,
                model_id: &model_id,
                load_sink: load_sink.as_ref(),
                wake: wake.as_ref(),
            };
            if retry_loads {
                backoff.reset();
            }
            return matches!(
                Self::rounds_to_end(&loads, shutdown_rx, backoff, retry_loads).await,
                Round::Backoff
            );
        }
        if !retry_loads && !sleep_or_shutdown(backoff.delay(), None, shutdown_rx).await {
            drain_contact(wake.as_ref());
            backoff.grow();
            return true;
        }
        false
    }

    /// Sync the unavailable gauge and runtime flag for a worker's events stream.
    fn set_unavailable(worker: &Arc<dyn Worker>, worker_url: &str, unavailable: bool) {
        Metrics::set_kv_events_unavailable(worker_url, unavailable);
        if let Some(state) = worker.runtime_state() {
            state.set_kv_events_unavailable(unavailable);
        }
    }

    /// Map terminal subscribe or mid-stream statuses (`UNIMPLEMENTED`, and
    /// `FAILED_PRECONDITION` on events) to their exit [`Round`]; `None` retries.
    fn classify_terminal_error<S: KvEventSink>(
        sub: &WorkerSubscription<'_, S>,
        e: &tonic::Status,
    ) -> Option<Round> {
        match e.code() {
            tonic::Code::Unimplemented => {
                match sub.role {
                    // One operator-facing warning carrying model and servicer reason.
                    Role::Index { .. } => warn!(
                        worker_url = %Endpoint::redacted_str(sub.worker_url),
                        model_id = sub.model_id,
                        reason = e.message(),
                        "Backend does not implement SubscribeKvEvents, \
                         disabling KV event subscription for this worker; \
                         cache-aware routing sees nothing of this worker's \
                         cache, and the model falls back to the approximate \
                         prefix tree only when no worker of it publishes \
                         events"
                    ),
                    Role::Loads => info!(
                        worker_url = %Endpoint::redacted_str(sub.worker_url),
                        "Backend does not implement SubscribeKvEvents, \
                         disabling the load stream for this worker; its load \
                         stays polled"
                    ),
                }
                Some(Round::Unsupported)
            }
            tonic::Code::FailedPrecondition if matches!(sub.role, Role::Index { .. }) => {
                let already_unavailable = sub
                    .worker
                    .runtime_state()
                    .and_then(|state| state.kv_event_totals())
                    .is_some_and(|totals| totals.unavailable);
                if already_unavailable {
                    debug!(
                        worker_url = %Endpoint::redacted_str(sub.worker_url),
                        model_id = sub.model_id,
                        reason = e.message(),
                        "KV event relay still failed after reopen"
                    );
                } else {
                    warn!(
                        worker_url = %Endpoint::redacted_str(sub.worker_url),
                        model_id = sub.model_id,
                        reason = e.message(),
                        "KV event relay failed, falling back to loads-only stream until \
                         reconnect; cache-aware routing sees nothing of this worker's \
                         cache until KV events recover, and the model falls back to the \
                         approximate prefix tree only when no worker of it publishes events"
                    );
                }
                Some(Round::RelayFailed)
            }
            _ => None,
        }
    }

    /// Run rounds until shutdown, terminal refusal (`Unsupported` or `RelayFailed`),
    /// or—when `retry_backoff` is `false`—a single backoff wait, returning `Backoff`
    /// so a failed-relay loads fallback hands back to reopen events.
    async fn rounds_to_end<S: KvEventSink<Batch = KvEventBatch>>(
        sub: &WorkerSubscription<'_, S>,
        shutdown_rx: &mut oneshot::Receiver<()>,
        backoff: &mut Backoff,
        retry_backoff: bool,
    ) -> Round {
        loop {
            if !matches!(
                shutdown_rx.try_recv(),
                Err(oneshot::error::TryRecvError::Empty)
            ) {
                return Round::Shutdown;
            }
            match Self::subscription_round(sub, backoff, shutdown_rx).await {
                Round::Again => {}
                Round::Backoff => {
                    if sleep_or_shutdown(backoff.delay(), sub.wake, shutdown_rx).await {
                        return Round::Shutdown;
                    }
                    backoff.grow();
                    if !retry_backoff {
                        return Round::Backoff;
                    }
                }
                end => return end,
            }
        }
    }

    /// One round of a worker's subscription: the engine connection, the
    /// subscribe call under its deadline, the stream drained to its end;
    /// returns what the loop does next.
    async fn subscription_round<S: KvEventSink<Batch = KvEventBatch>>(
        sub: &WorkerSubscription<'_, S>,
        backoff: &mut Backoff,
        shutdown_rx: &mut oneshot::Receiver<()>,
    ) -> Round {
        let worker_url = sub.worker_url;
        // The connect takes as long as the worker's transport lets it. The
        // worker's removal ends the wait at once, as it ends the subscribe
        // call and the backoff; the connect dropped here is made again for
        // the worker's next caller.
        let connected = tokio::select! {
            connected = sub.worker.engine_connection() => connected,
            _ = &mut *shutdown_rx => return Round::Shutdown,
        };
        let backend_client = match connected {
            Ok(Some(client)) => client,
            Ok(None) => {
                // HTTP workers are filtered in on_worker_added, so this should
                // be unreachable. Retry defensively rather than exiting and
                // leaving a stale entry in worker_handles.
                warn!(
                    worker_url = %Endpoint::redacted_str(worker_url),
                    delay_ms = backoff.delay_ms(),
                    "Worker has no backend client yet, retrying"
                );
                return Round::Backoff;
            }
            Err(e) => {
                warn!(
                    worker_url = %Endpoint::redacted_str(worker_url),
                    error = %e,
                    delay_ms = backoff.delay_ms(),
                    "Failed to get backend client, retrying"
                );
                return Round::Backoff;
            }
        };

        let start_seq = sub.role.resume_sequence();
        // Enable the load transition timeline on every member before opening a
        // load-carrying stream so even the first pushed record reconciles
        // against retained history.
        if sub.load_sink.and_then(Weak::upgrade).is_some() {
            for member in sub.roster.load().all() {
                member.enable_load_timeline();
            }
        }
        // The streams are the connection's own calls: one whose wire carries
        // none refuses them as unimplemented, and is read as an engine that
        // serves none.
        let dp_rank = sub.roster.load().single_dp_rank();
        let subscribed = subscribe_with_deadline(
            backend_client.as_ref(),
            start_seq,
            sub.role.kind(),
            dp_rank,
            sub.wake,
            shutdown_rx,
            SUBSCRIBE_DEADLINE,
        )
        .await;
        let stream = match subscribed {
            Subscribed::Stream(stream) => {
                info!(
                    worker_url = %Endpoint::redacted_str(worker_url),
                    start_seq,
                    "KV event stream connected"
                );
                Metrics::record_kv_event_subscription(worker_url);
                // Neither backoff nor liveness contact resets here: a connect
                // is no proof of a working stream (one that fails on its first
                // message would retry at the initial delay and clear an
                // unreachable veto); both wait for a delivered batch or record.
                if let Role::Index { sink, id } = sub.role {
                    Self::set_unavailable(sub.worker, worker_url, false);
                    sink.reconnected(id);
                }
                if let Some(sink) = sub.load_sink.and_then(Weak::upgrade) {
                    for member in sub.roster.load().all() {
                        sink.stream_connected(member);
                    }
                }
                stream
            }
            Subscribed::Contacted => return Round::Again,
            Subscribed::Shutdown => return Round::Shutdown,
            Subscribed::Refused(e) => {
                if let Some(round) = Self::classify_terminal_error(sub, &e) {
                    return round;
                }
                if e.code() == tonic::Code::OutOfRange {
                    warn!(
                        worker_url = %Endpoint::redacted_str(worker_url),
                        start_seq,
                        "KV event replay cursor expired; clearing worker state and requesting a current snapshot"
                    );
                    if let Role::Index { sink, id } = sub.role {
                        sink.resync(id, None, ResyncReason::OutOfRange);
                        if let Some(state) = sub.worker.runtime_state() {
                            state.record_kv_event_resync(ResyncReason::OutOfRange);
                        }
                    }
                    backoff.reset();
                    return Round::Again;
                }
                if liveness::is_connection_code(e.code()) {
                    for member in sub.roster.load().all() {
                        liveness::on_contact_failed(member, "kv subscribe");
                    }
                }
                warn!(
                    worker_url = %Endpoint::redacted_str(worker_url),
                    error = %e,
                    delay_ms = backoff.delay_ms(),
                    "Failed to subscribe to KV events, retrying"
                );
                return Round::Backoff;
            }
        };

        // The count and next index of a relay snapshot this stream is inside.
        let mut snapshot = None;
        let (result, applied) =
            match Self::drain_stream(sub, stream, &mut snapshot, shutdown_rx).await {
                Drained::Ended { result, applied } => (result, applied),
                Drained::Shutdown => return Round::Shutdown,
            };
        if applied && !matches!(&result, StreamResult::MalformedSnapshot(_)) {
            // The stream worked: its failure starts the backoff over.
            backoff.reset();
        }
        if snapshot.is_some() {
            if let Role::Index { sink, id } = sub.role {
                sink.resync(id, None, ResyncReason::SnapshotAbandoned);
                if let Some(state) = sub.worker.runtime_state() {
                    state.record_kv_event_resync(ResyncReason::SnapshotAbandoned);
                }
            }
            warn!(
                worker_url = %Endpoint::redacted_str(worker_url),
                "KV event stream ended during a relay snapshot; the next subscription \
                 starts over from zero"
            );
        }
        match result {
            StreamResult::Ended => {
                info!(
                    worker_url = %Endpoint::redacted_str(worker_url),
                    resume_from = sub.role.resume_sequence(),
                    delay_ms = backoff.delay_ms(),
                    "KV event stream ended, reconnecting"
                );
                // Backoff to avoid tight reconnect loop if server keeps
                // closing the stream cleanly (e.g., rolling connections).
                Round::Backoff
            }
            StreamResult::Error(e) => {
                Metrics::record_kv_event_stream_error(worker_url, error_class(e.code()));
                if let Some(state) = sub.worker.runtime_state() {
                    state.record_kv_event_stream_error(e.code());
                }
                if let Some(round) = Self::classify_terminal_error(sub, &e) {
                    return round;
                }
                if e.code() == tonic::Code::DataLoss {
                    warn!(
                        worker_url = %Endpoint::redacted_str(worker_url),
                        error = %e,
                        resume_from = sub.role.resume_sequence(),
                        "KV event subscriber fell behind; clearing worker state and requesting a current snapshot"
                    );
                    if let Role::Index { sink, id } = sub.role {
                        sink.resync(id, None, ResyncReason::DataLoss);
                        if let Some(state) = sub.worker.runtime_state() {
                            state.record_kv_event_resync(ResyncReason::DataLoss);
                        }
                    }
                    backoff.reset();
                    return Round::Again;
                }
                if liveness::is_connection_code(e.code()) {
                    for member in sub.roster.load().all() {
                        liveness::on_contact_failed(member, "kv stream");
                    }
                }
                warn!(
                    worker_url = %Endpoint::redacted_str(worker_url),
                    error = %e,
                    resume_from = sub.role.resume_sequence(),
                    delay_ms = backoff.delay_ms(),
                    "KV event stream error, reconnecting"
                );
                Round::Backoff
            }
            StreamResult::GapDetected { expected, received } => {
                warn!(
                    worker_url = %Endpoint::redacted_str(worker_url),
                    expected,
                    received,
                    "Sequence gap detected, reconnecting for replay from seq {expected}"
                );
                // No backoff: gap replay is a normal recovery path, and the
                // rank state asks for it once; if the server skips ahead
                // again the gap is settled instead of retried.
                Round::Again
            }
            StreamResult::MalformedSnapshot(SnapshotMismatch {
                expected,
                index,
                count,
            }) => {
                warn!(
                    worker_url = %Endpoint::redacted_str(worker_url),
                    expected_index = ?expected.map(|progress| progress.next_index),
                    expected_count = ?expected.map(|progress| progress.count),
                    received_index = index,
                    received_count = count,
                    "KV event stream sent a malformed relay snapshot; abandoning it, the next subscription starts over from zero"
                );
                if let Role::Index { sink, id } = sub.role {
                    sink.resync(id, None, ResyncReason::SnapshotAbandoned);
                    if let Some(state) = sub.worker.runtime_state() {
                        state.record_kv_event_resync(ResyncReason::SnapshotAbandoned);
                    }
                }
                Round::Backoff
            }
        }
    }

    /// Route a pushed load record to the engine's subscribed worker(s) matching
    /// `batch.dp_rank` in O(1), deferring sink upgrade and timestamping until a
    /// recipient matches.
    fn forward_record<S: KvEventSink>(
        sub: &WorkerSubscription<'_, S>,
        batch: &KvEventBatch,
        load: &EngineLoad,
    ) {
        let dp_rank = batch.dp_rank.unwrap_or(0);
        let roster = sub.roster.load();
        let mut resolved: Option<Option<(Arc<dyn PushedLoadSink>, Instant)>> = None;
        roster.for_rank(dp_rank, |worker| {
            liveness::on_contact(worker);
            let sink_and_at = resolved.get_or_insert_with(|| {
                sub.load_sink
                    .and_then(Weak::upgrade)
                    .map(|sink| (sink, Instant::now()))
            });
            if let Some((sink, received_at)) = sink_and_at {
                Arc::clone(sink).push_load(worker, dp_rank, load, *received_at);
            }
        });
    }

    /// Drain `stream` to its end: on an events subscription each batch goes
    /// to the sink (a batch the sink took is the stream working, and a
    /// contact with the worker) and each batch's load record is forwarded;
    /// on a loads-only one every batch is the stream working, its record
    /// forwarded and its events, if any, dropped. `snapshot` is left at the
    /// opening count and next index of a relay snapshot the stream ended inside.
    /// The worker's removal ends the stream at once.
    async fn drain_stream<S: KvEventSink<Batch = KvEventBatch>>(
        sub: &WorkerSubscription<'_, S>,
        stream: impl futures::Stream<Item = Result<KvEventBatch, tonic::Status>> + Unpin,
        snapshot: &mut Option<SnapshotProgress>,
        shutdown_rx: &mut oneshot::Receiver<()>,
    ) -> Drained {
        let mut applied = false;
        let runtime = sub.worker.runtime_state();
        let on_load =
            |batch: &KvEventBatch, load: &EngineLoad| Self::forward_record(sub, batch, load);
        let result = match sub.role {
            Role::Index { sink, id } => {
                let on_batch = |rank: u16| {
                    applied = true;
                    let roster = sub.roster.load();
                    if !roster.for_rank(i32::from(rank), liveness::on_contact) {
                        liveness::on_contact(sub.worker);
                    }
                };
                tokio::select! {
                    result = Self::process_stream(
                        stream, runtime.as_deref(), sub.worker_url, sink, id, snapshot, on_batch, on_load,
                    ) => result,
                    _ = &mut *shutdown_rx => return Drained::Shutdown,
                }
            }
            Role::Loads => {
                let on_batch = |_: &KvEventBatch| applied = true;
                tokio::select! {
                    result = Self::process_records(
                        stream, runtime.as_deref(), sub.worker_url, on_batch, on_load,
                    ) => result,
                    _ = &mut *shutdown_rx => return Drained::Shutdown,
                }
            }
        };
        Drained::Ended { result, applied }
    }

    /// Drain a loads-only stream: every record to `on_load`; a batch of
    /// events (a servicer that predates `loads_only`) is dropped, counted
    /// `not_indexed`. Nothing is admitted and no gap is looked for: the
    /// stream has no cursor.
    async fn process_records(
        mut stream: impl futures::Stream<Item = Result<KvEventBatch, tonic::Status>> + Unpin,
        runtime: Option<&WorkerRuntime>,
        worker_url: &str,
        mut on_batch: impl FnMut(&KvEventBatch),
        mut on_load: impl FnMut(&KvEventBatch, &EngineLoad),
    ) -> StreamResult {
        use futures::StreamExt;

        // A read takes one unit of its task's budget, as a read of a channel
        // of the runtime does: a stream whose batches stand ready gives its
        // thread back when the budget is spent.
        while let Some(result) = cooperative(stream.next()).await {
            let batch = match result {
                Ok(batch) => batch,
                Err(e) => return StreamResult::Error(e),
            };
            on_batch(&batch);
            if let Some(load) = &batch.load {
                on_load(&batch, load);
            }
            let disposition = if Self::is_load_only(&batch) {
                KvBatchDisposition::LoadOnly
            } else {
                KvBatchDisposition::NotIndexed
            };
            Metrics::record_kv_event_batch(worker_url, disposition.as_str());
            if let Some(state) = runtime {
                state.record_kv_event_batch(disposition);
            }
        }

        StreamResult::Ended
    }

    /// Process batches from a single stream connection: every batch that is
    /// more than a load record goes to the sink with its rank and its header
    /// facts, a snapshot's start said ahead of its first chunk; a batch whose
    /// rank fits none goes to no sink, and the first such batch of the stream
    /// is said to the operator. A batch the sink took is `on_batch`'s;
    /// a gap ends the stream, for a replay.
    #[expect(
        clippy::too_many_arguments,
        reason = "stream loop passes runtime stats handle alongside sink and callbacks"
    )]
    async fn process_stream<S: KvEventSink<Batch = KvEventBatch>>(
        mut stream: impl futures::Stream<Item = Result<KvEventBatch, tonic::Status>> + Unpin,
        runtime: Option<&WorkerRuntime>,
        worker_url: &str,
        sink: &S,
        id: S::Id,
        snapshot: &mut Option<SnapshotProgress>,
        mut on_batch: impl FnMut(u16),
        mut on_load: impl FnMut(&KvEventBatch, &EngineLoad),
    ) -> StreamResult {
        use futures::StreamExt;

        // One line a stream, however many of its batches carry such a rank.
        let mut misfit_rank_said = false;
        // The read takes one unit of the task's budget, as in
        // `process_records`.
        while let Some(result) = cooperative(stream.next()).await {
            let batch = match result {
                Ok(batch) => batch,
                Err(e) => return StreamResult::Error(e),
            };
            if let Some(load) = &batch.load {
                on_load(&batch, load);
                if Self::is_load_only(&batch) {
                    Metrics::record_kv_event_batch(
                        worker_url,
                        KvBatchDisposition::LoadOnly.as_str(),
                    );
                    if let Some(state) = runtime {
                        state.record_kv_event_batch(KvBatchDisposition::LoadOnly);
                    }
                    continue;
                }
            }
            // A rank that fits no `u16` is no rank of an engine: its batch
            // goes to no sink, as a load record of a negative rank goes to
            // no monitor.
            let Some(rank) = batch_rank(&batch) else {
                if !misfit_rank_said {
                    misfit_rank_said = true;
                    warn!(
                        worker_url = %Endpoint::redacted_str(worker_url),
                        dp_rank = ?batch.dp_rank,
                        "KV event batch with a data-parallel rank that fits no rank; \
                         this stream's batches of such a rank are dropped"
                    );
                }
                Metrics::record_kv_event_batch(worker_url, KvBatchDisposition::NotIndexed.as_str());
                if let Some(state) = runtime {
                    state.record_kv_event_batch(KvBatchDisposition::NotIndexed);
                }
                continue;
            };
            if let Some(chunk) = &batch.snapshot {
                match count_snapshot_chunk(snapshot, chunk) {
                    Ok(true) => {
                        sink.resync(id, None, ResyncReason::Snapshot);
                        if let Some(state) = runtime {
                            state.record_kv_event_resync(ResyncReason::Snapshot);
                        }
                    }
                    Ok(false) => {}
                    Err(mismatch) => {
                        *snapshot = None;
                        return StreamResult::MalformedSnapshot(mismatch);
                    }
                }
            }
            match admit_batch(sink, id, rank, &batch) {
                BatchOutcome::Applied => {
                    on_batch(rank);
                    if let Some(state) = runtime {
                        let disposition = if batch.snapshot.is_some() {
                            KvBatchDisposition::Snapshot
                        } else {
                            KvBatchDisposition::Applied
                        };
                        state.record_kv_event_batch(disposition);
                    }
                }
                BatchOutcome::Skipped => {}
                BatchOutcome::Gap { expected, received } => {
                    if let Some(state) = runtime {
                        state.record_kv_event_gap(KvGapOutcome::ReplayRequested, 0);
                    }
                    return StreamResult::GapDetected { expected, received };
                }
            }
        }

        StreamResult::Ended
    }

    /// A batch that carries only a load record (`EngineLoad.load_only`): no
    /// events, the last sequence repeated; it never enters admission.
    fn is_load_only(batch: &KvEventBatch) -> bool {
        batch.load.as_ref().is_some_and(|load| load.load_only)
    }
}

/// The header facts of a batch, as a sink's cursor reads them.
pub fn batch_facts(batch: &KvEventBatch) -> BatchFacts {
    BatchFacts {
        sequence: batch.sequence_number,
        clears: batch.events.iter().any(|event| {
            matches!(&event.data, Some(kv_cache_event::Data::Cleared(cleared)) if cleared.ownership.is_none())
        }),
        snapshot: batch.snapshot.as_ref().map(|chunk| SnapshotChunk {
            unknown_before: chunk.unknown_before > 0,
        }),
    }
}

/// The rank a batch names, 0 for a batch that names none; `None` for a rank
/// that fits no `u16`, which is no rank of an engine.
pub fn batch_rank(batch: &KvEventBatch) -> Option<u16> {
    batch
        .dp_rank
        .map_or(Some(0), |rank| u16::try_from(rank).ok())
}

/// The steps of one batch past which the sink admits it in a blocking
/// section of the runtime, a step an event and a step a block the event
/// names. A sink walks a batch in one synchronous call that takes time by
/// its steps: past this count the tasks queued on the thread go on on
/// another thread meanwhile.
const BLOCKING_ADMIT_STEPS: usize = 32_768;

/// Whether a sink's walk of `batch` takes more than `limit` steps, counted
/// no further than the answer needs.
fn takes_more_steps_than(batch: &KvEventBatch, limit: usize) -> bool {
    let mut steps = 0_usize;
    batch.events.iter().any(|event| {
        let blocks = match &event.data {
            Some(kv_cache_event::Data::Stored(stored)) => stored.blocks.len(),
            Some(kv_cache_event::Data::Removed(removed)) => removed.block_hashes.len(),
            Some(kv_cache_event::Data::Cleared(_)) | None => 0,
        };
        steps = steps.saturating_add(1).saturating_add(blocks);
        steps > limit
    })
}

/// Hand `batch` to the sink and return its answer: the call, its order
/// among the batches and what the sink is told are those of a plain call. A
/// batch of more than [`BLOCKING_ADMIT_STEPS`] steps is admitted in a
/// blocking section where the runtime has worker threads to take the tasks
/// of this one; a runtime of one thread has none and admits in place.
/// The loop that calls this runs as a spawned task of the runtime: on a
/// runtime with worker threads one of them polls it, and there a blocking
/// section is allowed.
fn admit_batch<S: KvEventSink<Batch = KvEventBatch>>(
    sink: &S,
    id: S::Id,
    rank: u16,
    batch: &KvEventBatch,
) -> BatchOutcome {
    use tokio::runtime::{Handle, RuntimeFlavor};

    let facts = batch_facts(batch);
    let hands_on = takes_more_steps_than(batch, BLOCKING_ADMIT_STEPS)
        && Handle::try_current()
            .is_ok_and(|runtime| runtime.runtime_flavor() == RuntimeFlavor::MultiThread);
    if hands_on {
        tokio::task::block_in_place(|| sink.admit(id, rank, facts, batch))
    } else {
        sink.admit(id, rank, facts, batch)
    }
}

/// Count one chunk of a relay snapshot on its stream. An opening chunk has a
/// nonzero count and index zero, and starts over any open snapshot; its later
/// chunks keep that count and carry exactly increasing indices. The last chunk
/// closes the snapshot. A stream that ends with a snapshot open has brought a
/// partial live set, which the collector says to the sink. Returns whether the
/// chunk opened a snapshot, or an error when it does not continue a
/// well-formed snapshot.
fn count_snapshot_chunk(
    open: &mut Option<SnapshotProgress>,
    chunk: &KvSnapshotChunk,
) -> Result<bool, SnapshotMismatch> {
    match *open {
        _ if chunk.index == 0 && chunk.count > 0 => {
            *open = (chunk.count > 1).then_some(SnapshotProgress {
                count: chunk.count,
                next_index: 1,
            });
            Ok(true)
        }
        Some(progress) if chunk.count == progress.count && chunk.index == progress.next_index => {
            let next_index = progress.next_index + 1;
            *open = (next_index < progress.count).then_some(SnapshotProgress {
                count: progress.count,
                next_index,
            });
            Ok(false)
        }
        expected => Err(SnapshotMismatch {
            expected,
            index: chunk.index,
            count: chunk.count,
        }),
    }
}

#[cfg(test)]
mod tests {
    mod contact_tests;
    mod fallback_tests;

    use std::sync::Mutex;

    use tonic::Status;
    use tracing_test::traced_test;

    use super::{super::port::KvCursor, *};
    use crate::{
        common_proto as common,
        connection::engine::{AdminAnswer, EngineConnector, HealthAnswer, ZmqLink},
        identity::basic::{ConnectionMode, StallReason},
        test_support::{
            no_health_check, BasicWorkerBuilder, LoadReaders, Script, ScriptedEngine,
            WorkerMonitor, WorkerRegistry,
        },
        worker::{ProfileOptions, RuntimeType, WorkerLoadResponse, WorkerType},
    };

    /// Where the cases' workers stand, by name alone: nothing dials it.
    const URL: &str = "grpc://w1:9000";

    /// A scripted engine and a gRPC worker connected to it.
    fn connected(script: Script) -> (Arc<dyn Worker>, Arc<ScriptedEngine>) {
        let engine = Arc::new(ScriptedEngine::new(script));
        (engine.worker(URL), engine)
    }

    /// A stream that fails on its first message, as a server's does whose
    /// first message the client cannot decode.
    fn first_message_fails() -> Script {
        Script::Stream(vec![Err(Status::out_of_range(
            "the first message is larger than the decode limit",
        ))])
    }

    /// The loop of `worker` over a recording sink, as a host's task runs it,
    /// with the sender that ends it as the worker's removal does.
    fn spawned_loop(
        worker: &Arc<dyn Worker>,
    ) -> (tokio::task::JoinHandle<()>, oneshot::Sender<()>) {
        let (leave, mut leaving) = oneshot::channel();
        let worker = Arc::clone(worker);
        #[expect(
            clippy::disallowed_methods,
            reason = "the case ends the loop and awaits its task"
        )]
        let task = tokio::spawn(async move {
            let mut backoff = Backoff::new();
            let url = worker.url().to_string();
            let roster = EngineRoster::single_cell(&worker);
            Rounds::subscription_loop(
                worker,
                url,
                roster,
                Some((Arc::new(Said::default()), 7)),
                "m".to_string(),
                &mut leaving,
                None,
                &mut backoff,
            )
            .await;
        });
        (task, leave)
    }

    /// A sink that keeps what the collector said to it, in order, and
    /// answers from a script: every batch taken, the cursor at `applied`.
    #[derive(Default)]
    struct Said {
        calls: Mutex<Vec<String>>,
        applied: u64,
        /// Panics inside `admit`, once the call is noted.
        admit_panics: bool,
        /// Runs inside `admit`, once the call is noted.
        in_admit: Option<Box<dyn Fn() + Send + Sync>>,
    }

    impl Said {
        fn note(&self, call: String) {
            self.calls.lock().unwrap().push(call);
        }

        fn calls(&self) -> Vec<String> {
            self.calls.lock().unwrap().clone()
        }
    }

    impl KvEventSink for Said {
        type Batch = KvEventBatch;
        type Id = u8;

        fn admit(&self, id: u8, rank: u16, facts: BatchFacts, _: &KvEventBatch) -> BatchOutcome {
            let chunk = if facts.snapshot.is_some() {
                " chunk"
            } else {
                ""
            };
            self.note(format!(
                "admit {id} rank {rank} seq {}{chunk}",
                facts.sequence
            ));
            assert!(!self.admit_panics, "the sink panics inside admit");
            if let Some(in_admit) = &self.in_admit {
                in_admit();
            }
            BatchOutcome::Applied
        }

        fn reconnected(&self, id: u8) {
            self.note(format!("reconnected {id}"));
        }

        fn resync(&self, id: u8, rank: Option<u16>, reason: ResyncReason) {
            self.note(format!("resync {id} {rank:?} {}", reason.as_str()));
        }

        fn cursor(&self, id: u8, rank: u16) -> Option<KvCursor> {
            self.note(format!("cursor {id} rank {rank}"));
            Some(KvCursor {
                applied: self.applied,
                ..KvCursor::default()
            })
        }

        fn removed(&self, id: u8) {
            self.note(format!("removed {id}"));
        }

        fn block_size(&self, _: &str) -> Option<u32> {
            None
        }

        fn set_block_size(&self, _: &str, _: u32) {}
    }

    /// One batch of stored events, one block per event, `(hash, block_size)` each.
    fn stored_batch(blocks: &[(i64, usize)]) -> KvEventBatch {
        KvEventBatch {
            sequence_number: 1,
            events: blocks
                .iter()
                .map(|&(hash, block_size)| common::KvCacheEvent {
                    event_id: hash as u64,
                    data: Some(kv_cache_event::Data::Stored(common::KvBlocksStored {
                        blocks: vec![common::KvBlock {
                            block_hash: hash,
                            token_ids: (0..block_size as u32).collect(),
                            block_size: block_size as i32,
                            ..Default::default()
                        }],
                        ..Default::default()
                    })),
                })
                .collect(),
            ..Default::default()
        }
    }

    /// The reconnect backoff step doubles from the initial delay to the cap,
    /// stays at the cap once there, draws each wait within `[step / 2, step]`,
    /// and a reset returns to the initial step.
    #[test]
    fn the_reconnect_backoff_doubles_to_its_cap_and_a_reset_starts_over() {
        let mut backoff = Backoff::with_seed(1);
        assert_eq!(backoff.step_ms(), INITIAL_RECONNECT_DELAY_MS);
        let initial = backoff.delay_ms();
        assert_eq!(
            backoff.delay(),
            Duration::from_millis(initial),
            "delay() and delay_ms() agree before grow()"
        );
        assert!(
            (INITIAL_RECONNECT_DELAY_MS / 2..=INITIAL_RECONNECT_DELAY_MS).contains(&initial),
            "initial wait {initial} out of [{}, {}]",
            INITIAL_RECONNECT_DELAY_MS / 2,
            INITIAL_RECONNECT_DELAY_MS,
        );
        let mut steps = Vec::new();
        for _ in 0..8 {
            backoff.grow();
            let step = backoff.step_ms();
            steps.push(step);
            assert!(
                (step / 2..=step).contains(&backoff.delay_ms()),
                "wait {} out of [{}, {}]",
                backoff.delay_ms(),
                step / 2,
                step,
            );
        }
        assert_eq!(
            steps,
            [200, 400, 800, 1_600, 3_200, 5_000, 5_000, 5_000],
            "doubled from 100 ms up to the 5 s cap, then held there"
        );
        assert!(
            backoff.delay() >= Duration::from_millis(MAX_RECONNECT_DELAY_MS / 2)
                && backoff.delay() <= Duration::from_millis(MAX_RECONNECT_DELAY_MS),
            "capped wait {:?} out of half-to-whole cap bounds",
            backoff.delay()
        );
        backoff.reset();
        assert_eq!(
            backoff.step_ms(),
            INITIAL_RECONNECT_DELAY_MS,
            "a reset returns to the initial step"
        );
        assert!(
            (INITIAL_RECONNECT_DELAY_MS / 2..=INITIAL_RECONNECT_DELAY_MS)
                .contains(&backoff.delay_ms()),
            "a reset draws within the initial step's bounds"
        );
    }

    /// The subscribe call under its deadline: a server that never answers is
    /// refused as unavailable at the deadline; a contact with the worker
    /// while the call hangs ends it for a fresh one; the worker's removal
    /// ends it at once; the server's own refusal is passed through.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn the_subscribe_call_ends_at_its_deadline_a_contact_or_the_removal() {
        let (worker, client) = connected(Script::Hang);
        let wake = worker.runtime_state().map(|state| state.contact_wake());
        let (_keep, mut shutdown_rx) = oneshot::channel::<()>();

        let Subscribed::Refused(status) = subscribe_with_deadline(
            client.as_ref(),
            0,
            SubscriptionKind::Events,
            None,
            wake.as_ref(),
            &mut shutdown_rx,
            Duration::from_millis(100),
        )
        .await
        else {
            panic!("a call that never answers is refused at the deadline");
        };
        assert_eq!(status.code(), tonic::Code::Unavailable);
        assert!(
            status.message().contains("did not answer within"),
            "{status}"
        );

        let contact = {
            let worker = Arc::clone(&worker);
            #[expect(
                clippy::disallowed_methods,
                reason = "the contact lands while the call hangs and is awaited below"
            )]
            tokio::spawn(async move {
                tokio::time::sleep(Duration::from_millis(50)).await;
                worker.runtime_state().unwrap().note_contact();
            })
        };
        assert!(matches!(
            subscribe_with_deadline(
                client.as_ref(),
                0,
                SubscriptionKind::Events,
                None,
                wake.as_ref(),
                &mut shutdown_rx,
                Duration::from_secs(5)
            )
            .await,
            Subscribed::Contacted
        ));
        contact.await.unwrap();

        let (shutdown_tx, mut shutdown_rx) = oneshot::channel::<()>();
        shutdown_tx.send(()).unwrap();
        assert!(matches!(
            subscribe_with_deadline(
                client.as_ref(),
                0,
                SubscriptionKind::Events,
                None,
                wake.as_ref(),
                &mut shutdown_rx,
                Duration::from_secs(5)
            )
            .await,
            Subscribed::Shutdown
        ));

        let refusal = Status::unimplemented("KV cache events not enabled");
        let (_worker, client) = connected(Script::Refuse(refusal));
        let (_keep, mut shutdown_rx) = oneshot::channel::<()>();
        let Subscribed::Refused(status) = subscribe_with_deadline(
            client.as_ref(),
            0,
            SubscriptionKind::Events,
            None,
            None,
            &mut shutdown_rx,
            Duration::from_secs(5),
        )
        .await
        else {
            panic!("the server's refusal is passed through");
        };
        assert_eq!(status.code(), tonic::Code::Unimplemented);
    }

    /// A stream drained to its end says how it ended: closed by the server
    /// after a load-only batch (nothing applied, the load record was a
    /// contact with the worker), failed with the server's status, or cut by
    /// the worker's removal while open.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_drained_stream_says_how_it_ended() {
        let load_only = KvEventBatch {
            load: Some(EngineLoad {
                load_only: true,
                ..Default::default()
            }),
            ..Default::default()
        };
        let behaviours = [
            Script::Stream(vec![Ok(load_only)]),
            Script::Stream(vec![Err(Status::data_loss("the subscriber fell behind"))]),
            Script::Open,
        ];
        for (which, behaviour) in behaviours.into_iter().enumerate() {
            let (worker, client) = connected(behaviour);
            let sink = Said::default();
            let wake = worker.runtime_state().map(|state| state.contact_wake());
            let sub = WorkerSubscription {
                worker: &worker,
                worker_url: worker.url(),
                roster: EngineRoster::single_cell(&worker),
                role: Role::Index { sink: &sink, id: 7 },
                model_id: "m",
                load_sink: None,
                wake: wake.as_ref(),
            };
            let mut snapshot = None;
            let (shutdown_tx, mut shutdown_rx) = oneshot::channel::<()>();
            let Subscribed::Stream(stream) = subscribe_with_deadline(
                client.as_ref(),
                0,
                SubscriptionKind::Events,
                None,
                None,
                &mut shutdown_rx,
                Duration::from_secs(5),
            )
            .await
            else {
                panic!("case {which}: the server answers with a stream");
            };
            drain_contact(wake.as_ref());
            if which == 2 {
                #[expect(
                    clippy::disallowed_methods,
                    reason = "the removal lands while the stream is open"
                )]
                tokio::spawn(async move {
                    tokio::time::sleep(Duration::from_millis(50)).await;
                    let _ = shutdown_tx.send(());
                });
            }
            let drained = tokio::time::timeout(
                Duration::from_secs(5),
                Rounds::drain_stream(&sub, stream, &mut snapshot, &mut shutdown_rx),
            )
            .await
            .unwrap_or_else(|_| panic!("case {which}: the drain ends"));
            match which {
                0 => {
                    assert!(
                        matches!(
                            drained,
                            Drained::Ended {
                                result: StreamResult::Ended,
                                applied: false
                            }
                        ),
                        "case 0: a stream closed after a load-only batch"
                    );
                    // The load record was a contact with the worker.
                    tokio::time::timeout(Duration::from_millis(100), woken(wake.as_ref()))
                        .await
                        .expect("case 0: the load record counted as a contact");
                }
                1 => {
                    let Drained::Ended {
                        result: StreamResult::Error(status),
                        applied: false,
                    } = drained
                    else {
                        panic!("case 1: a stream that fails ends with its status");
                    };
                    assert_eq!(status.code(), tonic::Code::DataLoss);
                }
                _ => assert!(
                    matches!(drained, Drained::Shutdown),
                    "case 2: the removal cuts an open stream"
                ),
            }
        }
    }

    /// A loads-only stream: every record of the worker's own rank reaches the
    /// worker monitor as a pushed load (another rank's is dropped), a batch of events from a
    /// servicer that predates the request field is dropped rather than
    /// indexed, and any batch counts as the stream working.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_loads_only_stream_feeds_the_monitor_and_drops_events() {
        let record = |running: u32, rank: Option<i32>, load_only: bool| KvEventBatch {
            sequence_number: 7,
            dp_rank: rank,
            events: if load_only {
                Vec::new()
            } else {
                stored_batch(&[(1, 16)]).events
            },
            load: Some(EngineLoad {
                running_requests: running,
                load_only,
                ..Default::default()
            }),
            ..Default::default()
        };
        let script = vec![
            Ok(record(3, Some(0), true)),
            // An old servicer's event batch: its record is read, its events are not.
            Ok(record(5, Some(0), false)),
            // Another rank's record is not this worker's.
            Ok(record(9, Some(1), true)),
        ];
        let client = Arc::new(ScriptedEngine::new(Script::Stream(script)));
        let worker = client.rank_worker(URL, 0, 2);
        let registry = Arc::new(WorkerRegistry::new());
        registry.register(Arc::clone(&worker));
        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::new(LoadReaders::Blind),
            1,
            false,
            false,
        ));
        let sink = Arc::downgrade(&monitor);
        let sink: Weak<dyn PushedLoadSink> = sink;
        let wake = worker.runtime_state().map(|state| state.contact_wake());
        let sub = WorkerSubscription {
            worker: &worker,
            worker_url: worker.url(),
            roster: EngineRoster::single_cell(&worker),
            role: Role::<Said>::Loads,
            model_id: "m",
            load_sink: Some(&sink),
            wake: wake.as_ref(),
        };
        let mut snapshot = None;
        let (_keep, mut shutdown_rx) = oneshot::channel::<()>();
        let Subscribed::Stream(stream) = subscribe_with_deadline(
            client.as_ref(),
            0,
            SubscriptionKind::Loads,
            worker.dp_rank(),
            None,
            &mut shutdown_rx,
            Duration::from_secs(5),
        )
        .await
        else {
            panic!("the server answers with a stream");
        };
        let drained = tokio::time::timeout(
            Duration::from_secs(5),
            Rounds::drain_stream(&sub, stream, &mut snapshot, &mut shutdown_rx),
        )
        .await
        .expect("the drain ends");
        assert!(
            matches!(
                drained,
                Drained::Ended {
                    result: StreamResult::Ended,
                    applied: true
                }
            ),
            "a loads-only stream that delivered is the stream working"
        );
        monitor.flush_pushed_for_test();
        let snapshot = monitor.load_snapshot();
        let report = snapshot
            .get(worker.url())
            .expect("the worker's pushed report is in the snapshot");
        assert_eq!(report.version, "pushed");
        // A rank worker keeps its own rank's records (the event batch carried
        // rank 0's newer one); another rank's record is not its own.
        let ranks: Vec<(i32, i32)> = report
            .loads
            .iter()
            .map(|load| (load.dp_rank, load.num_running_reqs))
            .collect();
        assert_eq!(
            ranks,
            vec![(0, 5)],
            "rank 0's newer record from the event batch; rank 1's dropped"
        );
    }

    /// Load-only batches contact only their eligible rank, while KV events
    /// still contact the subscriber even when their rank is foreign: a batch
    /// the sink took is the stream working, whichever rank it names.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn pushed_load_contact_respects_virtual_rank_without_filtering_events() {
        for (pinned, rank, load_only, contact) in [
            (Some(1), Some(0), true, false),
            (Some(1), Some(-1), true, false),
            (Some(1), Some(1), true, true),
            (Some(1), None, true, false),
            (Some(0), None, true, true),
            (None, Some(2), true, true),
            (None, Some(-1), true, false),
            (Some(1), Some(0), false, true),
        ] {
            let batch = KvEventBatch {
                dp_rank: rank,
                load: Some(EngineLoad {
                    load_only,
                    ..Default::default()
                }),
                ..if load_only {
                    KvEventBatch::default()
                } else {
                    stored_batch(&[(42, 16)])
                }
            };
            let (_transport_worker, client) = connected(Script::Stream(vec![Ok(batch)]));
            let mut builder = BasicWorkerBuilder::new(URL);
            if let Some(pinned) = pinned {
                builder = builder.dp_config(pinned, 8);
            }
            let worker: Arc<dyn Worker> = Arc::new(builder.build());
            let sink = Said::default();
            let sub = WorkerSubscription {
                worker: &worker,
                worker_url: worker.url(),
                roster: EngineRoster::single_cell(&worker),
                role: Role::Index { sink: &sink, id: 7 },
                model_id: "m",
                load_sink: None,
                wake: None,
            };
            let (_keep, mut shutdown_rx) = oneshot::channel();
            let Subscribed::Stream(stream) = subscribe_with_deadline(
                client.as_ref(),
                0,
                SubscriptionKind::Events,
                None,
                None,
                &mut shutdown_rx,
                Duration::from_secs(5),
            )
            .await
            else {
                panic!("the server answers with a stream");
            };
            worker.set_stall(Some(StallReason::Unreachable));
            let mut snapshot = None;
            let drained = tokio::time::timeout(
                Duration::from_secs(5),
                Rounds::drain_stream(&sub, stream, &mut snapshot, &mut shutdown_rx),
            )
            .await
            .expect("the finite stream ends");
            assert!(matches!(
                drained,
                Drained::Ended { result: StreamResult::Ended, applied } if applied != load_only
            ));
            assert_eq!(
                worker.stall_reason().is_none(),
                contact,
                "pinned={pinned:?}, rank={rank:?}, load_only={load_only}"
            );
        }
    }

    /// A stream that fails on its first message is a failed subscription,
    /// not a working one: the backoff step doubles from attempt to attempt
    /// (with each jittered delay inside `[step / 2, step]`) instead of
    /// restarting at the initial step on every connect, the worker's own
    /// answer to the subscribe call does not end the wait early, and the
    /// failure is counted by its code. The progression is read from the
    /// delays the subscription schedules (its retry lines), not from the
    /// wall-clock gaps between the connects, which a loaded host stretches
    /// unevenly; each gap is held to the delay slept before it, a floor
    /// load can only raise.
    #[traced_test]
    #[test]
    fn a_stream_that_fails_on_its_first_message_backs_off_and_is_counted() {
        use metrics_exporter_prometheus::PrometheusBuilder;

        let recorder = PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let (worker, engine) = connected(first_message_fails());
        // One thread, so the subscription task's metrics land on this
        // thread's recorder.
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        metrics::with_local_recorder(&recorder, || {
            runtime.block_on(async {
                let (task, leave) = spawned_loop(&worker);
                // Four connects are three failed streams, each with its
                // delay slept before the next connect.
                let deadline = Instant::now() + Duration::from_secs(30);
                while engine.calls().len() < 4 {
                    assert!(Instant::now() < deadline, "no fourth subscribe call");
                    tokio::time::sleep(Duration::from_millis(20)).await;
                }
                leave.send(()).unwrap();
                task.await.unwrap();
            });
        });

        let calls: Vec<Instant> = engine.calls().into_iter().map(|(_, at)| at).collect();
        // The step behind each failed stream doubles up to the cap, each
        // retry line logs its jittered delay in `[step / 2, step]`, and each
        // was slept: the gap before a connect is at least the delay the retry
        // line before it scheduled. A loaded host only stretches a gap, so the
        // floor reads the retry lines rather than a fixed value. A backoff
        // that restarted on every connect would stay inside the initial step's
        // bounds (`<= 100 ms`), and fail here by the third wait (`>= 200 ms`).
        let gaps: Vec<Duration> = calls.windows(2).map(|pair| pair[1] - pair[0]).collect();
        logs_assert(|lines: &[&str]| {
            let delays = lines
                .iter()
                .filter(|line| line.contains("KV event stream error, reconnecting"))
                .map(|line| {
                    line.split("delay_ms=")
                        .nth(1)
                        .and_then(|rest| rest.split(|c: char| !c.is_ascii_digit()).next())
                        .and_then(|digits| digits.parse::<u64>().ok())
                        .ok_or_else(|| format!("no delay_ms on the retry line: {line}"))
                })
                .collect::<Result<Vec<u64>, String>>()?;
            if delays.len() < 3 {
                return Err(format!(
                    "{} retry lines, three or more expected",
                    delays.len()
                ));
            }
            let mut step = INITIAL_RECONNECT_DELAY_MS;
            for (index, &delay) in delays.iter().enumerate() {
                if !(step / 2..=step).contains(&delay) {
                    return Err(format!(
                        "retry {index} scheduled {delay} ms, outside [{}, {}]: {delays:?}",
                        step / 2,
                        step,
                    ));
                }
                step = step.saturating_mul(2).min(MAX_RECONNECT_DELAY_MS);
            }
            if let Some((gap, delay)) = gaps
                .iter()
                .zip(&delays)
                .find(|(gap, delay)| **gap < Duration::from_millis(**delay))
            {
                return Err(format!(
                    "a connect came {gap:?} after the one before it, under the {delay} ms \
                     its retry line scheduled: gaps {gaps:?}, delays {delays:?}"
                ));
            }
            Ok(())
        });

        let rendered = handle.render();
        let line = rendered
            .lines()
            .find(|line| line.starts_with("smg_kv_event_stream_errors_total{"))
            .unwrap_or_else(|| panic!("no stream error counted:\n{rendered}"));
        assert!(line.contains(&format!("worker=\"{URL}\"")), "{line}");
        assert!(line.contains("error=\"out_of_range\""), "{line}");
        let errors: f64 = line.rsplit(' ').next().unwrap().parse().unwrap();
        assert!(
            errors >= 3.0 && errors as usize <= calls.len(),
            "{errors} errors for {} calls",
            calls.len()
        );
    }

    /// The subscription takes the contact wake from its worker's own state:
    /// a worker heard from on another path while its stream is in backoff
    /// is retried at the floor, not after the delay. Without the wake a
    /// connect never comes sooner after the one before it than the step's
    /// jitter floor, however loaded the host, so one that does is the
    /// wake's doing.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_contact_with_the_worker_ends_its_subscriptions_backoff_early() {
        let (worker, engine) = connected(first_message_fails());
        let (task, leave) = spawned_loop(&worker);
        // The worker is heard from on another path until six connects are in.
        let deadline = Instant::now() + Duration::from_secs(10);
        while engine.calls().len() < 6 && Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(20)).await;
            worker.runtime_state().unwrap().note_contact();
        }
        leave.send(()).unwrap();
        task.await.unwrap();

        let calls: Vec<Instant> = engine.calls().into_iter().map(|(_, at)| at).collect();
        let gaps: Vec<Duration> = calls.windows(2).map(|pair| pair[1] - pair[0]).collect();
        // The least each connect after the first could wait without a contact
        // wake: no stream here delivers a batch, so the step doubles every
        // round and each wait is at least half its step.
        let mut step = INITIAL_RECONNECT_DELAY_MS;
        let floors: Vec<Duration> = std::iter::repeat_with(|| {
            let floor = Duration::from_millis(step / 2);
            step = step.saturating_mul(2).min(MAX_RECONNECT_DELAY_MS);
            floor
        })
        .take(gaps.len())
        .collect();
        assert!(
            gaps.iter().zip(&floors).any(|(gap, floor)| gap < floor),
            "no connect came before its step's jitter floor: gaps {gaps:?}, floors {floors:?}"
        );
    }

    /// A subscription of `worker` that feeds `sink` under id 7.
    fn said_subscription<'a>(
        worker: &'a Arc<dyn Worker>,
        sink: &'a Said,
    ) -> WorkerSubscription<'a, Said> {
        WorkerSubscription {
            worker,
            worker_url: worker.url(),
            roster: EngineRoster::single_cell(worker),
            role: Role::Index { sink, id: 7 },
            model_id: "m",
            load_sink: None,
            wake: None,
        }
    }

    /// The sequence a round subscribes from is the sink's cursor for rank 0:
    /// the collector keeps none of its own, so a reconnect resumes wherever
    /// the sink stands.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_round_subscribes_from_the_sinks_cursor() {
        let (worker, engine) = connected(Script::Hang);
        let sink = Said {
            applied: 41,
            ..Said::default()
        };
        let sub = said_subscription(&worker, &sink);
        let (shutdown_tx, mut shutdown_rx) = oneshot::channel::<()>();
        let mut backoff = Backoff::new();
        let request = async {
            let deadline = Instant::now() + Duration::from_secs(5);
            let request = loop {
                if let Some((request, _)) = engine.calls().first().copied() {
                    break request;
                }
                assert!(
                    Instant::now() < deadline,
                    "the subscribe call never reached the engine"
                );
                tokio::time::sleep(Duration::from_millis(20)).await;
            };
            // The engine never answers: the worker's removal ends the round.
            let _ = shutdown_tx.send(());
            request
        };
        let (round, request) = tokio::join!(
            Rounds::subscription_round(&sub, &mut backoff, &mut shutdown_rx),
            request,
        );
        assert!(matches!(round, Round::Shutdown | Round::Backoff));
        assert_eq!(request.start_sequence_number, 41);
        assert_eq!(sink.calls(), ["cursor 7 rank 0"]);
    }

    /// A panic inside a round is an exit of the loop like any other: the
    /// sink hears that the worker left before the panic goes on to the task
    /// that runs the loop. Without that the worker's blocks stay in the sink
    /// behind a task that feeds it no more.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_round_that_panics_still_says_to_the_sink_that_the_worker_left() {
        let (worker, _engine) = connected(Script::Stream(vec![Ok(stored_batch(&[(1, 16)]))]));
        let sink = Arc::new(Said {
            admit_panics: true,
            ..Said::default()
        });
        let (_leave, mut leaving) = oneshot::channel();
        let task_worker = Arc::clone(&worker);
        let task_sink = Arc::clone(&sink);
        #[expect(
            clippy::disallowed_methods,
            reason = "the case awaits the task to its end"
        )]
        let task = tokio::spawn(async move {
            let mut backoff = Backoff::new();
            let url = task_worker.url().to_string();
            let roster = EngineRoster::single_cell(&task_worker);
            Rounds::subscription_loop(
                task_worker,
                url,
                roster,
                Some((task_sink, 7)),
                "m".to_string(),
                &mut leaving,
                None,
                &mut backoff,
            )
            .await;
        });

        let ended = task.await.expect_err("the panic goes on to the task");
        assert!(ended.is_panic());
        let said: Vec<String> = sink
            .calls()
            .into_iter()
            .filter(|call| !call.starts_with("cursor"))
            .collect();
        assert_eq!(said, ["reconnected 7", "admit 7 rank 0 seq 1", "removed 7"]);
    }

    /// A connector whose connect never answers, as a dial does to an address
    /// that neither takes the connection nor refuses it.
    #[derive(Debug)]
    struct NeverConnects;

    #[async_trait::async_trait]
    impl EngineConnector for NeverConnects {
        async fn connect_grpc(
            &self,
            _base_url: &str,
            _runtime: RuntimeType,
        ) -> Result<Arc<dyn EngineConnection>, String> {
            std::future::pending().await
        }

        async fn connect_zmq(&self, _link: ZmqLink) -> Result<Arc<dyn EngineConnection>, String> {
            std::future::pending().await
        }

        async fn dial_grpc(&self, _base_url: &str, _timeout: Duration) -> Result<(), String> {
            std::future::pending().await
        }
    }

    /// The worker's removal ends a round that still waits on the engine's
    /// connection: that wait is as long as the transport's, and a removal
    /// must not be. The clock is paused, so the bound costs no wall time: a
    /// round still waiting when it is reached has outlived the removal.
    #[tokio::test(start_paused = true)]
    async fn a_removal_ends_a_round_that_waits_on_the_connect() {
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(URL)
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Grpc)
                .health_config(no_health_check())
                .engine_connector(Arc::new(NeverConnects))
                .build(),
        );
        let sink = Said::default();
        let sub = said_subscription(&worker, &sink);
        let (shutdown_tx, mut shutdown_rx) = oneshot::channel::<()>();
        let mut backoff = Backoff::new();
        let removal = async {
            // The round is inside the connect by now: it was polled first.
            tokio::time::sleep(Duration::from_secs(1)).await;
            shutdown_tx.send(()).unwrap();
        };

        let (round, ()) = tokio::join!(
            tokio::time::timeout(
                Duration::from_secs(5),
                Rounds::subscription_round(&sub, &mut backoff, &mut shutdown_rx),
            ),
            removal,
        );

        let round = round.expect("the round outlived the worker's removal");
        assert!(matches!(round, Round::Shutdown));
        assert!(sink.calls().is_empty(), "nothing is said to the sink");
    }

    /// What crosses the port from the collector's side, call by call, held
    /// against a sink that only keeps what it was told: a round reads the
    /// sink's cursor first; a connection, each batch with its rank and its
    /// sequence, a snapshot's start, a snapshot the stream ended inside and
    /// a server's lost history are said to the sink; and the worker's
    /// leaving is said once.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn the_collector_says_what_its_stream_brought_to_the_sink() {
        let ranked = KvEventBatch {
            sequence_number: 5,
            dp_rank: Some(1),
            ..stored_batch(&[(1, 16)])
        };
        let chunk = KvEventBatch {
            sequence_number: 6,
            snapshot: Some(KvSnapshotChunk {
                index: 0,
                count: 2,
                ..Default::default()
            }),
            ..Default::default()
        };
        let scripts = [
            (
                vec![Ok(ranked), Ok(chunk)],
                vec![
                    "reconnected 7",
                    "admit 7 rank 1 seq 5",
                    "resync 7 None snapshot",
                    "admit 7 rank 0 seq 6 chunk",
                    "resync 7 None snapshot_abandoned",
                ],
                false,
            ),
            (
                vec![Err(Status::data_loss("the subscriber fell behind"))],
                vec!["reconnected 7", "resync 7 None data_loss"],
                true,
            ),
        ];
        for (script, expected, again) in scripts {
            let (worker, _engine) = connected(Script::Stream(script));
            let sink = Said::default();
            let sub = said_subscription(&worker, &sink);
            let (_keep, mut shutdown_rx) = oneshot::channel::<()>();
            let round =
                Rounds::subscription_round(&sub, &mut Backoff::new(), &mut shutdown_rx).await;
            if again {
                assert!(matches!(round, Round::Again), "{expected:?}");
            } else {
                assert!(matches!(round, Round::Backoff), "{expected:?}");
            }
            let calls = sink.calls();
            assert_eq!(calls[0], "cursor 7 rank 0");
            // A log line of the round reads the cursor again where a
            // subscriber is installed: the reads are left out here.
            let said: Vec<String> = calls
                .into_iter()
                .filter(|call| !call.starts_with("cursor"))
                .collect();
            assert_eq!(said, expected);
        }

        let sink = Arc::new(Said::default());
        Rounds::remove_from_sink(Arc::clone(&sink), 7, "grpc://w1:9000").await;
        assert_eq!(sink.calls(), ["removed 7"]);
    }

    /// A snapshot's start is said once, ahead of its first chunk: the chunks
    /// that follow in its count say nothing more, and a count the stream
    /// filled is no abandoned snapshot.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_snapshots_start_is_said_once_ahead_of_its_first_chunk() {
        let chunk = |sequence_number, index| KvEventBatch {
            sequence_number,
            snapshot: Some(KvSnapshotChunk {
                index,
                count: 3,
                ..Default::default()
            }),
            ..Default::default()
        };
        let live = KvEventBatch {
            sequence_number: 9,
            ..stored_batch(&[(1, 16)])
        };
        let script = vec![Ok(chunk(6, 0)), Ok(chunk(7, 1)), Ok(chunk(8, 2)), Ok(live)];
        let (worker, _engine) = connected(Script::Stream(script));
        let sink = Said::default();
        let sub = said_subscription(&worker, &sink);
        let (_keep, mut shutdown_rx) = oneshot::channel::<()>();
        let round = Rounds::subscription_round(&sub, &mut Backoff::new(), &mut shutdown_rx).await;
        assert!(matches!(round, Round::Backoff));
        let said: Vec<String> = sink
            .calls()
            .into_iter()
            .filter(|call| !call.starts_with("cursor"))
            .collect();
        assert_eq!(
            said,
            [
                "reconnected 7",
                "resync 7 None snapshot",
                "admit 7 rank 0 seq 6 chunk",
                "admit 7 rank 0 seq 7 chunk",
                "admit 7 rank 0 seq 8 chunk",
                "admit 7 rank 0 seq 9",
            ]
        );
    }

    /// A repeated chunk makes a relay snapshot malformed: the partial
    /// snapshot is abandoned, the repeated chunk and later live events are
    /// not admitted, and the next round asks for a clean snapshot.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_repeated_snapshot_chunk_abandons_the_partial_snapshot() {
        let chunk = |sequence_number, index| KvEventBatch {
            sequence_number,
            snapshot: Some(KvSnapshotChunk {
                index,
                count: 3,
                ..Default::default()
            }),
            ..Default::default()
        };
        let live = KvEventBatch {
            sequence_number: 9,
            ..stored_batch(&[(1, 16)])
        };
        let script = vec![Ok(chunk(6, 0)), Ok(chunk(7, 1)), Ok(chunk(8, 1)), Ok(live)];
        let (worker, _engine) = connected(Script::Stream(script));
        let sink = Said::default();
        let sub = said_subscription(&worker, &sink);
        let (_keep, mut shutdown_rx) = oneshot::channel::<()>();
        let mut backoff = Backoff::new();
        backoff.grow();
        let grown_delay = backoff.delay_ms();
        let round = Rounds::subscription_round(&sub, &mut backoff, &mut shutdown_rx).await;
        let said: Vec<String> = sink
            .calls()
            .into_iter()
            .filter(|call| !call.starts_with("cursor"))
            .collect();
        assert_eq!(
            said,
            [
                "reconnected 7",
                "resync 7 None snapshot",
                "admit 7 rank 0 seq 6 chunk",
                "admit 7 rank 0 seq 7 chunk",
                "resync 7 None snapshot_abandoned",
            ]
        );
        assert!(matches!(round, Round::Backoff));
        assert_eq!(backoff.delay_ms(), grown_delay);
    }

    /// A subscribe call the engine refuses as out of range is an expired
    /// replay cursor: the collector says so to the sink, starts the backoff
    /// over and subscribes again at once.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn an_expired_cursor_is_said_to_the_sink_and_retried_at_once() {
        let expired = Status::out_of_range("the replay cursor expired");
        let (worker, _engine) = connected(Script::Refuse(expired));
        let sink = Said::default();
        let sub = said_subscription(&worker, &sink);
        let (_keep, mut shutdown_rx) = oneshot::channel::<()>();
        let mut backoff = Backoff::new();
        backoff.grow();
        let round = Rounds::subscription_round(&sub, &mut backoff, &mut shutdown_rx).await;
        assert!(matches!(round, Round::Again));
        assert_eq!(backoff.step_ms(), INITIAL_RECONNECT_DELAY_MS);
        assert!(
            (INITIAL_RECONNECT_DELAY_MS / 2..=INITIAL_RECONNECT_DELAY_MS)
                .contains(&backoff.delay_ms()),
            "reset wait {} out of initial bounds",
            backoff.delay_ms()
        );
        assert_eq!(
            sink.calls(),
            ["cursor 7 rank 0", "resync 7 None out_of_range"]
        );
    }

    /// A first chunk that comes while a snapshot is open starts the snapshot
    /// over: its start is said again and the count is the new chunk's, so
    /// the chunks that fill it leave no snapshot abandoned.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_snapshot_started_over_inside_a_stream_is_said_again() {
        let chunk = |sequence_number, index, count| KvEventBatch {
            sequence_number,
            snapshot: Some(KvSnapshotChunk {
                index,
                count,
                ..Default::default()
            }),
            ..Default::default()
        };
        let script = vec![Ok(chunk(6, 0, 3)), Ok(chunk(7, 0, 2)), Ok(chunk(8, 1, 2))];
        let (worker, _engine) = connected(Script::Stream(script));
        let sink = Said::default();
        let sub = said_subscription(&worker, &sink);
        let (_keep, mut shutdown_rx) = oneshot::channel::<()>();
        let round = Rounds::subscription_round(&sub, &mut Backoff::new(), &mut shutdown_rx).await;
        assert!(matches!(round, Round::Backoff));
        let said: Vec<String> = sink
            .calls()
            .into_iter()
            .filter(|call| !call.starts_with("cursor"))
            .collect();
        assert_eq!(
            said,
            [
                "reconnected 7",
                "resync 7 None snapshot",
                "admit 7 rank 0 seq 6 chunk",
                "resync 7 None snapshot",
                "admit 7 rank 0 seq 7 chunk",
                "admit 7 rank 0 seq 8 chunk",
            ]
        );
    }

    /// A batch that carries only a load record repeats the last sequence and
    /// has no events: it is recognised before admission, so it is neither a
    /// duplicate nor a restart to a rank's cursor.
    #[test]
    fn a_load_only_batch_is_recognised_before_admission() {
        let record = EngineLoad {
            running_requests: 3,
            load_only: true,
            ..Default::default()
        };
        let only = KvEventBatch {
            sequence_number: 7,
            load: Some(record.clone()),
            ..Default::default()
        };
        assert!(Rounds::is_load_only(&only));
        let carrying = KvEventBatch {
            sequence_number: 8,
            load: Some(EngineLoad {
                load_only: false,
                ..record
            }),
            ..stored_batch(&[(1, 16)])
        };
        assert!(!Rounds::is_load_only(&carrying));
        assert!(!Rounds::is_load_only(&KvEventBatch {
            sequence_number: 9,
            ..Default::default()
        }));
    }

    /// A batch whose rank fits no `u16` names no rank of an engine: it is
    /// said to no sink, where rank 0's cursor would have taken it, and the
    /// batches around it are said as they come. The operator reads one line
    /// a stream, with the first such rank as the engine sent it, and each
    /// such batch is counted `not_indexed`.
    #[tracing_test::traced_test]
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_batch_of_a_rank_that_fits_none_is_said_to_no_sink() {
        use metrics_exporter_prometheus::PrometheusBuilder;

        // The round runs on this thread, under the local recorder.
        let recorder = PrometheusBuilder::new().build_recorder();
        let rendered = recorder.handle();
        let _recording = metrics::set_default_local_recorder(&recorder);
        let ranked = |sequence_number, dp_rank| KvEventBatch {
            sequence_number,
            dp_rank,
            ..stored_batch(&[(1, 16)])
        };
        assert_eq!(batch_rank(&ranked(1, None)), Some(0));
        assert_eq!(batch_rank(&ranked(1, Some(65_535))), Some(65_535));
        assert_eq!(batch_rank(&ranked(1, Some(65_536))), None);
        assert_eq!(batch_rank(&ranked(1, Some(-1))), None);

        let script = vec![
            Ok(ranked(5, Some(1))),
            Ok(ranked(6, Some(-1))),
            Ok(ranked(7, Some(65_536))),
            Ok(ranked(8, None)),
        ];
        let (worker, _engine) = connected(Script::Stream(script));
        let sink = Said::default();
        let sub = said_subscription(&worker, &sink);
        let (_keep, mut shutdown_rx) = oneshot::channel::<()>();
        let round = Rounds::subscription_round(&sub, &mut Backoff::new(), &mut shutdown_rx).await;
        assert!(matches!(round, Round::Backoff));
        let said: Vec<String> = sink
            .calls()
            .into_iter()
            .filter(|call| !call.starts_with("cursor"))
            .collect();
        assert_eq!(
            said,
            [
                "reconnected 7",
                "admit 7 rank 1 seq 5",
                "admit 7 rank 0 seq 8"
            ]
        );
        logs_assert(|lines: &[&str]| {
            let said: Vec<&&str> = lines
                .iter()
                .filter(|line| line.contains("fits no rank"))
                .collect();
            match said.as_slice() {
                [line] if line.contains("dp_rank=Some(-1)") => Ok(()),
                other => Err(format!("one line with the first rank, got {other:?}")),
            }
        });
        let body = rendered.render();
        let counted = body
            .lines()
            .find(|line| {
                line.starts_with("smg_kv_event_batches_total{")
                    && line.contains("disposition=\"not_indexed\"")
            })
            .and_then(|line| line.rsplit(' ').next())
            .and_then(|count| count.parse::<f64>().ok());
        assert_eq!(counted, Some(2.0), "{body}");
    }

    /// One batch of one stored event that names `blocks` blocks.
    fn one_event_batch(blocks: usize) -> KvEventBatch {
        KvEventBatch {
            sequence_number: 1,
            events: vec![common::KvCacheEvent {
                event_id: 1,
                data: Some(kv_cache_event::Data::Stored(common::KvBlocksStored {
                    blocks: vec![common::KvBlock::default(); blocks],
                    ..Default::default()
                })),
            }],
            ..Default::default()
        }
    }

    /// The event stream `client` answers a subscription with.
    async fn event_stream(client: &ScriptedEngine) -> LoadRecordStream {
        let (_leave, mut leaving) = oneshot::channel::<()>();
        let Subscribed::Stream(stream) = subscribe_with_deadline(
            client,
            0,
            SubscriptionKind::Events,
            None,
            None,
            &mut leaving,
            Duration::from_secs(5),
        )
        .await
        else {
            panic!("the server answers with a stream");
        };
        stream
    }

    /// The steps of a batch are its events and the blocks they store or
    /// remove.
    #[test]
    fn the_steps_of_a_batch_are_its_events_and_the_blocks_they_name() {
        let mut batch = one_event_batch(3);
        batch.events.push(common::KvCacheEvent {
            event_id: 2,
            data: Some(kv_cache_event::Data::Removed(common::KvBlocksRemoved {
                block_hashes: vec![4, 5],
                ..Default::default()
            })),
        });
        batch.events.push(common::KvCacheEvent::default());
        // Three events, three stored blocks and two removed ones.
        assert!(takes_more_steps_than(&batch, 7));
        assert!(!takes_more_steps_than(&batch, 8));
    }

    /// A batch past [`BLOCKING_ADMIT_STEPS`] is admitted in a blocking
    /// section: on a runtime of one worker thread a task runs while the sink
    /// holds the call. A batch at the count is admitted in place, and no
    /// task runs meanwhile.
    #[tokio::test(flavor = "multi_thread", worker_threads = 1)]
    async fn a_task_runs_while_a_batch_past_the_count_is_admitted() {
        use std::sync::{
            atomic::{AtomicBool, Ordering},
            mpsc,
        };

        // An event is one step and each of its blocks one more.
        for (blocks, wait, meanwhile) in [
            (BLOCKING_ADMIT_STEPS - 1, Duration::from_millis(100), false),
            (BLOCKING_ADMIT_STEPS, Duration::from_secs(10), true),
        ] {
            let (_worker, client) = connected(Script::Stream(vec![Ok(one_event_batch(blocks))]));
            let stream = event_stream(&client).await;
            // Inside `admit` the sink spawns a task and waits for its answer.
            // The one worker thread is the sink's, so the task answers only
            // from a thread the runtime handed the tasks to.
            let ran_meanwhile = Arc::new(AtomicBool::new(false));
            let sink = Said {
                in_admit: Some(Box::new({
                    let ran_meanwhile = Arc::clone(&ran_meanwhile);
                    move || {
                        let (answer, answered) = mpsc::channel();
                        #[expect(
                            clippy::disallowed_methods,
                            reason = "the task answers the sink, which waits for it"
                        )]
                        tokio::spawn(async move { answer.send(()).ok() });
                        let ran = answered.recv_timeout(wait).is_ok();
                        ran_meanwhile.store(ran, Ordering::SeqCst);
                    }
                })),
                ..Said::default()
            };
            // The drain is a task of the worker thread, as in a host.
            #[expect(
                clippy::disallowed_methods,
                reason = "the case awaits the task to its end"
            )]
            let drain = tokio::spawn(async move {
                Rounds::process_stream(stream, None, URL, &sink, 7, &mut None, |_| {}, |_, _| {})
                    .await
            });
            assert!(
                matches!(drain.await, Ok(StreamResult::Ended)),
                "{blocks} blocks: the stream ends"
            );
            assert_eq!(
                ran_meanwhile.load(Ordering::SeqCst),
                meanwhile,
                "{blocks} blocks: whether a task ran while the sink held the call"
            );
        }
    }

    /// A runtime of one thread has no thread to hand its tasks to: a batch
    /// past the count is admitted in place.
    #[tokio::test]
    async fn a_runtime_of_one_thread_admits_a_batch_past_the_count_in_place() {
        let batch = one_event_batch(BLOCKING_ADMIT_STEPS);
        let (_worker, client) = connected(Script::Stream(vec![Ok(batch)]));
        let stream = event_stream(&client).await;
        let sink = Said::default();
        let ended =
            Rounds::process_stream(stream, None, URL, &sink, 7, &mut None, |_| {}, |_, _| {}).await;
        assert!(matches!(ended, StreamResult::Ended), "the stream ends");
        assert_eq!(sink.calls(), ["admit 7 rank 0 seq 1"]);
    }

    /// A batch of a rank that fits none is read no further than its rank: a
    /// snapshot chunk it carries is not counted, and its snapshot's start is
    /// not said. The next first chunk of a rank that fits opens the snapshot
    /// for the sink, once.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_snapshot_chunk_of_a_rank_that_fits_none_opens_no_snapshot() {
        let chunk = |sequence_number, dp_rank, index| KvEventBatch {
            sequence_number,
            dp_rank,
            snapshot: Some(KvSnapshotChunk {
                index,
                count: 2,
                ..Default::default()
            }),
            ..Default::default()
        };
        let script = vec![
            Ok(chunk(6, Some(-1), 0)),
            Ok(chunk(7, None, 0)),
            Ok(chunk(8, None, 1)),
        ];
        let (worker, _engine) = connected(Script::Stream(script));
        let sink = Said::default();
        let sub = said_subscription(&worker, &sink);
        let (_keep, mut shutdown_rx) = oneshot::channel::<()>();
        let round = Rounds::subscription_round(&sub, &mut Backoff::new(), &mut shutdown_rx).await;
        assert!(matches!(round, Round::Backoff));
        let said: Vec<String> = sink
            .calls()
            .into_iter()
            .filter(|call| !call.starts_with("cursor"))
            .collect();
        assert_eq!(
            said,
            [
                "reconnected 7",
                "resync 7 None snapshot",
                "admit 7 rank 0 seq 7 chunk",
                "admit 7 rank 0 seq 8 chunk",
            ]
        );
    }

    /// The count and order of a relay snapshot's chunks, rule by rule: index
    /// zero opens one with a nonzero count, including inside an open snapshot;
    /// later chunks keep that count and increase exactly by one; the last
    /// closes it. Missing, repeated and count-changing chunks are malformed.
    #[test]
    fn a_snapshots_chunks_are_counted_by_these_rules() {
        let chunk = |index, count| KvSnapshotChunk {
            index,
            count,
            ..Default::default()
        };
        let progress = |count, next_index| SnapshotProgress { count, next_index };
        let mismatch = |expected, index, count| SnapshotMismatch {
            expected,
            index,
            count,
        };
        // The progress before the chunk, the chunk, its result and the
        // progress after it.
        let rows = [
            (None, chunk(0, 3), Ok(true), Some(progress(3, 1))),
            (
                Some(progress(3, 1)),
                chunk(1, 3),
                Ok(false),
                Some(progress(3, 2)),
            ),
            (Some(progress(3, 2)), chunk(2, 3), Ok(false), None),
            (None, chunk(0, 1), Ok(true), None),
            (None, chunk(1, 3), Err(mismatch(None, 1, 3)), None),
            (None, chunk(0, 0), Err(mismatch(None, 0, 0)), None),
            (
                Some(progress(3, 1)),
                chunk(2, 3),
                Err(mismatch(Some(progress(3, 1)), 2, 3)),
                Some(progress(3, 1)),
            ),
            (
                Some(progress(3, 2)),
                chunk(1, 3),
                Err(mismatch(Some(progress(3, 2)), 1, 3)),
                Some(progress(3, 2)),
            ),
            (
                Some(progress(3, 1)),
                chunk(1, 4),
                Err(mismatch(Some(progress(3, 1)), 1, 4)),
                Some(progress(3, 1)),
            ),
            (
                Some(progress(3, 1)),
                chunk(0, 2),
                Ok(true),
                Some(progress(2, 1)),
            ),
        ];
        for (before, chunk, result, after) in rows {
            let mut open = before;
            assert_eq!(
                count_snapshot_chunk(&mut open, &chunk),
                result,
                "{before:?} {chunk:?}"
            );
            assert_eq!(open, after, "{before:?} {chunk:?}");
        }
    }

    /// A drain gives its thread back while batches stand ready: the batches
    /// one poll of it takes do not grow with the batches that stand ready.
    #[tokio::test]
    async fn the_batches_one_poll_of_a_drain_takes_do_not_grow_with_the_ready_ones() {
        use std::{cell::Cell, future::Future};

        /// Polls `drain` to the end of its stream: the most batches that
        /// `taken` counted inside one poll.
        async fn most_in_a_poll(
            drain: impl Future<Output = StreamResult>,
            taken: &Cell<u64>,
        ) -> u64 {
            let mut drain = std::pin::pin!(drain);
            let mut most = 0;
            let ended = std::future::poll_fn(|cx| {
                let before = taken.get();
                let polled = drain.as_mut().poll(cx);
                most = most.max(taken.get() - before);
                polled
            })
            .await;
            assert!(matches!(ended, StreamResult::Ended), "the stream ends");
            most
        }

        for kind in [SubscriptionKind::Events, SubscriptionKind::Loads] {
            let mut at_the_smaller = None;
            for batches in [1_000_u64, 8_000] {
                let script = (1..=batches)
                    .map(|sequence| {
                        Ok(KvEventBatch {
                            sequence_number: sequence,
                            ..stored_batch(&[(1, 16)])
                        })
                    })
                    .collect();
                let (_worker, client) = connected(Script::Stream(script));
                let (_leave, mut leaving) = oneshot::channel::<()>();
                let Subscribed::Stream(stream) = subscribe_with_deadline(
                    client.as_ref(),
                    0,
                    kind,
                    None,
                    None,
                    &mut leaving,
                    Duration::from_secs(5),
                )
                .await
                else {
                    panic!("{kind:?}: the server answers with a stream");
                };
                let taken = Cell::new(0);
                let most = match kind {
                    SubscriptionKind::Events => {
                        let (sink, mut snapshot) = (Said::default(), None);
                        let drain = Rounds::process_stream(
                            stream,
                            None,
                            URL,
                            &sink,
                            7,
                            &mut snapshot,
                            |_| taken.set(taken.get() + 1),
                            |_, _| {},
                        );
                        most_in_a_poll(drain, &taken).await
                    }
                    SubscriptionKind::Loads => {
                        let drain = Rounds::process_records(
                            stream,
                            None,
                            URL,
                            |_| taken.set(taken.get() + 1),
                            |_, _| {},
                        );
                        most_in_a_poll(drain, &taken).await
                    }
                };
                assert_eq!(taken.get(), batches, "{kind:?}: every batch is taken");
                assert!(
                    most < batches,
                    "{kind:?}: one poll took all {batches} batches"
                );
                assert_eq!(
                    *at_the_smaller.get_or_insert(most),
                    most,
                    "{kind:?}: the batches of one poll grew with the ready ones"
                );
            }
        }
    }

    #[tokio::test]
    async fn reconnect_clears_pushed_width_attestations_across_partial_remap() {
        use std::collections::VecDeque;

        use crate::{
            connection::engine::{AdminAnswer, HealthAnswer},
            worker::{ProfileOptions, WorkerLoadResponse},
        };

        #[derive(Debug)]
        struct SequenceStreams(Mutex<VecDeque<Script>>);

        #[async_trait::async_trait]
        impl EngineConnection for SequenceStreams {
            fn carries_admin_calls(&self) -> bool {
                false
            }
            fn is_alive(&self) -> bool {
                true
            }
            async fn health_answer(&self) -> Result<HealthAnswer, Status> {
                Err(Status::unimplemented("unscripted"))
            }
            async fn get_loads(&self) -> Result<WorkerLoadResponse, Status> {
                Err(Status::unimplemented("unscripted"))
            }
            async fn flush_cache(&self, _: f32) -> Result<AdminAnswer, Status> {
                Err(Status::unimplemented("unscripted"))
            }
            async fn start_profile(&self, _: &ProfileOptions) -> Result<AdminAnswer, Status> {
                Err(Status::unimplemented("unscripted"))
            }
            async fn stop_profile(&self) -> Result<AdminAnswer, Status> {
                Err(Status::unimplemented("unscripted"))
            }
            async fn model_labels(
                &self,
            ) -> Result<std::collections::HashMap<String, String>, Status> {
                Err(Status::unimplemented("unscripted"))
            }
            async fn server_labels(
                &self,
            ) -> Result<std::collections::HashMap<String, String>, Status> {
                Err(Status::unimplemented("unscripted"))
            }
            async fn subscribe_kv_events(
                &self,
                start_seq: u64,
            ) -> Result<tonic::Streaming<KvEventBatch>, Status> {
                let script = self.0.lock().unwrap().pop_front().expect("next script");
                ScriptedEngine::new(script)
                    .subscribe_kv_events(start_seq)
                    .await
            }
            async fn subscribe_load_records(&self) -> Result<LoadRecordStream, Status> {
                let script = self.0.lock().unwrap().pop_front().expect("next script");
                ScriptedEngine::new(script).subscribe_load_records().await
            }
        }

        #[async_trait::async_trait]
        impl EngineConnector for SequenceStreams {
            async fn connect_grpc(
                &self,
                _: &str,
                _: RuntimeType,
            ) -> Result<Arc<dyn EngineConnection>, String> {
                let rest = self.0.lock().unwrap().drain(..).collect();
                Ok(Arc::new(Self(Mutex::new(rest))))
            }
            async fn connect_zmq(&self, _: ZmqLink) -> Result<Arc<dyn EngineConnection>, String> {
                Err("unused".into())
            }
            async fn dial_grpc(&self, _: &str, _: Duration) -> Result<(), String> {
                Ok(())
            }
        }

        let batch = |rank: i32, width: u32| {
            Ok(KvEventBatch {
                sequence_number: 1,
                dp_rank: Some(rank),
                load: Some(EngineLoad {
                    running_requests: 1,
                    dp_rank_count: Some(width),
                    ..Default::default()
                }),
                ..Default::default()
            })
        };

        let make_worker = |url: &str, scripts: Vec<Script>| -> Arc<dyn Worker> {
            Arc::new(
                BasicWorkerBuilder::new(url)
                    .worker_type(WorkerType::Regular)
                    .connection_mode(ConnectionMode::Grpc)
                    .runtime_type(RuntimeType::Vllm)
                    .health_config(no_health_check())
                    .engine_connector(Arc::new(SequenceStreams(Mutex::new(scripts.into()))))
                    .build(),
            )
        };

        let registry = Arc::new(WorkerRegistry::new());
        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::new(LoadReaders::Aware),
            1,
            false,
            false,
        ));
        let sink = Arc::downgrade(&monitor);
        let sink: Weak<dyn PushedLoadSink> = sink;

        // Partial remap across reconnect: old [2,3] frontend pushes only rank 2,
        // then reconnect hits replacement [0,1] frontend which pushes only rank 0.
        let remapped = make_worker(
            "grpc://vllm-partial-remap.invalid:50051",
            vec![
                Script::Stream(vec![batch(2, 2)]),
                Script::Stream(vec![batch(0, 2)]),
            ],
        );
        registry.register(Arc::clone(&remapped));
        let sub = WorkerSubscription {
            worker: &remapped,
            worker_url: remapped.url(),
            roster: EngineRoster::single_cell(&remapped),
            role: Role::<Said>::Loads,
            model_id: "m",
            load_sink: Some(&sink),
            wake: None,
        };
        let mut backoff = Backoff::new();
        let (_leave, mut shutdown_rx) = oneshot::channel::<()>();
        assert!(matches!(
            Rounds::subscription_round(&sub, &mut backoff, &mut shutdown_rx).await,
            Round::Backoff
        ));
        monitor.flush_pushed_for_test();
        assert!(matches!(
            Rounds::subscription_round(&sub, &mut backoff, &mut shutdown_rx).await,
            Round::Backoff
        ));
        monitor.flush_pushed_for_test();
        let report = monitor
            .load_snapshot()
            .get(remapped.url())
            .expect("published partial remap")
            .clone();
        assert_eq!(report.loads.len(), 2);
        assert!(
            report.dp_rank_count_unverified,
            "partial remap across reconnect must stay unverified"
        );
        assert_eq!(report.verified_dp_rank_count(), None);

        // Reconnect to the same [2,3] frontend stays unverified after one rank
        // and re-verifies once both ranks push on the new stream.
        let same = make_worker(
            "grpc://vllm-same-reconnect.invalid:50051",
            vec![
                Script::Stream(vec![batch(2, 2), batch(3, 2)]),
                Script::Stream(vec![batch(2, 2)]),
                Script::Stream(vec![batch(2, 2), batch(3, 2)]),
            ],
        );
        registry.register(Arc::clone(&same));
        let sub = WorkerSubscription {
            worker: &same,
            worker_url: same.url(),
            roster: EngineRoster::single_cell(&same),
            role: Role::<Said>::Loads,
            model_id: "m",
            load_sink: Some(&sink),
            wake: None,
        };
        let _ = Rounds::subscription_round(&sub, &mut backoff, &mut shutdown_rx).await;
        monitor.flush_pushed_for_test();
        assert_eq!(
            monitor
                .load_snapshot()
                .get(same.url())
                .unwrap()
                .verified_dp_rank_count(),
            Some(2)
        );
        let _ = Rounds::subscription_round(&sub, &mut backoff, &mut shutdown_rx).await;
        monitor.flush_pushed_for_test();
        assert_eq!(
            monitor
                .load_snapshot()
                .get(same.url())
                .unwrap()
                .verified_dp_rank_count(),
            None
        );
        let _ = Rounds::subscription_round(&sub, &mut backoff, &mut shutdown_rx).await;
        monitor.flush_pushed_for_test();
        assert_eq!(
            monitor
                .load_snapshot()
                .get(same.url())
                .unwrap()
                .verified_dp_rank_count(),
            Some(2)
        );
    }

    #[tokio::test]
    async fn stream_connect_and_error_fan_out_across_all_roster_members() {
        #[derive(Default)]
        struct ConnectedSink(Mutex<Vec<String>>);

        impl PushedLoadSink for ConnectedSink {
            fn push_load(self: Arc<Self>, _: &Arc<dyn Worker>, _: i32, _: &EngineLoad, _: Instant) {
            }

            fn stream_connected(&self, worker: &Arc<dyn Worker>) {
                self.0
                    .lock()
                    .expect("connected lock")
                    .push(worker.url().to_owned());
            }
        }

        let make_ranks = |base: &str, script: Script| -> Vec<Arc<dyn Worker>> {
            let engine: Arc<dyn EngineConnector> = Arc::new(ScriptedEngine::new(script));
            (0..4)
                .map(|rank| {
                    Arc::new(
                        BasicWorkerBuilder::new(base)
                            .worker_type(WorkerType::Regular)
                            .connection_mode(ConnectionMode::Grpc)
                            .health_config(no_health_check())
                            .dp_config(rank, 4)
                            .engine_connector(Arc::clone(&engine))
                            .build(),
                    ) as Arc<dyn Worker>
                })
                .collect()
        };

        let workers = make_ranks("grpc://dp-connect:9000", Script::Stream(Vec::new()));
        let roster = Arc::new(ArcSwap::from_pointee(EngineRoster::from_workers(&workers)));
        let sink = Arc::new(ConnectedSink::default());
        let weak_sink: Weak<dyn PushedLoadSink> = Arc::downgrade(&sink) as Weak<dyn PushedLoadSink>;
        let sub = WorkerSubscription {
            worker: &workers[0],
            worker_url: workers[0].url(),
            roster,
            role: Role::<Said>::Loads,
            model_id: "m",
            load_sink: Some(&weak_sink),
            wake: None,
        };
        let (_leave, mut shutdown_rx) = oneshot::channel();
        assert!(matches!(
            Rounds::subscription_round(&sub, &mut Backoff::new(), &mut shutdown_rx).await,
            Round::Backoff
        ));
        let expected: Vec<String> = workers.iter().map(|w| w.url().to_owned()).collect();
        assert_eq!(*sink.0.lock().expect("connected lock"), expected);

        let refused = make_ranks(
            "grpc://dp-refused:9000",
            Script::Refuse(Status::unavailable("down")),
        );
        for worker in &refused {
            assert!(!worker
                .runtime_state()
                .expect("runtime state")
                .transport_failure_pending());
        }
        let roster = Arc::new(ArcSwap::from_pointee(EngineRoster::from_workers(&refused)));
        let sub = WorkerSubscription {
            worker: &refused[0],
            worker_url: refused[0].url(),
            roster,
            role: Role::<Said>::Loads,
            model_id: "m",
            load_sink: None,
            wake: None,
        };
        let (_leave, mut shutdown_rx) = oneshot::channel();
        assert!(matches!(
            Rounds::subscription_round(&sub, &mut Backoff::new(), &mut shutdown_rx).await,
            Round::Backoff
        ));
        for (rank, worker) in refused.iter().enumerate() {
            assert!(
                worker
                    .runtime_state()
                    .expect("runtime state")
                    .transport_failure_pending(),
                "rank {rank} must record transport failure on connection error"
            );
        }
    }

    #[tokio::test]
    async fn forward_record_fans_out_pushed_loads_and_liveness_across_all_ranks() {
        let registry = Arc::new(WorkerRegistry::new());
        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::new(LoadReaders::Blind),
            1,
            false,
            false,
        ));
        let workers: Vec<Arc<dyn Worker>> = (0..4)
            .map(|rank| {
                let w: Arc<dyn Worker> = Arc::new(
                    BasicWorkerBuilder::new("grpc://dp-fanout:9000")
                        .connection_mode(ConnectionMode::Grpc)
                        .health_config(no_health_check())
                        .dp_config(rank, 4)
                        .build(),
                );
                w.set_stall(Some(StallReason::Unreachable));
                registry.register(Arc::clone(&w)).expect("register rank");
                w
            })
            .collect();
        let roster = Arc::new(ArcSwap::from_pointee(EngineRoster::from_workers(&workers)));
        let sink: Weak<dyn PushedLoadSink> = Arc::downgrade(&monitor) as Weak<dyn PushedLoadSink>;
        let sub = WorkerSubscription {
            worker: &workers[0],
            worker_url: workers[0].url(),
            roster,
            role: Role::<Said>::Loads,
            model_id: "m",
            load_sink: Some(&sink),
            wake: None,
        };

        for rank in 0..4_i32 {
            let load = EngineLoad {
                running_requests: (rank as u32) + 10,
                load_only: true,
                ..Default::default()
            };
            let batch = KvEventBatch {
                sequence_number: 1,
                dp_rank: Some(rank),
                load: Some(load.clone()),
                ..Default::default()
            };
            Rounds::forward_record(&sub, &batch, &load);
        }

        monitor.flush_pushed_for_test();
        let snap = monitor.load_snapshot();
        for (rank, w) in workers.iter().enumerate() {
            assert!(
                w.stall_reason().is_none(),
                "rank {rank} stall cleared on contact"
            );
            let report = snap.get(w.url()).expect("pushed report for rank");
            assert_eq!(report.version, "pushed");
            assert!(report
                .loads
                .iter()
                .any(|l| l.dp_rank == rank as i32 && l.num_running_reqs == (rank as i32) + 10));
        }

        #[derive(Default)]
        struct TimestampSink(Mutex<Vec<(String, Instant)>>);

        impl PushedLoadSink for TimestampSink {
            fn push_load(
                self: Arc<Self>,
                worker: &Arc<dyn Worker>,
                _: i32,
                _: &EngineLoad,
                received_at: Instant,
            ) {
                self.0
                    .lock()
                    .expect("timestamp lock")
                    .push((worker.url().to_owned(), received_at));
            }

            fn stream_connected(&self, _: &Arc<dyn Worker>) {}
        }

        let unpinned: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://dp-fanout:9000")
                .connection_mode(ConnectionMode::Grpc)
                .health_config(no_health_check())
                .build(),
        );
        let shared = Arc::new(TimestampSink::default());
        let shared_weak: Weak<dyn PushedLoadSink> =
            Arc::downgrade(&shared) as Weak<dyn PushedLoadSink>;
        let mixed_sub = WorkerSubscription {
            worker: &workers[0],
            worker_url: workers[0].url(),
            roster: Arc::new(ArcSwap::from_pointee(EngineRoster::from_workers(&[
                Arc::clone(&workers[1]),
                Arc::clone(&unpinned),
            ]))),
            role: Role::<Said>::Loads,
            model_id: "m",
            load_sink: Some(&shared_weak),
            wake: None,
        };
        let load = EngineLoad {
            running_requests: 3,
            load_only: true,
            ..Default::default()
        };
        let batch = KvEventBatch {
            sequence_number: 2,
            dp_rank: Some(1),
            load: Some(load.clone()),
            ..Default::default()
        };
        Rounds::forward_record(&mixed_sub, &batch, &load);
        let negative = KvEventBatch {
            sequence_number: 3,
            dp_rank: Some(-1),
            load: Some(load.clone()),
            ..Default::default()
        };
        Rounds::forward_record(&mixed_sub, &negative, &load);
        let pushed = shared.0.lock().expect("timestamp lock");
        assert_eq!(pushed.len(), 2);
        assert_eq!(pushed[0].0, workers[1].url());
        assert_eq!(pushed[1].0, unpinned.url());
        assert_eq!(pushed[0].1, pushed[1].1);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn applied_event_liveness_routes_to_event_rank_and_falls_back_to_carrier() {
        let workers: Vec<Arc<dyn Worker>> = (0..4)
            .map(|rank| {
                let w: Arc<dyn Worker> = Arc::new(
                    BasicWorkerBuilder::new("grpc://dp-events:9000")
                        .connection_mode(ConnectionMode::Grpc)
                        .health_config(no_health_check())
                        .dp_config(rank, 4)
                        .build(),
                );
                w.set_stall(Some(StallReason::Unreachable));
                w
            })
            .collect();

        let sink = Said::default();
        let sub = WorkerSubscription {
            worker: &workers[0],
            worker_url: workers[0].url(),
            roster: Arc::new(ArcSwap::from_pointee(EngineRoster::from_workers(&workers))),
            role: Role::Index { sink: &sink, id: 7 },
            model_id: "m",
            load_sink: None,
            wake: None,
        };

        let drain_one = |batch: KvEventBatch| async {
            let (_transport, client) = connected(Script::Stream(vec![Ok(batch)]));
            let (_keep, mut shutdown_rx) = oneshot::channel();
            let Subscribed::Stream(stream) = subscribe_with_deadline(
                client.as_ref(),
                0,
                SubscriptionKind::Events,
                None,
                None,
                &mut shutdown_rx,
                Duration::from_secs(5),
            )
            .await
            else {
                panic!("the server answers with a stream");
            };
            let mut snapshot = None;
            let drained = tokio::time::timeout(
                Duration::from_secs(5),
                Rounds::drain_stream(&sub, stream, &mut snapshot, &mut shutdown_rx),
            )
            .await
            .expect("the finite stream ends");
            assert!(matches!(
                drained,
                Drained::Ended {
                    result: StreamResult::Ended,
                    applied: true,
                }
            ));
        };

        let mut rank1_event = stored_batch(&[(42, 16)]);
        rank1_event.dp_rank = Some(1);
        drain_one(rank1_event).await;
        assert!(workers[1].stall_reason().is_none(), "rank 1 recovers");
        assert_eq!(
            workers[0].stall_reason(),
            Some(StallReason::Unreachable),
            "carrier rank 0 remains stalled"
        );
        assert_eq!(workers[2].stall_reason(), Some(StallReason::Unreachable));
        assert_eq!(workers[3].stall_reason(), Some(StallReason::Unreachable));

        let mut unknown_rank_event = stored_batch(&[(99, 16)]);
        unknown_rank_event.dp_rank = Some(9);
        drain_one(unknown_rank_event).await;
        assert!(
            workers[0].stall_reason().is_none(),
            "unmatched rank falls back to carrier"
        );
        assert_eq!(workers[2].stall_reason(), Some(StallReason::Unreachable));
        assert_eq!(workers[3].stall_reason(), Some(StallReason::Unreachable));
    }

    /// A [`ScriptedEngine`] wrapper that records each subscribe call's Tokio
    /// instant so paused-clock tests can read exact scheduled waits.
    #[derive(Clone, Debug)]
    struct TimedEngine(Arc<TimedEngineInner>);

    #[derive(Debug)]
    struct TimedEngineInner {
        inner: ScriptedEngine,
        times: Mutex<Vec<tokio::time::Instant>>,
        called: tokio::sync::Notify,
    }

    impl TimedEngine {
        fn new(script: Script) -> Self {
            Self(Arc::new(TimedEngineInner {
                inner: ScriptedEngine::new(script),
                times: Mutex::new(Vec::new()),
                called: tokio::sync::Notify::new(),
            }))
        }

        async fn wait_calls(&self, count: usize) {
            loop {
                let notified = self.0.called.notified();
                tokio::pin!(notified);
                notified.as_mut().enable();
                if self.0.times.lock().unwrap().len() >= count {
                    return;
                }
                notified.await;
            }
        }

        fn call_times(&self) -> Vec<tokio::time::Instant> {
            self.0.times.lock().unwrap().clone()
        }
    }

    #[async_trait::async_trait]
    impl EngineConnection for TimedEngine {
        fn carries_admin_calls(&self) -> bool {
            self.0.inner.carries_admin_calls()
        }
        fn is_alive(&self) -> bool {
            self.0.inner.is_alive()
        }
        async fn health_answer(&self) -> Result<HealthAnswer, Status> {
            self.0.inner.health_answer().await
        }
        async fn get_loads(&self) -> Result<WorkerLoadResponse, Status> {
            self.0.inner.get_loads().await
        }
        async fn flush_cache(&self, timeout_s: f32) -> Result<AdminAnswer, Status> {
            self.0.inner.flush_cache(timeout_s).await
        }
        async fn start_profile(&self, options: &ProfileOptions) -> Result<AdminAnswer, Status> {
            self.0.inner.start_profile(options).await
        }
        async fn stop_profile(&self) -> Result<AdminAnswer, Status> {
            self.0.inner.stop_profile().await
        }
        async fn model_labels(&self) -> Result<std::collections::HashMap<String, String>, Status> {
            self.0.inner.model_labels().await
        }
        async fn server_labels(&self) -> Result<std::collections::HashMap<String, String>, Status> {
            self.0.inner.server_labels().await
        }
        async fn subscribe_kv_events(
            &self,
            start_seq: u64,
        ) -> Result<tonic::Streaming<KvEventBatch>, Status> {
            self.0
                .times
                .lock()
                .unwrap()
                .push(tokio::time::Instant::now());
            self.0.called.notify_waiters();
            self.0.inner.subscribe_kv_events(start_seq).await
        }
        async fn subscribe_load_records(&self) -> Result<LoadRecordStream, Status> {
            self.0
                .times
                .lock()
                .unwrap()
                .push(tokio::time::Instant::now());
            self.0.called.notify_waiters();
            self.0.inner.subscribe_load_records().await
        }
    }

    #[async_trait::async_trait]
    impl EngineConnector for TimedEngine {
        async fn connect_grpc(
            &self,
            _base_url: &str,
            _runtime: RuntimeType,
        ) -> Result<Arc<dyn EngineConnection>, String> {
            Ok(Arc::new(self.clone()))
        }
        async fn connect_zmq(&self, _link: ZmqLink) -> Result<Arc<dyn EngineConnection>, String> {
            Err("unused".into())
        }
        async fn dial_grpc(&self, _base_url: &str, _timeout: Duration) -> Result<(), String> {
            Ok(())
        }
    }

    /// Run one subscriber loop against `script` until `calls` subscribe attempts
    /// have landed, and return the virtual-clock waits between consecutive calls.
    async fn collect_reconnect_gaps(
        script: Script,
        backoff: &mut Backoff,
        calls: usize,
    ) -> Vec<Duration> {
        let engine = TimedEngine::new(script);
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(URL)
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Grpc)
                .health_config(no_health_check())
                .engine_connector(Arc::new(engine.clone()))
                .build(),
        );
        let (leave, mut leaving) = oneshot::channel();
        let loop_fut = Rounds::subscription_loop(
            Arc::clone(&worker),
            worker.url().to_string(),
            EngineRoster::single_cell(&worker),
            Some((Arc::new(Said::default()), 7)),
            "m".to_string(),
            &mut leaving,
            None,
            backoff,
        );
        let stop = async {
            engine.wait_calls(calls).await;
            let _ = leave.send(());
        };
        tokio::join!(loop_fut, stop);
        let times = engine.call_times();
        assert!(
            times.len() >= calls,
            "expected at least {calls} calls, got {}",
            times.len()
        );
        times[..calls]
            .windows(2)
            .map(|pair| pair[1].duration_since(pair[0]))
            .collect()
    }

    /// Equal jitter hits both extremes (`step / 2` and `step`), holds bounds
    /// across all steps and seeds, keeps varying at the 5 s cap, and gives
    /// default subscribers distinct sequences.
    #[test]
    fn jitter_holds_step_bounds_varies_across_seeds_and_at_the_cap() {
        use std::collections::HashSet;

        let all_steps = [100_u64, 200, 400, 800, 1_600, 3_200, 5_000];
        for step in all_steps {
            assert_eq!(jittered_delay_ms(step, 0), step / 2);
            assert_eq!(jittered_delay_ms(step, u64::MAX), step);
        }

        let mut step0_draws = HashSet::new();
        for seed in 0..64_u64 {
            let mut backoff = Backoff::with_seed(seed);
            step0_draws.insert(backoff.delay_ms());
            let mut expected_step = INITIAL_RECONNECT_DELAY_MS;
            let mut cap_draws = HashSet::new();
            for _ in 0..12 {
                assert_eq!(backoff.step_ms(), expected_step);
                let wait = backoff.delay_ms();
                assert!(
                    (expected_step / 2..=expected_step).contains(&wait),
                    "seed {seed} step {expected_step}: wait {wait} out of [{}, {}]",
                    expected_step / 2,
                    expected_step,
                );
                if expected_step == MAX_RECONNECT_DELAY_MS {
                    cap_draws.insert(wait);
                }
                backoff.grow();
                expected_step = expected_step.saturating_mul(2).min(MAX_RECONNECT_DELAY_MS);
            }
            assert!(
                cap_draws.len() > 1,
                "seed {seed}: cap waits should vary across retries, got {cap_draws:?}"
            );
        }
        assert!(
            step0_draws.len() > 1,
            "initial waits should vary across seeds, got {step0_draws:?}"
        );

        let sample_default = || {
            let mut b = Backoff::new();
            (0..8)
                .map(|_| {
                    let ms = b.delay_ms();
                    b.grow();
                    ms
                })
                .collect::<Vec<_>>()
        };
        assert_ne!(
            sample_default(),
            sample_default(),
            "two default Backoff instances must draw distinct wait sequences"
        );
    }

    /// Two subscribers starting together after a shared failure must not
    /// reconnect in lockstep; with fixed seeds their waits differ, and every
    /// wait stays within `[step / 2, step]`.
    #[tokio::test(start_paused = true)]
    async fn two_subscribers_do_not_reconnect_in_lockstep() {
        let mut backoff_a = Backoff::with_seed(1);
        let mut backoff_b = Backoff::with_seed(2);
        let refusal = Script::Refuse(Status::unavailable("relay restarting"));
        let (gaps_a, gaps_b) = tokio::join!(
            collect_reconnect_gaps(refusal.clone(), &mut backoff_a, 9),
            collect_reconnect_gaps(refusal, &mut backoff_b, 9),
        );
        assert_ne!(
            gaps_a, gaps_b,
            "two subscribers reconnected in lockstep: both waited {gaps_a:?}"
        );
        assert_ne!(
            gaps_a[0], gaps_b[0],
            "even the first reconnect wait should spread across subscribers"
        );
        for (label, gaps) in [("a", &gaps_a), ("b", &gaps_b)] {
            let mut step = INITIAL_RECONNECT_DELAY_MS;
            for (index, &gap) in gaps.iter().enumerate() {
                let floor = Duration::from_millis(step / 2);
                let ceiling = Duration::from_millis(step);
                assert!(
                    gap >= floor && gap <= ceiling,
                    "subscriber {label} retry {index}: gap {gap:?} out of [{floor:?}, {ceiling:?}]"
                );
                step = step.saturating_mul(2).min(MAX_RECONNECT_DELAY_MS);
            }
        }
    }

    /// After backing off through failed attempts, a healthy stream that
    /// delivers a batch resets the backoff to the initial step so the next
    /// reconnect waits at most `INITIAL_RECONNECT_DELAY_MS` (and at least half).
    #[tokio::test(start_paused = true)]
    async fn a_healthy_stream_resets_the_jittered_backoff_to_the_initial_step() {
        let refused = Script::Refuse(Status::unavailable("relay restarting"));
        let healthy = Script::Stream(vec![Ok(stored_batch(&[(1, 16)]))]);
        let script = Script::Sequence(vec![
            refused.clone(),
            refused.clone(),
            refused,
            healthy,
            Script::Open,
        ]);
        let mut backoff = Backoff::with_seed(7);
        let gaps = collect_reconnect_gaps(script, &mut backoff, 5).await;

        let expected_steps = [100_u64, 200, 400, INITIAL_RECONNECT_DELAY_MS];
        for (index, (&gap, &step)) in gaps.iter().zip(&expected_steps).enumerate() {
            let floor = Duration::from_millis(step / 2);
            let ceiling = Duration::from_millis(step);
            assert!(
                gap >= floor && gap <= ceiling,
                "gap {index}: {gap:?} out of [{floor:?}, {ceiling:?}] (all gaps: {gaps:?})"
            );
        }
        assert_eq!(
            backoff.step_ms(),
            INITIAL_RECONNECT_DELAY_MS * 2,
            "after sleeping the reset initial step, backoff grows to step 1"
        );
    }
}
