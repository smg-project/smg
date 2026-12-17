//! The subscription task of one worker: connect, read the stream, reconnect
//! with backoff, hand the pushed load records on, say to the sink what the
//! stream brought, and say to it that the worker left.

use std::{
    pin::Pin,
    sync::{Arc, Weak},
    time::{Duration, Instant},
};

use futures::FutureExt as _;
use tokio::{
    sync::{oneshot, Semaphore},
    task::coop::cooperative,
};
use tracing::{error, info, warn};

use super::port::{BatchFacts, BatchOutcome, KvEventSink, ResyncReason, SnapshotChunk};
use crate::{
    common_proto::{kv_cache_event, EngineLoad, KvEventBatch, KvSnapshotChunk},
    connection::engine::{EngineConnection, LoadRecordStream, PrimaryStatusKind},
    health::liveness,
    identity::{basic::Worker, endpoint::Endpoint},
    load::monitor::WorkerMonitor,
    metrics::writers::Metrics,
    registry::Generation,
    runtime::{StallReason, WorkerRuntime},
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
/// awaited), so that only a contact after this point ends a wait: the
/// connect of a stream that then failed was a contact, and says nothing
/// about the worker now.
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

/// The least a reconnect waits, contact or not: a server that keeps closing
/// the stream of a worker that is otherwise talking must not be hammered.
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
    match code {
        tonic::Code::Ok => "ok",
        tonic::Code::Cancelled => "cancelled",
        tonic::Code::Unknown => "unknown",
        tonic::Code::InvalidArgument => "invalid_argument",
        tonic::Code::DeadlineExceeded => "deadline_exceeded",
        tonic::Code::NotFound => "not_found",
        tonic::Code::AlreadyExists => "already_exists",
        tonic::Code::PermissionDenied => "permission_denied",
        tonic::Code::ResourceExhausted => "resource_exhausted",
        tonic::Code::FailedPrecondition => "failed_precondition",
        tonic::Code::Aborted => "aborted",
        tonic::Code::OutOfRange => "out_of_range",
        tonic::Code::Unimplemented => "unimplemented",
        tonic::Code::Internal => "internal",
        tonic::Code::Unavailable => "unavailable",
        tonic::Code::DataLoss => "data_loss",
        tonic::Code::Unauthenticated => "unauthenticated",
    }
}

/// What a round of a worker's subscription asks the loop to do next.
enum Round {
    /// Start the next round at once.
    Again,
    /// Sleep the reconnect backoff first (woken early by primary contact), then grow it.
    Backoff,
    /// Sleep the full reconnect backoff ignoring primary contact wakes, then grow it.
    /// Used after an isolated KV-event transport failure when no primary outage or
    /// unreachable veto needs wake-on-contact recovery (either the primary answered
    /// `get_loads()`, or it returned an inconclusive status with no transport
    /// failure pending and no `Unreachable` veto), so streaming tokens on the
    /// primary cannot pin sibling retries at the 100 ms floor.
    BackoffQuiet,
    /// The worker is leaving: end the task.
    Shutdown,
    /// The backend serves no KV events: end the subscription loop and, when the
    /// channel isolates KV events, retain the already-acquired connection for
    /// any pending primary recovery without a second client lookup.
    Unsupported(Option<Arc<dyn EngineConnection>>),
}

/// How [`Rounds::rounds_to_end`] exited.
enum LoopEnd {
    /// The worker is shutting down.
    Shutdown,
    /// The backend returned `Unimplemented`; carries the isolated engine
    /// connection when one was already acquired in the final round.
    Unsupported(Option<Arc<dyn EngineConnection>>),
}

/// Raw outcome of one `get_loads()` probe on the primary channel before
/// applying worker liveness updates.
enum PrimaryProbeResult {
    /// Primary `get_loads()` answered (`Ok` or `PrimaryStatusKind::ServerReply`).
    Reachable,
    /// Primary `get_loads()` confirmed a failure
    /// (`PrimaryStatusKind::TransportFailure`, including a tagged servicer
    /// engine-link `Unavailable`).
    Failed,
    /// Primary `get_loads()` was inconclusive or timed out.
    Inconclusive { timed_out: bool },
}

/// Result of probing the primary channel via `get_loads()` for an isolated KV
/// subscription, after applying liveness updates (unless shut down first).
enum PrimaryProbeOutcome {
    /// Worker is shutting down while confirming primary reachability.
    Shutdown,
    /// Primary `get_loads()` answered (`Ok` or `PrimaryStatusKind::ServerReply`);
    /// `liveness::on_contact` has been recorded.
    Reachable,
    /// Primary `get_loads()` confirmed a failure
    /// (`PrimaryStatusKind::TransportFailure`, including a tagged servicer
    /// engine-link `Unavailable`); `liveness::on_contact_failed` has been
    /// recorded.
    Failed,
    /// Primary `get_loads()` was inconclusive or timed out; worker liveness
    /// was left unchanged.
    Inconclusive { timed_out: bool },
}

/// Result of checking whether a KV-subscription transport error should affect
/// worker-wide liveness.
enum KvTransportOutcome {
    /// Worker is shutting down while confirming primary reachability.
    Shutdown,
    /// Back off without primary contact wakes (`Round::BackoffQuiet`): either
    /// `get_loads()` confirmed the primary is reachable, or it returned an
    /// inconclusive status while the worker has no transport failure pending
    /// and is not `Unreachable`.
    Quiet,
    /// Back off with primary contact wakes (`Round::Backoff`): worker-wide
    /// liveness was notified, primary confirmation timed out, or primary
    /// confirmation was inconclusive while a transport failure is pending or
    /// the worker is `Unreachable`.
    Other,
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

/// Drives primary-channel `get_loads()` confirmation for an isolated KV
/// subscription with a pending transport failure or `Unreachable` veto.
///
/// Holding the in-flight probe inside this state preserves the RPC and its
/// original `SUBSCRIBE_DEADLINE` if a short-lived stream ends before
/// `get_loads()` answers, preventing a second full RPC from pushing recovery
/// past the stall threshold.
struct PrimaryConfirmer<'a> {
    worker: &'a Arc<dyn Worker>,
    backend_client: &'a dyn EngineConnection,
    wake: Option<&'a Arc<tokio::sync::Notify>>,
    retry: Backoff,
    in_flight: Option<Pin<Box<dyn std::future::Future<Output = PrimaryProbeResult> + Send + 'a>>>,
}

impl<'a> PrimaryConfirmer<'a> {
    fn new(
        worker: &'a Arc<dyn Worker>,
        backend_client: &'a dyn EngineConnection,
        wake: Option<&'a Arc<tokio::sync::Notify>>,
    ) -> Self {
        Self {
            worker,
            backend_client,
            wake,
            retry: Backoff::new(),
            in_flight: None,
        }
    }

    /// Retry guarded primary confirmation with bounded exponential backoff
    /// until the pending failure/veto clears (either via `Reachable` or
    /// concurrent contact on another path) or worker removal (`Shutdown`).
    ///
    /// Used when KV subscription itself is permanently unsupported
    /// (`Unimplemented`) while a prior failure/veto is still pending: because
    /// load polling skips `NotReady` workers, exiting after a single
    /// inconclusive or failed probe would strand a later-recovered primary.
    async fn confirm_until_cleared(
        &mut self,
        what: &'static str,
        shutdown_rx: &mut oneshot::Receiver<()>,
    ) -> PrimaryProbeOutcome {
        while Rounds::has_pending_primary_failure(self.worker) {
            match self.finish_one_bounded_probe(what, shutdown_rx).await {
                PrimaryProbeOutcome::Shutdown => return PrimaryProbeOutcome::Shutdown,
                PrimaryProbeOutcome::Reachable => return PrimaryProbeOutcome::Reachable,
                PrimaryProbeOutcome::Failed | PrimaryProbeOutcome::Inconclusive { .. } => {
                    let sleep_done = tokio::select! {
                        biased;
                        _ = &mut *shutdown_rx => return PrimaryProbeOutcome::Shutdown,
                        done = Rounds::until_primary_failure_clears(
                            self.worker,
                            self.wake,
                            tokio::time::sleep(self.retry.delay()),
                        ) => done,
                    };
                    if sleep_done.is_none() {
                        return PrimaryProbeOutcome::Reachable;
                    }
                    self.retry.grow();
                }
            }
        }
        PrimaryProbeOutcome::Reachable
    }

    /// Drive one primary probe to completion (reusing any in-flight probe and
    /// its original deadline), racing against concurrent contact via `wake` and
    /// rechecking pending failure state before returning a result.
    ///
    /// Returns `None` if another path (stream contact, load poll, or health
    /// probe) already cleared the pending failure/veto.
    async fn poll_one_probe(&mut self, what: &'static str) -> Option<PrimaryProbeResult> {
        let worker = self.worker;
        let backend_client = self.backend_client;
        let probe = self.in_flight.get_or_insert_with(|| {
            Box::pin(Rounds::query_primary_once(
                worker.url(),
                backend_client,
                what,
            ))
        });
        let result = Rounds::until_primary_failure_clears(worker, self.wake, probe.as_mut()).await;
        self.in_flight = None;
        let result = result?;
        // Recheck after the probe finishes: contact recorded on the stream or
        // another primary path while `get_loads()` was suspended supersedes a
        // delayed failure.
        Rounds::has_pending_primary_failure(worker).then_some(result)
    }

    /// Concurrently confirm primary reachability while an isolated stream
    /// drains with a pending failure or `Unreachable` veto.
    ///
    /// Resolves (`()`) **only** when primary confirmation returns `Failed`
    /// while the failure/veto is still pending, signalling the caller to abort
    /// the premature stream and retry with backoff. On `Reachable` or when
    /// genuine stream/primary contact clears the failure, pends forever so the
    /// stream continues draining; on `Inconclusive`, retries with bounded
    /// exponential backoff while the failure or veto remains.
    async fn watch_while_draining(&mut self) {
        while let Some(result) = self.poll_one_probe("kv reconnect").await {
            match result {
                PrimaryProbeResult::Reachable => {
                    liveness::on_contact(self.worker);
                    break;
                }
                PrimaryProbeResult::Failed => {
                    liveness::on_contact_failed(self.worker, "kv reconnect");
                    return;
                }
                PrimaryProbeResult::Inconclusive { .. } => {
                    if Rounds::until_primary_failure_clears(
                        self.worker,
                        self.wake,
                        tokio::time::sleep(self.retry.delay()),
                    )
                    .await
                    .is_none()
                    {
                        break;
                    }
                    self.retry.grow();
                }
            }
        }
        std::future::pending::<()>().await;
    }

    /// Finish at most one bounded, shutdown-cancellable primary probe after a
    /// short-lived stream ends without genuine contact, reusing any in-flight
    /// probe and its original deadline and never re-arming a failure after
    /// concurrent contact has restored the worker.
    async fn finish_one_bounded_probe(
        &mut self,
        what: &'static str,
        shutdown_rx: &mut oneshot::Receiver<()>,
    ) -> PrimaryProbeOutcome {
        let maybe_result = tokio::select! {
            biased;
            _ = &mut *shutdown_rx => return PrimaryProbeOutcome::Shutdown,
            result = self.poll_one_probe(what) => result,
        };
        match maybe_result {
            None => PrimaryProbeOutcome::Reachable,
            Some(result) => Rounds::apply_primary_probe(self.worker, what, result),
        }
    }
}

/// The reconnect backoff: the delay the next wait sleeps, doubled after each
/// wait up to the cap, and back at the initial delay once a stream delivered
/// a batch or the worker asked for a fresh start.
struct Backoff {
    delay_ms: u64,
}

impl Backoff {
    const fn new() -> Self {
        Self {
            delay_ms: INITIAL_RECONNECT_DELAY_MS,
        }
    }

    fn delay(&self) -> Duration {
        Duration::from_millis(self.delay_ms)
    }

    fn delay_ms(&self) -> u64 {
        self.delay_ms
    }

    fn grow(&mut self) {
        self.delay_ms = (self.delay_ms * 2).min(MAX_RECONNECT_DELAY_MS);
    }

    fn reset(&mut self) {
        self.delay_ms = INITIAL_RECONNECT_DELAY_MS;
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

/// What one worker's subscription task holds for its whole life, borrowed by
/// every round: the worker, what its stream feeds and its contact source.
struct WorkerSubscription<'a, S: KvEventSink> {
    worker: &'a Arc<dyn Worker>,
    worker_url: &'a str,
    role: Role<'a, S>,
    model_id: &'a str,
    load_sink: Option<&'a Weak<dyn PushedLoadSink>>,
    wake: Option<&'a Arc<tokio::sync::Notify>>,
}

/// Sleep `delay`, unless the worker leaves first: `true` when it did. A
/// contact with the worker ends the sleep early, but never before
/// `RECONNECT_FLOOR`, and only one made after the sleep began: the connect
/// of a stream that then failed does not count.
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
    // Discard any contact permit queued before this subscribe attempt (for
    // example from `on_probe_passed` before `BackoffQuiet`) so only fresh
    // contact heard while the call hangs can trigger the retry grace.
    drain_contact(wake);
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
    /// alone. Exits when `shutdown_rx` fires or the backend returns
    /// `Unimplemented`; after an `Unimplemented` on an isolated connection
    /// with a primary failure or `Unreachable` veto still pending, it raises
    /// the unavailable gauge immediately and drives sink retirement and
    /// primary confirmation concurrently (retaining the original isolated
    /// connection) until both complete or `shutdown_rx` ends recovery. A panic
    /// inside a round is an exit too: the sink hears that the worker left,
    /// then the panic goes on to the task that runs the loop. This is the one
    /// place that ends the task.
    pub(super) async fn subscription_loop<S>(
        worker: Arc<dyn Worker>,
        worker_url: String,
        feed: Option<KvEventFeed<S>>,
        model_id: String,
        mut shutdown_rx: oneshot::Receiver<()>,
        load_sink: Option<Weak<dyn PushedLoadSink>>,
    ) where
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
            role,
            model_id: &model_id,
            load_sink: load_sink.as_ref(),
            wake: wake.as_ref(),
        };

        // A panic inside a round is held until the sink has heard that the
        // worker left: its blocks do not stay in the sink behind a task that
        // feeds it no more.
        let ended =
            std::panic::AssertUnwindSafe(Self::rounds_to_end(&subscription, &mut shutdown_rx))
                .catch_unwind()
                .await;
        let events = feed.is_some();
        let unsupported_client = match ended {
            Ok(LoopEnd::Shutdown) => {
                if let Some((sink, id)) = feed {
                    Self::remove_from_sink(sink, id, &worker_url).await;
                }
                return;
            }
            Ok(LoopEnd::Unsupported(client)) => client,
            Err(panic) => {
                if let Some((sink, id)) = feed {
                    Self::remove_from_sink(sink, id, &worker_url).await;
                }
                // On to the task that runs the loop, which reports it.
                std::panic::resume_unwind(panic);
            }
        };
        // The gauge is the events subscription's: a loads-only one a backend
        // refuses leaves the worker on the poll, which is the designed
        // fallback. Publish it immediately — never behind cleanup permits or
        // primary recovery retries.
        if events {
            Metrics::set_kv_events_unavailable(&worker_url, true);
        }
        // Drive sink retirement and any pending isolated primary confirmation
        // concurrently using the already-acquired connection so neither
        // `SINK_REMOVAL_PERMITS` / blocking deletion nor recovery retries can
        // delay the other, and transient lookup failures cannot abort recovery.
        let remove_fut = async {
            if let Some((sink, id)) = feed {
                Self::remove_from_sink(sink, id, &worker_url).await;
            }
        };
        let confirm_fut = async {
            if let Some(backend_client) = unsupported_client {
                if Self::has_pending_primary_failure(&worker) {
                    let mut confirmer =
                        PrimaryConfirmer::new(&worker, backend_client.as_ref(), wake.as_ref());
                    let _ = confirmer
                        .confirm_until_cleared("kv unsupported", &mut shutdown_rx)
                        .await;
                }
            }
        };
        tokio::join!(remove_fut, confirm_fut);
    }

    /// Round after round until the task is to end. Each round
    /// (`subscription_round`) gets the engine connection, subscribes under
    /// the deadline and drains one stream, then says what comes next; this
    /// is the one place that sleeps the reconnect backoff.
    async fn rounds_to_end<S: KvEventSink<Batch = KvEventBatch>>(
        sub: &WorkerSubscription<'_, S>,
        shutdown_rx: &mut oneshot::Receiver<()>,
    ) -> LoopEnd {
        let mut backoff = Backoff::new();
        loop {
            match Self::subscription_round(sub, &mut backoff, shutdown_rx).await {
                Round::Again => {}
                Round::Backoff => {
                    if sleep_or_shutdown(backoff.delay(), sub.wake, shutdown_rx).await {
                        return LoopEnd::Shutdown;
                    }
                    backoff.grow();
                }
                Round::BackoffQuiet => {
                    if sleep_or_shutdown(backoff.delay(), None, shutdown_rx).await {
                        return LoopEnd::Shutdown;
                    }
                    backoff.grow();
                }
                Round::Shutdown => return LoopEnd::Shutdown,
                Round::Unsupported(client) => return LoopEnd::Unsupported(client),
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

        if backend_client.isolates_kv_events() {
            // Establish the sibling KV-event connection under its own connect
            // timeout before entering `subscribe_with_deadline`, so slow DNS or
            // TCP setup is not cancelled by the 500 ms contact grace while
            // inference traffic is streaming on the primary connection.
            let prepared = tokio::select! {
                res = backend_client.prepare_kv_events_channel() => res,
                _ = &mut *shutdown_rx => return Round::Shutdown,
            };
            if let Err(e) = prepared {
                // Guard recovery probes with `PrimaryConfirmer` whenever an
                // earlier failure/veto is still pending so a delayed primary
                // failure cannot overwrite newer concurrent contact.
                let outcome = if Self::has_pending_primary_failure(sub.worker) {
                    let mut confirmer =
                        PrimaryConfirmer::new(sub.worker, backend_client.as_ref(), sub.wake);
                    Self::kv_transport_outcome_from_probe(
                        sub.worker,
                        confirmer
                            .finish_one_bounded_probe("kv connect", shutdown_rx)
                            .await,
                    )
                } else {
                    Self::maybe_report_kv_transport_failure(
                        sub.worker,
                        backend_client.as_ref(),
                        &e,
                        "kv connect",
                        shutdown_rx,
                    )
                    .await
                };
                let next = match outcome {
                    KvTransportOutcome::Shutdown => return Round::Shutdown,
                    KvTransportOutcome::Quiet => Round::BackoffQuiet,
                    KvTransportOutcome::Other => Round::Backoff,
                };
                warn!(
                    worker_url = %Endpoint::redacted_str(worker_url),
                    error = %e,
                    delay_ms = backoff.delay_ms(),
                    "Failed to connect dedicated KV event channel, retrying"
                );
                return next;
            }
        }

        let start_seq = sub.role.resume_sequence();
        // Enable the load transition timeline before opening a load-carrying
        // stream so even the first pushed record (backdated by the one-way
        // latency margin) reconciles against retained history.
        if sub.load_sink.and_then(Weak::upgrade).is_some() {
            sub.worker.enable_load_timeline();
        }
        // The streams are the connection's own calls: one whose wire carries
        // none refuses them as unimplemented, and is read as an engine that
        // serves none.
        let subscribed = subscribe_with_deadline(
            backend_client.as_ref(),
            start_seq,
            sub.role.kind(),
            sub.worker.dp_rank(),
            sub.wake,
            shutdown_rx,
            SUBSCRIBE_DEADLINE,
        )
        .await;
        let (stream, needs_primary_confirm) = match subscribed {
            Subscribed::Stream(stream) => {
                // On an isolated channel with a pending transport failure or
                // `Unreachable` veto, stream response headers alone do not
                // prove the primary channel or engine link is up (a
                // `loads_only` stream succeeds before a servicer's engine
                // handshake completes). Do not record contact on headers alone;
                // instead drive primary `get_loads()` confirmation concurrently
                // with draining the stream so:
                // - genuine load records or applied KV batches count as contact
                //   immediately without waiting behind a slow `get_loads()`;
                // - a confirmed primary/engine-link failure drops the premature
                //   stream and backs off while preserving the veto and open
                //   circuit breaker;
                // - an inconclusive probe keeps the stream open and retries
                //   with bounded backoff until confirmation succeeds, genuine
                //   contact arrives, or the worker shuts down.
                let needs_primary_confirm = backend_client.isolates_kv_events()
                    && Self::has_pending_primary_failure(sub.worker);
                if !needs_primary_confirm {
                    liveness::on_contact(sub.worker);
                }
                info!(
                    worker_url = %Endpoint::redacted_str(worker_url),
                    start_seq,
                    pending_primary_confirm = needs_primary_confirm,
                    "KV event stream connected"
                );
                Metrics::record_kv_event_subscription(worker_url);
                // The backoff is not reset here: a connect is no proof of
                // a working stream (one that fails on its first message
                // would be retried at the initial delay forever); it is
                // reset once the stream has delivered a batch.
                if let Role::Index { sink, id } = sub.role {
                    sink.reconnected(id);
                }
                (stream, needs_primary_confirm)
            }
            Subscribed::Contacted => return Round::Again,
            Subscribed::Shutdown => return Round::Shutdown,
            Subscribed::Refused(e) => {
                // If the backend doesn't implement SubscribeKvEvents (some engines don't),
                // stop retrying — this RPC will never succeed.
                if e.code() == tonic::Code::Unimplemented {
                    match sub.role {
                        // The one line an operator gets for a worker whose
                        // cache the cache-aware policy cannot see: it names
                        // the model and carries the servicer's own reason
                        // (the publisher is off, or the engine cannot serve
                        // this model's cache groups). The model itself stays
                        // on its event index while any other worker of it
                        // publishes; only when none does is it routed on the
                        // approximate prefix tree.
                        Role::Index { .. } => warn!(
                            worker_url = %Endpoint::redacted_str(worker_url),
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
                            worker_url = %Endpoint::redacted_str(worker_url),
                            "Backend does not implement SubscribeKvEvents, \
                             disabling the load stream for this worker; its load \
                             stays polled"
                        ),
                    }
                    // Return immediately with the retained isolated connection
                    // so `subscription_loop` raises `smg_kv_events_unavailable`
                    // and drives sink retirement concurrently with any pending
                    // primary recovery without a second client lookup.
                    let retained = backend_client
                        .isolates_kv_events()
                        .then_some(backend_client);
                    return Round::Unsupported(retained);
                }
                if e.code() == tonic::Code::OutOfRange {
                    warn!(
                        worker_url = %Endpoint::redacted_str(worker_url),
                        start_seq,
                        "KV event replay cursor expired; clearing worker state and requesting a current snapshot"
                    );
                    if let Role::Index { sink, id } = sub.role {
                        sink.resync(id, None, ResyncReason::OutOfRange);
                    }
                    backoff.reset();
                    return Round::Again;
                }
                // While an earlier failure/veto is pending on an isolated KV
                // connection, run one guarded primary confirmation per retry
                // round even on non-connection KV refusals (e.g. `Internal`
                // from a failed ZMQ KV publisher) so a recovered primary is
                // not stranded behind a broken KV relay and a delayed probe
                // cannot overwrite newer concurrent contact.
                let outcome = if backend_client.isolates_kv_events()
                    && Self::has_pending_primary_failure(sub.worker)
                {
                    let mut confirmer =
                        PrimaryConfirmer::new(sub.worker, backend_client.as_ref(), sub.wake);
                    Self::kv_transport_outcome_from_probe(
                        sub.worker,
                        confirmer
                            .finish_one_bounded_probe("kv subscribe", shutdown_rx)
                            .await,
                    )
                } else {
                    Self::maybe_report_kv_transport_failure(
                        sub.worker,
                        backend_client.as_ref(),
                        &e,
                        "kv subscribe",
                        shutdown_rx,
                    )
                    .await
                };
                let next = match outcome {
                    KvTransportOutcome::Shutdown => return Round::Shutdown,
                    KvTransportOutcome::Quiet => Round::BackoffQuiet,
                    KvTransportOutcome::Other => Round::Backoff,
                };
                warn!(
                    worker_url = %Endpoint::redacted_str(worker_url),
                    error = %e,
                    delay_ms = backoff.delay_ms(),
                    "Failed to subscribe to KV events, retrying"
                );
                return next;
            }
        };

        // The count and next index of a relay snapshot this stream is inside.
        let mut snapshot = None;
        let mut confirmer = needs_primary_confirm
            .then(|| PrimaryConfirmer::new(sub.worker, backend_client.as_ref(), sub.wake));
        let mut stream = stream;
        enum DrainOutcome {
            Completed(StreamResult, bool),
            PrimaryFailed,
        }
        let outcome = tokio::select! {
            biased;
            _ = &mut *shutdown_rx => return Round::Shutdown,
            () = async {
                match confirmer.as_mut() {
                    Some(confirmer) => confirmer.watch_while_draining().await,
                    None => std::future::pending::<()>().await,
                }
            } => DrainOutcome::PrimaryFailed,
            (result, applied) = Self::drain_stream_body(sub, &mut stream, &mut snapshot) => {
                DrainOutcome::Completed(result, applied)
            }
        };
        let (result, applied) = match outcome {
            DrainOutcome::Completed(result, applied) => {
                drop(stream);
                (result, applied)
            }
            DrainOutcome::PrimaryFailed => {
                // Before dropping the aborted stream, scan up to
                // `MAX_READY_SCAN` already-ready batches non-blockingly so a
                // publisher-restart `DataLoss` cannot be discarded. Only if
                // more than `MAX_READY_SCAN` ready batches remain buffered
                // ahead of `Pending` / EOF / error, invalidate the index under
                // `ResyncReason::StreamAborted` so a `DataLoss` queued behind
                // them cannot leave the old blocks and cursor intact without
                // mislabeling scan exhaustion as server `data_loss`.
                const MAX_READY_SCAN: usize = 64;
                let mut resynced_data_loss = false;
                if let Role::Index { sink, id } = sub.role {
                    use futures::{FutureExt, StreamExt};
                    let mut scanned = 0usize;
                    loop {
                        match stream.next().now_or_never() {
                            Some(Some(Err(e))) if e.code() == tonic::Code::DataLoss => {
                                Metrics::record_kv_event_stream_error(
                                    worker_url,
                                    error_class(e.code()),
                                );
                                warn!(
                                    worker_url = %Endpoint::redacted_str(worker_url),
                                    error = %e,
                                    resume_from = sub.role.resume_sequence(),
                                    "KV event stream reported DataLoss alongside primary confirmation failure; invalidating worker KV index"
                                );
                                sink.resync(id, None, ResyncReason::DataLoss);
                                resynced_data_loss = true;
                                break;
                            }
                            Some(Some(Ok(_))) => {
                                scanned += 1;
                                if scanned > MAX_READY_SCAN {
                                    warn!(
                                        worker_url = %Endpoint::redacted_str(worker_url),
                                        scanned,
                                        resume_from = sub.role.resume_sequence(),
                                        "KV event stream still had ready batches beyond scan limit when primary confirmation failed; invalidating worker KV index"
                                    );
                                    sink.resync(id, None, ResyncReason::StreamAborted);
                                    resynced_data_loss = true;
                                    break;
                                }
                            }
                            Some(Some(Err(_))) | Some(None) | None => break,
                        }
                    }
                }
                drop(stream);
                if !resynced_data_loss && snapshot.is_some() {
                    if let Role::Index { sink, id } = sub.role {
                        sink.resync(id, None, ResyncReason::SnapshotAbandoned);
                    }
                }
                warn!(
                    worker_url = %Endpoint::redacted_str(worker_url),
                    delay_ms = backoff.delay_ms(),
                    "Primary confirmation failed while isolated KV stream was open, reconnecting"
                );
                return Round::Backoff;
            }
        };
        if applied && !matches!(&result, StreamResult::MalformedSnapshot(_)) {
            // The stream worked: its failure starts the backoff over.
            backoff.reset();
        }
        if snapshot.is_some() {
            if let Role::Index { sink, id } = sub.role {
                sink.resync(id, None, ResyncReason::SnapshotAbandoned);
            }
            warn!(
                worker_url = %Endpoint::redacted_str(worker_url),
                "KV event stream ended during a relay snapshot; the next subscription \
                 starts over from zero"
            );
        }
        // Record stream errors and invalidate any affected KV index (`DataLoss`
        // or malformed snapshot) BEFORE awaiting a post-drain primary recovery
        // probe so stale KV entries are never left routable during `get_loads()`.
        let next = match result {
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
                if e.code() == tonic::Code::DataLoss {
                    warn!(
                        worker_url = %Endpoint::redacted_str(worker_url),
                        error = %e,
                        resume_from = sub.role.resume_sequence(),
                        "KV event subscriber fell behind; clearing worker state and requesting a current snapshot"
                    );
                    if let Role::Index { sink, id } = sub.role {
                        sink.resync(id, None, ResyncReason::DataLoss);
                    }
                    backoff.reset();
                    Round::Again
                } else {
                    let is_conn = liveness::is_connection_code(e.code());
                    let outcome = if is_conn {
                        // Whenever an earlier failure/veto is still pending on
                        // an isolated connection, finish one guarded probe
                        // (reusing any in-flight probe or starting a new one if
                        // `watch_while_draining` was between retries) so a
                        // delayed failure cannot overwrite concurrent contact.
                        // If a `load_only` heartbeat or other contact already
                        // cleared the earlier failure before the stream errored,
                        // drop any stale probe and run fresh confirmation.
                        if backend_client.isolates_kv_events()
                            && Self::has_pending_primary_failure(sub.worker)
                        {
                            let mut existing = confirmer.take().unwrap_or_else(|| {
                                PrimaryConfirmer::new(sub.worker, backend_client.as_ref(), sub.wake)
                            });
                            Self::kv_transport_outcome_from_probe(
                                sub.worker,
                                existing
                                    .finish_one_bounded_probe("kv stream", shutdown_rx)
                                    .await,
                            )
                        } else {
                            let _ = confirmer.take();
                            Self::maybe_report_kv_transport_failure(
                                sub.worker,
                                backend_client.as_ref(),
                                &e,
                                "kv stream",
                                shutdown_rx,
                            )
                            .await
                        }
                    } else {
                        KvTransportOutcome::Other
                    };
                    let round = match outcome {
                        KvTransportOutcome::Shutdown => return Round::Shutdown,
                        KvTransportOutcome::Quiet => Round::BackoffQuiet,
                        KvTransportOutcome::Other => Round::Backoff,
                    };
                    warn!(
                        worker_url = %Endpoint::redacted_str(worker_url),
                        error = %e,
                        resume_from = sub.role.resume_sequence(),
                        delay_ms = backoff.delay_ms(),
                        "KV event stream error, reconnecting"
                    );
                    if is_conn {
                        return round;
                    }
                    round
                }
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
                }
                Round::Backoff
            }
        };
        // If a short-lived stream ended without recording genuine contact
        // while a primary failure or `Unreachable` veto is still pending on an
        // isolated connection, finish one bounded, shutdown-cancellable probe
        // (preserving any in-flight `get_loads()` and its original deadline,
        // and racing concurrent contact) so a recovered `NotReady` worker is
        // not stranded and a confirmed primary outage backs off instead of
        // hot-looping `Round::Again`.
        if backend_client.isolates_kv_events() && Self::has_pending_primary_failure(sub.worker) {
            let mut confirmer = confirmer.unwrap_or_else(|| {
                PrimaryConfirmer::new(sub.worker, backend_client.as_ref(), sub.wake)
            });
            match confirmer
                .finish_one_bounded_probe("kv reconnect", shutdown_rx)
                .await
            {
                PrimaryProbeOutcome::Shutdown => return Round::Shutdown,
                PrimaryProbeOutcome::Failed => return Round::Backoff,
                PrimaryProbeOutcome::Reachable | PrimaryProbeOutcome::Inconclusive { .. } => {}
            }
        }
        next
    }

    /// Whether this worker currently has a pending transport failure or an
    /// `Unreachable` veto.
    fn has_pending_primary_failure(worker: &Arc<dyn Worker>) -> bool {
        worker
            .runtime_state()
            .as_deref()
            .is_some_and(WorkerRuntime::transport_failure_pending)
            || worker.stall_reason() == Some(StallReason::Unreachable)
    }

    /// Pure read-only `get_loads()` probe on the primary channel under
    /// `SUBSCRIBE_DEADLINE` (allowed even when `--disable-health-check` is set,
    /// with no GPU generation; note that while the Rust servicers and
    /// SGLang/vLLM Python servicers answer from memory, TokenSpeed's Python
    /// servicer asks the scheduler and can wait up to `HEALTH_CHECK_TIMEOUT`
    /// during a busy step, so timeouts stay inconclusive):
    /// - A confirmed primary reply (`Ok` or `PrimaryStatusKind::ServerReply`,
    ///   such as server-returned `Unimplemented`) returns `Reachable`.
    /// - `PrimaryStatusKind::TransportFailure` (connect/dial failure,
    ///   keep-alive timeout, connection-level HTTP/2 fault such as GOAWAY or
    ///   socket I/O close, or a servicer `Unavailable` tagged with
    ///   `ENGINE_UNAVAILABLE_METADATA_KEY` because its engine link is not up)
    ///   returns `Failed`.
    /// - `PrimaryStatusKind::Inconclusive` (such as a single-stream
    ///   `RST_STREAM(ENHANCE_YOUR_CALM)` pushback, an unmarked sourceless
    ///   application error like TokenSpeed's missing load-page geometry
    ///   `Unavailable` or `Internal`, a local send-policy refusal, or a decode
    ///   failure) or a timeout returns `Inconclusive`.
    ///
    /// Does not mutate worker liveness; callers apply the result via
    /// [`Self::apply_primary_probe`].
    async fn query_primary_once(
        worker_url: &str,
        backend_client: &dyn EngineConnection,
        what: &'static str,
    ) -> PrimaryProbeResult {
        match tokio::time::timeout(SUBSCRIBE_DEADLINE, backend_client.get_loads()).await {
            Ok(Ok(_)) => PrimaryProbeResult::Reachable,
            Ok(Err(status)) => match backend_client.classify_primary_error(&status) {
                PrimaryStatusKind::ServerReply => PrimaryProbeResult::Reachable,
                PrimaryStatusKind::TransportFailure => PrimaryProbeResult::Failed,
                PrimaryStatusKind::Inconclusive => {
                    tracing::debug!(
                        worker_url = %Endpoint::redacted_str(worker_url),
                        what,
                        code = ?status.code(),
                        "Primary get_loads check was inconclusive; leaving liveness unchanged"
                    );
                    PrimaryProbeResult::Inconclusive { timed_out: false }
                }
            },
            Err(_) => {
                tracing::debug!(
                    worker_url = %Endpoint::redacted_str(worker_url),
                    what,
                    "Primary get_loads check timed out; treating as inconclusive"
                );
                PrimaryProbeResult::Inconclusive { timed_out: true }
            }
        }
    }

    /// Apply a [`PrimaryProbeResult`] to worker liveness: `Reachable` records
    /// contact via `on_contact` (clearing any pending failure or `Unreachable`
    /// veto and signalling `WorkerSignal::Connected` for demoted workers),
    /// `Failed` calls `on_contact_failed`, and `Inconclusive` leaves liveness
    /// unchanged.
    fn apply_primary_probe(
        worker: &Arc<dyn Worker>,
        what: &'static str,
        result: PrimaryProbeResult,
    ) -> PrimaryProbeOutcome {
        match result {
            PrimaryProbeResult::Reachable => {
                liveness::on_contact(worker);
                PrimaryProbeOutcome::Reachable
            }
            PrimaryProbeResult::Failed => {
                liveness::on_contact_failed(worker, what);
                PrimaryProbeOutcome::Failed
            }
            PrimaryProbeResult::Inconclusive { timed_out } => {
                PrimaryProbeOutcome::Inconclusive { timed_out }
            }
        }
    }

    /// Run [`Self::query_primary_once`], cancelled early by the worker's
    /// removal (`Shutdown`), and apply its result to worker liveness via
    /// [`Self::apply_primary_probe`].
    async fn probe_primary_reachability(
        worker: &Arc<dyn Worker>,
        backend_client: &dyn EngineConnection,
        what: &'static str,
        shutdown_rx: &mut oneshot::Receiver<()>,
    ) -> PrimaryProbeOutcome {
        let result = tokio::select! {
            result = Self::query_primary_once(worker.url(), backend_client, what) => result,
            _ = &mut *shutdown_rx => return PrimaryProbeOutcome::Shutdown,
        };
        Self::apply_primary_probe(worker, what, result)
    }

    /// Race `fut` against `has_pending_primary_failure(worker)` clearing via
    /// `wake`. Prioritizes `wake` so a contact recorded on the stream while
    /// `fut` was suspended takes effect before a delayed failure can win on
    /// the same poll. Returns `None` once the failure/veto clears (without
    /// spinning on stale or unrelated permits), or `Some(out)` when `fut`
    /// completes first.
    async fn until_primary_failure_clears<T>(
        worker: &Arc<dyn Worker>,
        wake: Option<&Arc<tokio::sync::Notify>>,
        fut: impl std::future::Future<Output = T>,
    ) -> Option<T> {
        tokio::pin!(fut);
        loop {
            if !Self::has_pending_primary_failure(worker) {
                return None;
            }
            tokio::select! {
                biased;
                () = async {
                    match wake {
                        Some(n) => n.notified().await,
                        None => std::future::pending::<()>().await,
                    }
                } => {}
                out = &mut fut => return Some(out),
            }
        }
    }

    fn kv_transport_outcome_from_probe(
        worker: &Arc<dyn Worker>,
        outcome: PrimaryProbeOutcome,
    ) -> KvTransportOutcome {
        match outcome {
            PrimaryProbeOutcome::Shutdown => KvTransportOutcome::Shutdown,
            PrimaryProbeOutcome::Reachable => KvTransportOutcome::Quiet,
            PrimaryProbeOutcome::Failed | PrimaryProbeOutcome::Inconclusive { timed_out: true } => {
                KvTransportOutcome::Other
            }
            PrimaryProbeOutcome::Inconclusive { timed_out: false } => {
                if Self::has_pending_primary_failure(worker) {
                    KvTransportOutcome::Other
                } else {
                    KvTransportOutcome::Quiet
                }
            }
        }
    }

    /// Report a KV-subscription transport error to worker-wide liveness.
    ///
    /// When the connection runs KV events on an isolated sibling socket
    /// (`isolates_kv_events()`), delegates to [`Self::probe_primary_reachability`]:
    /// - `Reachable` returns `Quiet` so reconnect uses `BackoffQuiet` without
    ///   blocking on the stall window.
    /// - `Failed` returns `Other` so renewed contact shortens retry.
    /// - `Inconclusive { timed_out: false }` returns `Quiet` when no transport
    ///   failure is pending and the worker is not `Unreachable` (so streaming
    ///   inference tokens do not defeat backoff), and `Other` while a transport
    ///   failure is pending or the worker is `Unreachable` (including after a
    ///   stale-record veto) so renewed contact still wakes recovery promptly.
    /// - `Inconclusive { timed_out: true }` returns `Other`.
    async fn maybe_report_kv_transport_failure(
        worker: &Arc<dyn Worker>,
        backend_client: &dyn EngineConnection,
        error: &tonic::Status,
        what: &'static str,
        shutdown_rx: &mut oneshot::Receiver<()>,
    ) -> KvTransportOutcome {
        if !liveness::is_connection_code(error.code()) {
            return KvTransportOutcome::Other;
        }
        if !backend_client.isolates_kv_events() {
            liveness::on_contact_failed(worker, what);
            return KvTransportOutcome::Other;
        }
        let outcome =
            Self::probe_primary_reachability(worker, backend_client, what, shutdown_rx).await;
        Self::kv_transport_outcome_from_probe(worker, outcome)
    }

    /// The load record on a batch is a poll of this worker, received now:
    /// forwarded to the monitor only if its rank belongs to this worker.
    fn forward_record<S: KvEventSink>(
        sub: &WorkerSubscription<'_, S>,
        batch: &KvEventBatch,
        load: &EngineLoad,
    ) {
        let dp_rank = batch.dp_rank.unwrap_or(0);
        if dp_rank < 0
            || sub
                .worker
                .dp_rank()
                .is_some_and(|rank| usize::try_from(dp_rank) != Ok(rank))
        {
            return;
        }
        liveness::on_contact(sub.worker);
        if let Some(sink) = sub.load_sink.and_then(Weak::upgrade) {
            sink.push_load(sub.worker, dp_rank, load, Instant::now());
        }
    }

    /// Drain `stream` to its end: on an events subscription each batch goes
    /// to the sink (a batch the sink took is the stream working, and a
    /// contact with the worker) and each batch's load record is forwarded;
    /// on a loads-only one every batch is the stream working, its record
    /// forwarded and its events, if any, dropped. `snapshot` is left at the
    /// opening count and next index of a relay snapshot the stream ended inside.
    /// Worker removal is handled by the caller's `tokio::select!` in
    /// [`Self::subscription_round`].
    async fn drain_stream_body<S: KvEventSink<Batch = KvEventBatch>>(
        sub: &WorkerSubscription<'_, S>,
        stream: impl futures::Stream<Item = Result<KvEventBatch, tonic::Status>> + Unpin,
        snapshot: &mut Option<SnapshotProgress>,
    ) -> (StreamResult, bool) {
        let mut applied = false;
        let on_load =
            |batch: &KvEventBatch, load: &EngineLoad| Self::forward_record(sub, batch, load);
        let result = match sub.role {
            Role::Index { sink, id } => {
                let on_batch = || {
                    applied = true;
                    liveness::on_contact(sub.worker);
                };
                Self::process_stream(
                    stream,
                    sub.worker_url,
                    sink,
                    id,
                    snapshot,
                    on_batch,
                    on_load,
                )
                .await
            }
            Role::Loads => {
                let on_batch = |_: &KvEventBatch| applied = true;
                Self::process_records(stream, sub.worker_url, on_batch, on_load).await
            }
        };
        (result, applied)
    }

    /// Drain a loads-only stream: every record to `on_load`; a batch of
    /// events (a servicer that predates `loads_only`) is dropped, counted
    /// `not_indexed`. Nothing is admitted and no gap is looked for: the
    /// stream has no cursor.
    async fn process_records(
        mut stream: impl futures::Stream<Item = Result<KvEventBatch, tonic::Status>> + Unpin,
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
                "load_only"
            } else {
                "not_indexed"
            };
            Metrics::record_kv_event_batch(worker_url, disposition);
        }

        StreamResult::Ended
    }

    /// Process batches from a single stream connection: every batch that is
    /// more than a load record goes to the sink with its rank and its header
    /// facts, a snapshot's start said ahead of its first chunk; a batch whose
    /// rank fits none goes to no sink, and the first such batch of the stream
    /// is said to the operator. A batch the sink took is `on_batch`'s;
    /// a gap ends the stream, for a replay.
    async fn process_stream<S: KvEventSink<Batch = KvEventBatch>>(
        mut stream: impl futures::Stream<Item = Result<KvEventBatch, tonic::Status>> + Unpin,
        worker_url: &str,
        sink: &S,
        id: S::Id,
        snapshot: &mut Option<SnapshotProgress>,
        mut on_batch: impl FnMut(),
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
                    Metrics::record_kv_event_batch(worker_url, "load_only");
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
                Metrics::record_kv_event_batch(worker_url, "not_indexed");
                continue;
            };
            if let Some(chunk) = &batch.snapshot {
                match count_snapshot_chunk(snapshot, chunk) {
                    Ok(true) => sink.resync(id, None, ResyncReason::Snapshot),
                    Ok(false) => {}
                    Err(mismatch) => {
                        *snapshot = None;
                        return StreamResult::MalformedSnapshot(mismatch);
                    }
                }
            }
            match admit_batch(sink, id, rank, &batch) {
                BatchOutcome::Applied => on_batch(),
                BatchOutcome::Skipped => {}
                BatchOutcome::Gap { expected, received } => {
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
    use std::sync::Mutex;

    use tonic::Status;
    use tracing_test::traced_test;

    use super::{super::port::KvCursor, *};
    use crate::{
        common_proto as common,
        connection::engine::{EngineConnector, ZmqLink},
        identity::basic::{ConnectionMode, StallReason},
        test_support::{
            no_health_check, BasicWorkerBuilder, LoadReaders, Script, ScriptedEngine,
            WorkerMonitor, WorkerRegistry,
        },
        worker::{RuntimeType, WorkerType},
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
        let (leave, leaving) = oneshot::channel();
        #[expect(
            clippy::disallowed_methods,
            reason = "the case ends the loop and awaits its task"
        )]
        let task = tokio::spawn(Rounds::subscription_loop(
            Arc::clone(worker),
            worker.url().to_string(),
            Some((Arc::new(Said::default()), 7)),
            "m".to_string(),
            leaving,
            None,
        ));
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

    /// The reconnect delay a failing stream waits doubles from the initial
    /// delay to the cap, stays at the cap once there, and a reset returns
    /// it to the initial delay.
    #[test]
    fn the_reconnect_backoff_doubles_to_its_cap_and_a_reset_starts_over() {
        let mut backoff = Backoff::new();
        assert_eq!(backoff.delay_ms(), INITIAL_RECONNECT_DELAY_MS);
        let mut delays = Vec::new();
        for _ in 0..8 {
            backoff.grow();
            delays.push(backoff.delay_ms());
        }
        assert_eq!(
            delays,
            [200, 400, 800, 1_600, 3_200, 5_000, 5_000, 5_000],
            "doubled from 100 ms up to the 5 s cap, then held there"
        );
        assert_eq!(
            backoff.delay(),
            Duration::from_millis(MAX_RECONNECT_DELAY_MS)
        );
        backoff.reset();
        assert_eq!(
            backoff.delay_ms(),
            INITIAL_RECONNECT_DELAY_MS,
            "a reset returns the initial delay"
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
                role: Role::Index { sink: &sink, id: 7 },
                model_id: "m",
                load_sink: None,
                wake: wake.as_ref(),
            };
            let mut snapshot = None;
            let (shutdown_tx, mut shutdown_rx) = oneshot::channel::<()>();
            if which == 2 {
                #[expect(
                    clippy::disallowed_methods,
                    reason = "the removal lands while the stream is open"
                )]
                tokio::spawn(async move {
                    tokio::time::sleep(Duration::from_millis(50)).await;
                    let _ = shutdown_tx.send(());
                });
                let mut backoff = Backoff::new();
                let round = tokio::time::timeout(
                    Duration::from_secs(5),
                    Rounds::subscription_round(&sub, &mut backoff, &mut shutdown_rx),
                )
                .await
                .expect("case 2: the round ends");
                assert!(
                    matches!(round, Round::Shutdown),
                    "case 2: the removal cuts an open stream"
                );
                continue;
            }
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
            let (result, applied) = tokio::time::timeout(
                Duration::from_secs(5),
                Rounds::drain_stream_body(&sub, stream, &mut snapshot),
            )
            .await
            .unwrap_or_else(|_| panic!("case {which}: the drain ends"));
            match which {
                0 => {
                    assert!(
                        matches!((result, applied), (StreamResult::Ended, false)),
                        "case 0: a stream closed after a load-only batch"
                    );
                    // The load record was a contact with the worker.
                    tokio::time::timeout(Duration::from_millis(100), woken(wake.as_ref()))
                        .await
                        .expect("case 0: the load record counted as a contact");
                }
                _ => {
                    let StreamResult::Error(status) = result else {
                        panic!("case 1: a stream that fails ends with its status");
                    };
                    assert!(!applied);
                    assert_eq!(status.code(), tonic::Code::DataLoss);
                }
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
        let (result, applied) = tokio::time::timeout(
            Duration::from_secs(5),
            Rounds::drain_stream_body(&sub, stream, &mut snapshot),
        )
        .await
        .expect("the drain ends");
        assert!(
            matches!((result, applied), (StreamResult::Ended, true)),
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
            let (result, applied) = tokio::time::timeout(
                Duration::from_secs(5),
                Rounds::drain_stream_body(&sub, stream, &mut snapshot),
            )
            .await
            .expect("the finite stream ends");
            assert!(matches!(
                (result, applied),
                (StreamResult::Ended, applied) if applied != load_only
            ));
            assert_eq!(
                worker.stall_reason().is_none(),
                contact,
                "pinned={pinned:?}, rank={rank:?}, load_only={load_only}"
            );
        }
    }

    /// A stream that fails on its first message is a failed subscription,
    /// not a working one: the delay before the next attempt doubles from
    /// attempt to attempt instead of restarting at the initial delay on
    /// every connect, the worker's own answer to the subscribe call does
    /// not end the wait early, and the failure is counted by its code. The
    /// doubling is read from the delays the subscription schedules (its
    /// retry lines), not from the wall-clock gaps between the connects,
    /// which a loaded host stretches unevenly; each gap is held to the delay
    /// slept before it, a floor load can only raise.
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
        // The delay scheduled after each failed stream doubles up to the cap,
        // and each was slept: the gap before a connect is at least the delay
        // the retry line before it scheduled. A loaded host only stretches a
        // gap, so the floor reads the retry lines rather than a fixed value.
        // A backoff that restarted on every connect would schedule the
        // initial delay each time, and fail here.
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
            if delays[0] != INITIAL_RECONNECT_DELAY_MS
                || !delays
                    .windows(2)
                    .all(|pair| pair[1] == (pair[0] * 2).min(MAX_RECONNECT_DELAY_MS))
            {
                return Err(format!("the scheduled delays do not double: {delays:?}"));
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
    /// connect never comes sooner after the one before it than the delay
    /// slept between them, however loaded the host, so one that does is the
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
        // The delay scheduled before each connect after the first, in the
        // loop's own order: no stream here delivers a batch, so none resets.
        let mut backoff = Backoff::new();
        let delays: Vec<Duration> = std::iter::repeat_with(|| {
            let delay = backoff.delay();
            backoff.grow();
            delay
        })
        .take(gaps.len())
        .collect();
        assert!(
            gaps.iter().zip(&delays).any(|(gap, delay)| gap < delay),
            "no connect came before its scheduled delay: gaps {gaps:?}, delays {delays:?}"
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
        let (_leave, leaving) = oneshot::channel();
        #[expect(
            clippy::disallowed_methods,
            reason = "the case awaits the task to its end"
        )]
        let task = tokio::spawn(Rounds::subscription_loop(
            Arc::clone(&worker),
            worker.url().to_string(),
            Some((Arc::clone(&sink), 7)),
            "m".to_string(),
            leaving,
            None,
        ));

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
        assert_eq!(backoff.delay_ms(), INITIAL_RECONNECT_DELAY_MS);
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
                Rounds::process_stream(stream, URL, &sink, 7, &mut None, || {}, |_, _| {}).await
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
            Rounds::process_stream(stream, URL, &sink, 7, &mut None, || {}, |_, _| {}).await;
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
                            URL,
                            &sink,
                            7,
                            &mut snapshot,
                            || taken.set(taken.get() + 1),
                            |_, _| {},
                        );
                        most_in_a_poll(drain, &taken).await
                    }
                    SubscriptionKind::Loads => {
                        let drain = Rounds::process_records(
                            stream,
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
    async fn slow_isolated_kv_dial_survives_continuous_contact_wake() {
        use std::{
            collections::HashMap,
            sync::atomic::{AtomicUsize, Ordering},
        };

        use crate::{
            connection::engine::{AdminAnswer, HealthAnswer},
            worker::{ProfileOptions, WorkerLoadResponse},
        };

        struct SlowIsolatedEngine {
            prepare_calls: Arc<AtomicUsize>,
            subscribe_calls: Arc<AtomicUsize>,
            delay: Duration,
        }

        #[tonic::async_trait]
        impl EngineConnection for SlowIsolatedEngine {
            fn carries_admin_calls(&self) -> bool {
                false
            }
            fn is_alive(&self) -> bool {
                true
            }
            fn isolates_kv_events(&self) -> bool {
                true
            }
            async fn prepare_kv_events_channel(&self) -> Result<(), Status> {
                self.prepare_calls.fetch_add(1, Ordering::Relaxed);
                tokio::time::sleep(self.delay).await;
                Ok(())
            }
            async fn health_answer(&self) -> Result<HealthAnswer, Status> {
                Ok(HealthAnswer {
                    healthy: true,
                    message: String::new(),
                })
            }
            async fn get_loads(&self) -> Result<WorkerLoadResponse, Status> {
                Err(Status::unimplemented("unused"))
            }
            async fn flush_cache(&self, _: f32) -> Result<AdminAnswer, Status> {
                Err(Status::unimplemented("unused"))
            }
            async fn start_profile(&self, _: &ProfileOptions) -> Result<AdminAnswer, Status> {
                Err(Status::unimplemented("unused"))
            }
            async fn stop_profile(&self) -> Result<AdminAnswer, Status> {
                Err(Status::unimplemented("unused"))
            }
            async fn model_labels(&self) -> Result<HashMap<String, String>, Status> {
                Ok(HashMap::new())
            }
            async fn server_labels(&self) -> Result<HashMap<String, String>, Status> {
                Ok(HashMap::new())
            }
            async fn subscribe_kv_events(
                &self,
                _: u64,
            ) -> Result<tonic::Streaming<KvEventBatch>, Status> {
                self.subscribe_calls.fetch_add(1, Ordering::Relaxed);
                Err(Status::unimplemented("reached subscribe"))
            }
            async fn subscribe_load_records(&self) -> Result<LoadRecordStream, Status> {
                Err(Status::unimplemented("unused"))
            }
        }

        let prepare_calls = Arc::new(AtomicUsize::new(0));
        let subscribe_calls = Arc::new(AtomicUsize::new(0));
        let engine = SlowIsolatedEngine {
            prepare_calls: Arc::clone(&prepare_calls),
            subscribe_calls: Arc::clone(&subscribe_calls),
            delay: SUBSCRIBE_RETRY_GRACE + Duration::from_millis(150),
        };
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(URL)
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Grpc)
                .engine_connection(engine)
                .build(),
        );
        let wake = Arc::new(tokio::sync::Notify::new());
        let wake_bg = Arc::clone(&wake);
        #[expect(
            clippy::disallowed_methods,
            reason = "test notifier task aborted below"
        )]
        let pinger = tokio::spawn(async move {
            loop {
                wake_bg.notify_one();
                tokio::time::sleep(Duration::from_millis(40)).await;
            }
        });
        let sink = Arc::new(Said::default());
        let sub = WorkerSubscription {
            worker: &worker,
            worker_url: URL,
            model_id: "m",
            role: Role::Index {
                sink: sink.as_ref(),
                id: 1,
            },
            load_sink: None,
            wake: Some(&wake),
        };
        let mut backoff = Backoff::new();
        let (_tx, mut rx) = oneshot::channel::<()>();
        let round = Rounds::subscription_round(&sub, &mut backoff, &mut rx).await;
        pinger.abort();
        assert!(
            matches!(round, Round::Unsupported(_)),
            "slow sibling dial must finish and reach subscribe instead of being cancelled by contact wake"
        );
        assert_eq!(prepare_calls.load(Ordering::Relaxed), 1);
        assert_eq!(subscribe_calls.load(Ordering::Relaxed), 1);
    }

    #[tokio::test]
    async fn isolated_kv_transport_failure_checks_primary_before_vetoing_worker() {
        use std::{
            collections::HashMap,
            sync::atomic::{AtomicU8, AtomicUsize, Ordering},
        };

        use crate::{
            connection::engine::{
                AdminAnswer, HealthAnswer, PrimaryErrorOrigin, PrimaryStatusKind,
                ENGINE_UNAVAILABLE_METADATA_KEY,
            },
            registry::event::WorkerSignal,
            worker::{HealthCheckConfig, ProfileOptions, WorkerLoadResponse, WorkerStatus},
        };

        #[derive(Clone, Copy)]
        enum PrimaryMode {
            Healthy,
            Unimplemented,
            Dead,
            EngineDisconnected,
            SlowTimeout,
            GoAwayInternal,
            AppInternal,
            StreamPushback,
            InconclusivePolicy,
        }

        struct IsolatedFailEngine {
            mode: Arc<AtomicU8>,
            load_calls: Arc<AtomicUsize>,
            health_calls: Arc<AtomicUsize>,
        }

        #[tonic::async_trait]
        impl EngineConnection for IsolatedFailEngine {
            fn carries_admin_calls(&self) -> bool {
                false
            }
            fn is_alive(&self) -> bool {
                true
            }
            fn isolates_kv_events(&self) -> bool {
                true
            }
            async fn prepare_kv_events_channel(&self) -> Result<(), Status> {
                Err(Status::unavailable("secondary socket refused"))
            }
            fn classify_primary_error(&self, status: &Status) -> PrimaryStatusKind {
                let origin = match self.mode.load(Ordering::Relaxed) {
                    x if x == PrimaryMode::Dead as u8 || x == PrimaryMode::GoAwayInternal as u8 => {
                        PrimaryErrorOrigin::TransportFailure
                    }
                    x if x == PrimaryMode::StreamPushback as u8
                        || x == PrimaryMode::InconclusivePolicy as u8 =>
                    {
                        PrimaryErrorOrigin::Inconclusive
                    }
                    _ => PrimaryErrorOrigin::WireStatus,
                };
                PrimaryStatusKind::from_status(status, origin)
            }
            async fn health_answer(&self) -> Result<HealthAnswer, Status> {
                self.health_calls.fetch_add(1, Ordering::Relaxed);
                Err(Status::unimplemented(
                    "isolated KV check must not run health_answer",
                ))
            }
            async fn get_loads(&self) -> Result<WorkerLoadResponse, Status> {
                self.load_calls.fetch_add(1, Ordering::Relaxed);
                match self.mode.load(Ordering::Relaxed) {
                    x if x == PrimaryMode::Healthy as u8 => Ok(WorkerLoadResponse::default()),
                    x if x == PrimaryMode::Unimplemented as u8 => {
                        Err(Status::unimplemented("server alive without GetLoads"))
                    }
                    x if x == PrimaryMode::Dead as u8 => {
                        Err(Status::unavailable("primary socket dead"))
                    }
                    x if x == PrimaryMode::EngineDisconnected as u8 => {
                        let mut status = Status::unavailable("engine is still connecting");
                        status.metadata_mut().insert(
                            ENGINE_UNAVAILABLE_METADATA_KEY,
                            tonic::metadata::MetadataValue::from_static("1"),
                        );
                        Err(status)
                    }
                    x if x == PrimaryMode::GoAwayInternal as u8 => {
                        Err(Status::internal("h2 GOAWAY"))
                    }
                    x if x == PrimaryMode::AppInternal as u8 => {
                        Err(Status::internal("tokenspeed scheduler internal error"))
                    }
                    x if x == PrimaryMode::StreamPushback as u8 => {
                        Err(Status::resource_exhausted("RST_STREAM ENHANCE_YOUR_CALM"))
                    }
                    x if x == PrimaryMode::InconclusivePolicy as u8 => {
                        Err(Status::unavailable("plaintext refused by send policy"))
                    }
                    _ => {
                        tokio::time::sleep(SUBSCRIBE_DEADLINE + Duration::from_millis(200)).await;
                        Ok(WorkerLoadResponse::default())
                    }
                }
            }
            async fn flush_cache(&self, _: f32) -> Result<AdminAnswer, Status> {
                Err(Status::unimplemented("unused"))
            }
            async fn start_profile(&self, _: &ProfileOptions) -> Result<AdminAnswer, Status> {
                Err(Status::unimplemented("unused"))
            }
            async fn stop_profile(&self) -> Result<AdminAnswer, Status> {
                Err(Status::unimplemented("unused"))
            }
            async fn model_labels(&self) -> Result<HashMap<String, String>, Status> {
                Ok(HashMap::new())
            }
            async fn server_labels(&self) -> Result<HashMap<String, String>, Status> {
                Ok(HashMap::new())
            }
            async fn subscribe_kv_events(
                &self,
                _: u64,
            ) -> Result<tonic::Streaming<KvEventBatch>, Status> {
                Err(Status::unavailable("secondary socket refused"))
            }
            async fn subscribe_load_records(&self) -> Result<LoadRecordStream, Status> {
                Err(Status::unimplemented("unused"))
            }
        }

        let mode = Arc::new(AtomicU8::new(PrimaryMode::Healthy as u8));
        let load_calls = Arc::new(AtomicUsize::new(0));
        let health_calls = Arc::new(AtomicUsize::new(0));
        use tokio::sync::mpsc;
        let (signal_tx, mut signal_rx) = mpsc::unbounded_channel();
        let next_connected = |rx: &mut mpsc::UnboundedReceiver<WorkerSignal>| {
            while let Ok(sig) = rx.try_recv() {
                if let WorkerSignal::Connected(c) = sig {
                    return Some(c);
                }
            }
            None
        };
        let engine = IsolatedFailEngine {
            mode: Arc::clone(&mode),
            load_calls: Arc::clone(&load_calls),
            health_calls: Arc::clone(&health_calls),
        };
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(URL)
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Grpc)
                .connect_signal_tx(signal_tx)
                .engine_connection(engine)
                .build(),
        );
        let sink = Arc::new(Said::default());
        let wake = worker.runtime_state().map(|s| s.contact_wake());
        let sub = WorkerSubscription {
            worker: &worker,
            worker_url: URL,
            model_id: "m",
            role: Role::Index {
                sink: sink.as_ref(),
                id: 1,
            },
            load_sink: None,
            wake: wake.as_ref(),
        };
        let mut backoff = Backoff::new();
        let (_tx, mut rx) = oneshot::channel::<()>();

        // 1. Healthy primary (even right after a KV heartbeat): confirms at once
        //    via lightweight `get_loads()` without waiting out the stall window
        //    or running `health_answer()`, returning BackoffQuiet.
        liveness::on_contact(&worker);
        let start = Instant::now();
        let round = Rounds::subscription_round(&sub, &mut backoff, &mut rx).await;
        assert!(
            start.elapsed() < Duration::from_millis(500),
            "confirmation must not block reconnection for the stall window"
        );
        assert!(matches!(round, Round::BackoffQuiet));
        assert_eq!(load_calls.load(Ordering::Relaxed), 1);
        assert_eq!(health_calls.load(Ordering::Relaxed), 0);
        assert!(!worker
            .runtime_state()
            .expect("runtime state")
            .transport_failure_pending());

        // 2. Crashed engine right after a KV heartbeat: `get_loads()` fails at
        //    once with a transport error and immediately notes the transport
        //    failure (returning Backoff so recovery contact shortens retry)
        //    without being masked by the fresh pre-failure heartbeat.
        liveness::on_contact(&worker);
        mode.store(PrimaryMode::Dead as u8, Ordering::Relaxed);
        let round = Rounds::subscription_round(&sub, &mut backoff, &mut rx).await;
        assert!(matches!(round, Round::Backoff));
        assert_eq!(load_calls.load(Ordering::Relaxed), 2);
        assert!(
            worker
                .runtime_state()
                .expect("runtime state")
                .transport_failure_pending(),
            "dead primary right after KV heartbeat must immediately note transport failure"
        );
        // Before the stall threshold elapses (pending transport failure, no
        // Unreachable veto yet), an inconclusive reply must still choose
        // wake-on-contact `Backoff` and keep the pending flag armed.
        mode.store(PrimaryMode::AppInternal as u8, Ordering::Relaxed);
        let round = Rounds::subscription_round(&sub, &mut backoff, &mut rx).await;
        assert!(
            matches!(round, Round::Backoff),
            "pending transport failure before veto must keep wake-on-contact Backoff on inconclusive reply"
        );
        assert_eq!(
            worker.stall_reason(),
            None,
            "worker must not be vetoed before the stall grace elapses"
        );
        assert!(
            worker
                .runtime_state()
                .expect("runtime state")
                .transport_failure_pending(),
            "inconclusive reply must leave pending transport failure armed"
        );

        // Once the stall threshold elapses, another failed confirmation vetoes immediately.
        mode.store(PrimaryMode::Dead as u8, Ordering::Relaxed);
        tokio::time::sleep(Duration::from_millis(2100)).await;
        let round = Rounds::subscription_round(&sub, &mut backoff, &mut rx).await;
        assert!(matches!(round, Round::Backoff));
        assert_eq!(
            worker.stall_reason(),
            Some(StallReason::Unreachable),
            "dead primary must veto worker once stalled"
        );

        // 2b. HTTP/2 GOAWAY produces `Code::Internal` classified as
        //     `TransportFailure`: it must NOT clear the Unreachable veto.
        mode.store(PrimaryMode::GoAwayInternal as u8, Ordering::Relaxed);
        let round = Rounds::subscription_round(&sub, &mut backoff, &mut rx).await;
        assert!(matches!(round, Round::Backoff));
        assert_eq!(
            worker.stall_reason(),
            Some(StallReason::Unreachable),
            "GOAWAY Internal transport failure must not clear Unreachable veto"
        );

        // 2c. Inconclusive primary errors (application `Internal`, stream-only
        //     `RST_STREAM(ENHANCE_YOUR_CALM)` pushback, local send-policy
        //     refusal) neither falsely clear an existing `Unreachable` veto
        //     (keeping wake-on-contact `Backoff` while a failure is pending)
        //     nor falsely veto a healthy worker.
        mode.store(PrimaryMode::AppInternal as u8, Ordering::Relaxed);
        let round = Rounds::subscription_round(&sub, &mut backoff, &mut rx).await;
        assert!(matches!(round, Round::Backoff));
        assert_eq!(
            worker.stall_reason(),
            Some(StallReason::Unreachable),
            "application Internal must leave existing Unreachable veto unchanged"
        );
        mode.store(PrimaryMode::StreamPushback as u8, Ordering::Relaxed);
        let round = Rounds::subscription_round(&sub, &mut backoff, &mut rx).await;
        assert!(matches!(round, Round::Backoff));
        assert_eq!(
            worker.stall_reason(),
            Some(StallReason::Unreachable),
            "stream-only pushback must leave existing Unreachable veto unchanged"
        );
        mode.store(PrimaryMode::InconclusivePolicy as u8, Ordering::Relaxed);
        let round = Rounds::subscription_round(&sub, &mut backoff, &mut rx).await;
        assert!(matches!(round, Round::Backoff));
        assert_eq!(
            worker.stall_reason(),
            Some(StallReason::Unreachable),
            "inconclusive primary failure must leave Unreachable veto unchanged"
        );

        // 3. Demoted (`NotReady`) + `Unreachable` worker recovers when primary
        //    answers `Ok` (or `Unimplemented`): clears `transport_failure_pending`
        //    and `Unreachable` via `on_contact`, AND emits `WorkerSignal::Connected`
        //    so the health manager schedules an immediate probe instead of
        //    waiting 60 s.
        worker.set_status(WorkerStatus::NotReady);
        let _ = next_connected(&mut signal_rx);
        mode.store(PrimaryMode::Healthy as u8, Ordering::Relaxed);
        let round = Rounds::subscription_round(&sub, &mut backoff, &mut rx).await;
        assert!(matches!(round, Round::BackoffQuiet));
        assert!(
            !worker
                .runtime_state()
                .expect("runtime state")
                .transport_failure_pending(),
            "healthy primary must clear pending transport failure"
        );
        assert_eq!(
            worker.stall_reason(),
            None,
            "healthy primary must clear the Unreachable veto"
        );
        let connected = next_connected(&mut signal_rx)
            .expect("recovering a demoted Unreachable worker via GetLoads must emit Connected");
        assert_eq!(connected.url, URL);

        // On a healthy Ready worker with no transport failure pending,
        // application `Internal` and stream-only `RST_STREAM` pushback
        // (Inconclusive) must leave liveness untouched AND use `BackoffQuiet`
        // so streaming inference tokens do not defeat exponential backoff.
        worker.set_status(WorkerStatus::Ready);
        for quiet_mode in [PrimaryMode::AppInternal, PrimaryMode::StreamPushback] {
            mode.store(quiet_mode as u8, Ordering::Relaxed);
            let round = Rounds::subscription_round(&sub, &mut backoff, &mut rx).await;
            assert!(
                matches!(round, Round::BackoffQuiet),
                "inconclusive primary reply with no pending failure must use quiet backoff"
            );
            assert!(
                !worker
                    .runtime_state()
                    .expect("runtime state")
                    .transport_failure_pending(),
                "inconclusive primary reply must not taint a healthy worker"
            );
        }

        // After a stale-record veto (`StallReason::Unreachable` with
        // `transport_failure_pending() == false`), an inconclusive primary
        // reply must still return `Round::Backoff` (NOT `BackoffQuiet`) so
        // renewed contact wakes recovery immediately instead of waiting up to
        // 5 s.
        worker
            .runtime_state()
            .expect("runtime state")
            .set_stall(Some(StallReason::Unreachable));
        assert!(
            !worker
                .runtime_state()
                .expect("runtime state")
                .transport_failure_pending(),
            "stale-record veto has no transport_failure_pending flag"
        );
        for wake_mode in [PrimaryMode::AppInternal, PrimaryMode::StreamPushback] {
            mode.store(wake_mode as u8, Ordering::Relaxed);
            let round = Rounds::subscription_round(&sub, &mut backoff, &mut rx).await;
            assert!(
                matches!(round, Round::Backoff),
                "stale-record Unreachable worker must keep wake-on-contact Backoff on inconclusive reply"
            );
            assert_eq!(
                worker.stall_reason(),
                Some(StallReason::Unreachable),
                "inconclusive reply must leave stale-record Unreachable veto intact"
            );
        }
        worker
            .runtime_state()
            .expect("runtime state")
            .set_stall(None);

        // Also confirm Unimplemented on a fresh Ready worker returns BackoffQuiet
        // and leaves a wake permit that subscribe_with_deadline drains.
        mode.store(PrimaryMode::Unimplemented as u8, Ordering::Relaxed);
        let round = Rounds::subscription_round(&sub, &mut backoff, &mut rx).await;
        assert!(matches!(round, Round::BackoffQuiet));
        // Simulate a slow-but-healthy 650 ms header wait right after BackoffQuiet
        // (which skipped drain_contact): the stale permit from on_contact
        // must be drained so subscribe_with_deadline does not cancel at 500 ms.
        struct SlowHeaderEngine;
        #[tonic::async_trait]
        impl EngineConnection for SlowHeaderEngine {
            fn carries_admin_calls(&self) -> bool {
                false
            }
            fn is_alive(&self) -> bool {
                true
            }
            async fn health_answer(&self) -> Result<HealthAnswer, Status> {
                Err(Status::unimplemented("unused"))
            }
            async fn get_loads(&self) -> Result<WorkerLoadResponse, Status> {
                Err(Status::unimplemented("unused"))
            }
            async fn flush_cache(&self, _: f32) -> Result<AdminAnswer, Status> {
                Err(Status::unimplemented("unused"))
            }
            async fn start_profile(&self, _: &ProfileOptions) -> Result<AdminAnswer, Status> {
                Err(Status::unimplemented("unused"))
            }
            async fn stop_profile(&self) -> Result<AdminAnswer, Status> {
                Err(Status::unimplemented("unused"))
            }
            async fn model_labels(&self) -> Result<HashMap<String, String>, Status> {
                Ok(HashMap::new())
            }
            async fn server_labels(&self) -> Result<HashMap<String, String>, Status> {
                Ok(HashMap::new())
            }
            async fn subscribe_kv_events(
                &self,
                _: u64,
            ) -> Result<tonic::Streaming<KvEventBatch>, Status> {
                tokio::time::sleep(SUBSCRIBE_RETRY_GRACE + Duration::from_millis(150)).await;
                Err(Status::unimplemented("reached server"))
            }
            async fn subscribe_load_records(&self) -> Result<LoadRecordStream, Status> {
                Err(Status::unimplemented("unused"))
            }
        }
        let sub_res = subscribe_with_deadline(
            &SlowHeaderEngine,
            0,
            SubscriptionKind::Events,
            None,
            wake.as_ref(),
            &mut rx,
            SUBSCRIBE_DEADLINE,
        )
        .await;
        assert!(
            matches!(sub_res, Subscribed::Refused(ref s) if s.code() == tonic::Code::Unimplemented),
            "stale contact permit from on_probe_passed must not cancel next subscribe header wait"
        );

        // A restarted servicer whose engine link is still connecting or failed
        // stamps `ENGINE_UNAVAILABLE_METADATA_KEY` on its wire `Unavailable`:
        // `PrimaryStatusKind::from_status` must classify it as TransportFailure
        // so the 2 s stall veto arms immediately.
        mode.store(PrimaryMode::EngineDisconnected as u8, Ordering::Relaxed);
        let round = Rounds::subscription_round(&sub, &mut backoff, &mut rx).await;
        assert!(
            matches!(round, Round::Backoff),
            "servicer engine-link Unavailable must return wake-on-contact Backoff"
        );
        assert!(
            worker
                .runtime_state()
                .expect("runtime state")
                .transport_failure_pending(),
            "servicer engine-link Unavailable must arm transport_failure_pending"
        );
        // Clear pending failure again before testing SlowTimeout.
        liveness::on_contact(&worker);

        // 4. Slow primary get_loads (> SUBSCRIBE_DEADLINE): inconclusive,
        //    must NOT veto or taint transport_failure_pending.
        mode.store(PrimaryMode::SlowTimeout as u8, Ordering::Relaxed);
        let round = Rounds::subscription_round(&sub, &mut backoff, &mut rx).await;
        assert!(matches!(round, Round::Backoff));
        assert!(
            !worker
                .runtime_state()
                .expect("runtime state")
                .transport_failure_pending(),
            "primary get_loads timeout must be treated as inconclusive, not a dead socket"
        );

        // 5. Worker with health checks disabled: `health_answer()` is never
        //    called, `get_loads()` confirms the dead primary, notes the
        //    transport failure, and returns `Round::Backoff` so recovery
        //    contact still shortens retry.
        let disabled_loads = Arc::new(AtomicUsize::new(0));
        let disabled_health = Arc::new(AtomicUsize::new(0));
        let disabled_engine = IsolatedFailEngine {
            mode: Arc::new(AtomicU8::new(PrimaryMode::Dead as u8)),
            load_calls: Arc::clone(&disabled_loads),
            health_calls: Arc::clone(&disabled_health),
        };
        let disabled_worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://disabled-hc:8000")
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Grpc)
                .health_config(HealthCheckConfig {
                    disable_health_check: true,
                    ..Default::default()
                })
                .engine_connection(disabled_engine)
                .build(),
        );
        let disabled_wake = disabled_worker.runtime_state().map(|s| s.contact_wake());
        let disabled_sub = WorkerSubscription {
            worker: &disabled_worker,
            worker_url: "grpc://disabled-hc:8000",
            model_id: "m",
            role: Role::Index {
                sink: sink.as_ref(),
                id: 2,
            },
            load_sink: None,
            wake: disabled_wake.as_ref(),
        };
        let round = Rounds::subscription_round(&disabled_sub, &mut backoff, &mut rx).await;
        assert!(
            matches!(round, Round::Backoff),
            "dead primary with disable_health_check must return Backoff so renewed contact shortens retry"
        );
        assert_eq!(disabled_health.load(Ordering::Relaxed), 0);
        assert_eq!(disabled_loads.load(Ordering::Relaxed), 1);
        assert!(
            disabled_worker
                .runtime_state()
                .expect("runtime state")
                .transport_failure_pending(),
            "dead primary with disable_health_check must still note transport failure via get_loads"
        );
        assert_eq!(
            health_calls.load(Ordering::Relaxed),
            0,
            "isolated KV failure check must never issue health_answer probes"
        );
    }

    /// Concurrent primary confirmation on isolated stream reconnect:
    /// 1. When primary `get_loads()` fails with tagged engine-link `Unavailable`,
    ///    the stream is dropped before a record can clear the `Unreachable` veto
    ///    or reset the open circuit breaker.
    /// 2. When primary `get_loads()` is slow (e.g. 1.5 s) while a genuine load
    ///    record arrives immediately on the stream, draining runs concurrently
    ///    and lifts the pending failure/veto at once without waiting for
    ///    `get_loads()`.
    /// 3. When the stream stays open and idle while `get_loads()` is initially
    ///    inconclusive (e.g. `AppInternal`), confirmation retries with bounded
    ///    backoff until `get_loads()` succeeds, clearing the veto and resetting
    ///    the breaker while keeping the stream open.
    #[tokio::test]
    async fn isolated_loads_only_reconnect_preserves_veto_and_breaker_while_engine_link_is_down() {
        use std::{
            collections::HashMap,
            sync::atomic::{AtomicU8, AtomicUsize, Ordering},
        };

        use tonic::Status;

        use crate::{
            connection::engine::{
                AdminAnswer, HealthAnswer, PrimaryErrorOrigin, ENGINE_UNAVAILABLE_METADATA_KEY,
            },
            health::circuit_breaker::CircuitBreakerConfig,
            identity::basic::{ConnectionMode, WorkerType},
            worker::{ProfileOptions, WorkerLoadResponse},
        };

        #[repr(u8)]
        enum ProbeBehavior {
            EngineDown = 0,
            SlowThenOk = 1,
            InconclusiveOnceThenOk = 2,
        }

        #[repr(u8)]
        enum StreamBehavior {
            OneRecordThenEnd = 0,
            IdleForever = 1,
        }

        struct LoadsReconnectEngine {
            probe_mode: Arc<AtomicU8>,
            stream_mode: Arc<AtomicU8>,
            load_calls: Arc<AtomicUsize>,
        }

        #[tonic::async_trait]
        impl EngineConnection for LoadsReconnectEngine {
            fn carries_admin_calls(&self) -> bool {
                false
            }
            fn is_alive(&self) -> bool {
                true
            }
            fn isolates_kv_events(&self) -> bool {
                true
            }
            fn classify_primary_error(&self, status: &Status) -> PrimaryStatusKind {
                PrimaryStatusKind::from_status(status, PrimaryErrorOrigin::WireStatus)
            }
            async fn health_answer(&self) -> Result<HealthAnswer, Status> {
                Err(Status::unimplemented("unused"))
            }
            async fn get_loads(&self) -> Result<WorkerLoadResponse, Status> {
                let call = self.load_calls.fetch_add(1, Ordering::Relaxed) + 1;
                match self.probe_mode.load(Ordering::Relaxed) {
                    x if x == ProbeBehavior::EngineDown as u8 => {
                        let mut status = Status::unavailable("engine is still connecting");
                        status.metadata_mut().insert(
                            ENGINE_UNAVAILABLE_METADATA_KEY,
                            tonic::metadata::MetadataValue::from_static("1"),
                        );
                        Err(status)
                    }
                    x if x == ProbeBehavior::SlowThenOk as u8 => {
                        tokio::time::sleep(Duration::from_millis(1_500)).await;
                        Ok(WorkerLoadResponse::default())
                    }
                    _ => {
                        if call == 1 {
                            Err(Status::internal("transient scheduler error"))
                        } else {
                            Ok(WorkerLoadResponse::default())
                        }
                    }
                }
            }
            async fn flush_cache(&self, _: f32) -> Result<AdminAnswer, Status> {
                Err(Status::unimplemented("unused"))
            }
            async fn start_profile(&self, _: &ProfileOptions) -> Result<AdminAnswer, Status> {
                Err(Status::unimplemented("unused"))
            }
            async fn stop_profile(&self) -> Result<AdminAnswer, Status> {
                Err(Status::unimplemented("unused"))
            }
            async fn model_labels(&self) -> Result<HashMap<String, String>, Status> {
                Ok(HashMap::new())
            }
            async fn server_labels(&self) -> Result<HashMap<String, String>, Status> {
                Ok(HashMap::new())
            }
            async fn subscribe_kv_events(
                &self,
                _: u64,
            ) -> Result<tonic::Streaming<KvEventBatch>, Status> {
                Err(Status::unimplemented("unused"))
            }
            async fn subscribe_load_records(&self) -> Result<LoadRecordStream, Status> {
                if self.stream_mode.load(Ordering::Relaxed) == StreamBehavior::IdleForever as u8 {
                    return Ok(Box::pin(futures::stream::pending()));
                }
                let batch = KvEventBatch {
                    sequence_number: 0,
                    dp_rank: Some(0),
                    events: Vec::new(),
                    load: Some(EngineLoad {
                        running_requests: 1,
                        load_only: true,
                        ..Default::default()
                    }),
                    ..Default::default()
                };
                Ok(Box::pin(futures::stream::iter(vec![Ok(batch)])))
            }
        }

        let arm_outage = |worker: &Arc<dyn Worker>| {
            for _ in 0..8 {
                worker.record_circuit_breaker_outcome(false);
            }
            assert!(!worker.circuit_breaker_can_execute());
            liveness::on_contact_failed(worker, "prior engine-link outage");
            worker
                .runtime_state()
                .expect("runtime state")
                .set_stall(Some(StallReason::Unreachable));
        };

        let probe_mode = Arc::new(AtomicU8::new(ProbeBehavior::EngineDown as u8));
        let stream_mode = Arc::new(AtomicU8::new(StreamBehavior::OneRecordThenEnd as u8));
        let load_calls = Arc::new(AtomicUsize::new(0));
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://loads-reconnect:8000")
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Grpc)
                .circuit_breaker_config(CircuitBreakerConfig::default())
                .engine_connection(LoadsReconnectEngine {
                    probe_mode: Arc::clone(&probe_mode),
                    stream_mode: Arc::clone(&stream_mode),
                    load_calls: Arc::clone(&load_calls),
                })
                .build(),
        );
        let wake = worker.runtime_state().map(|s| s.contact_wake());
        let sub = WorkerSubscription {
            worker: &worker,
            worker_url: "grpc://loads-reconnect:8000",
            model_id: "m",
            role: Role::<Said>::Loads,
            load_sink: None,
            wake: wake.as_ref(),
        };
        let mut backoff = Backoff::new();
        let (_tx, mut rx) = oneshot::channel::<()>();

        // 1. Engine link still down: `loads_only` stream opens (even with a
        //    queued item), but immediate primary confirmation fails with the
        //    tagged engine-link `Unavailable`. The stream is aborted before
        //    draining, keeping veto, pending flag, and open breaker intact.
        arm_outage(&worker);
        let round = Rounds::subscription_round(&sub, &mut backoff, &mut rx).await;
        assert!(matches!(round, Round::Backoff));
        assert_eq!(load_calls.load(Ordering::Relaxed), 1);
        assert_eq!(
            worker.stall_reason(),
            Some(StallReason::Unreachable),
            "failed primary confirmation must preserve Unreachable veto"
        );
        assert!(
            !worker.circuit_breaker_can_execute(),
            "failed primary confirmation must preserve open circuit breaker"
        );
        assert!(
            worker
                .runtime_state()
                .expect("runtime state")
                .transport_failure_pending(),
            "failed primary confirmation must preserve pending transport failure"
        );

        // 2. Slow primary `get_loads()` (1.5 s) while a genuine load record
        //    arrives immediately: concurrent draining processes the record at
        //    once and clears the pending failure/veto without blocking behind
        //    `get_loads()`.
        probe_mode.store(ProbeBehavior::SlowThenOk as u8, Ordering::Relaxed);
        let start = Instant::now();
        let round = Rounds::subscription_round(&sub, &mut backoff, &mut rx).await;
        assert!(matches!(round, Round::Backoff));
        assert!(
            start.elapsed() < Duration::from_millis(500),
            "genuine load record must not wait behind a slow primary get_loads (elapsed={:?})",
            start.elapsed()
        );
        assert_eq!(
            worker.stall_reason(),
            None,
            "genuine load record must clear Unreachable veto immediately"
        );
        assert!(
            worker.circuit_breaker_can_execute(),
            "genuine load record must reset the circuit breaker"
        );
        assert!(
            !worker
                .runtime_state()
                .expect("runtime state")
                .transport_failure_pending(),
            "genuine load record must clear pending transport failure"
        );

        // 3. Idle stream (no batches/records yet) with an initially
        //    inconclusive primary probe: confirmation retries with bounded
        //    backoff while the stream stays open, clearing the veto and
        //    resetting the breaker once primary `get_loads()` succeeds.
        arm_outage(&worker);
        load_calls.store(0, Ordering::Relaxed);
        probe_mode.store(
            ProbeBehavior::InconclusiveOnceThenOk as u8,
            Ordering::Relaxed,
        );
        stream_mode.store(StreamBehavior::IdleForever as u8, Ordering::Relaxed);
        let (shutdown_tx, mut shutdown_rx) = oneshot::channel::<()>();
        let worker_poll = Arc::clone(&worker);
        let calls_poll = Arc::clone(&load_calls);
        let (round, ()) = tokio::join!(
            Rounds::subscription_round(&sub, &mut backoff, &mut shutdown_rx),
            async move {
                let deadline = Instant::now() + Duration::from_secs(3);
                while worker_poll.stall_reason().is_some() || calls_poll.load(Ordering::Relaxed) < 2
                {
                    assert!(
                        Instant::now() < deadline,
                        "inconclusive primary probe must retry and recover an idle stream"
                    );
                    tokio::time::sleep(Duration::from_millis(20)).await;
                }
                let _ = shutdown_tx.send(());
            }
        );
        assert!(
            matches!(round, Round::Shutdown),
            "idle stream must stay open through inconclusive retry until shutdown"
        );
        assert!(
            load_calls.load(Ordering::Relaxed) >= 2,
            "inconclusive probe must retry primary confirmation"
        );
        assert_eq!(worker.stall_reason(), None);
        assert!(worker.circuit_breaker_can_execute());
        assert!(!worker
            .runtime_state()
            .expect("runtime state")
            .transport_failure_pending());
    }

    /// When a servicer without a KV publisher finishes its engine handshake,
    /// `SubscribeKvEvents` transitions from tagged `Unavailable` to
    /// `Unimplemented`. Exiting with `Round::Unsupported` must reconfirm the
    /// primary first — both during the pending-failure grace period (before
    /// veto) and after an `Unreachable` veto — while keeping the failure armed
    /// if the primary is still failing.
    #[tokio::test]
    async fn isolated_unimplemented_reconfirms_primary_and_clears_pending_startup_failure() {
        use std::{
            collections::HashMap,
            sync::atomic::{AtomicBool, AtomicUsize, Ordering},
        };

        use tonic::Status;

        use crate::{
            connection::engine::{
                AdminAnswer, HealthAnswer, PrimaryErrorOrigin, ENGINE_UNAVAILABLE_METADATA_KEY,
            },
            health::circuit_breaker::CircuitBreakerConfig,
            identity::basic::{ConnectionMode, WorkerType},
            worker::{ProfileOptions, WorkerLoadResponse},
        };

        struct StartupDisabledKvEngine {
            kv_disabled: Arc<AtomicBool>,
            primary_ready: Arc<AtomicBool>,
            load_calls: Arc<AtomicUsize>,
        }

        #[tonic::async_trait]
        impl EngineConnection for StartupDisabledKvEngine {
            fn carries_admin_calls(&self) -> bool {
                false
            }
            fn is_alive(&self) -> bool {
                true
            }
            fn isolates_kv_events(&self) -> bool {
                true
            }
            fn classify_primary_error(&self, status: &Status) -> PrimaryStatusKind {
                PrimaryStatusKind::from_status(status, PrimaryErrorOrigin::WireStatus)
            }
            async fn health_answer(&self) -> Result<HealthAnswer, Status> {
                Err(Status::unimplemented("unused"))
            }
            async fn get_loads(&self) -> Result<WorkerLoadResponse, Status> {
                self.load_calls.fetch_add(1, Ordering::Relaxed);
                if self.primary_ready.load(Ordering::Relaxed) {
                    Ok(WorkerLoadResponse::default())
                } else {
                    let mut status = Status::unavailable("engine is still connecting");
                    status.metadata_mut().insert(
                        ENGINE_UNAVAILABLE_METADATA_KEY,
                        tonic::metadata::MetadataValue::from_static("1"),
                    );
                    Err(status)
                }
            }
            async fn flush_cache(&self, _: f32) -> Result<AdminAnswer, Status> {
                Err(Status::unimplemented("unused"))
            }
            async fn start_profile(&self, _: &ProfileOptions) -> Result<AdminAnswer, Status> {
                Err(Status::unimplemented("unused"))
            }
            async fn stop_profile(&self) -> Result<AdminAnswer, Status> {
                Err(Status::unimplemented("unused"))
            }
            async fn model_labels(&self) -> Result<HashMap<String, String>, Status> {
                Ok(HashMap::new())
            }
            async fn server_labels(&self) -> Result<HashMap<String, String>, Status> {
                Ok(HashMap::new())
            }
            async fn subscribe_kv_events(
                &self,
                _: u64,
            ) -> Result<tonic::Streaming<KvEventBatch>, Status> {
                if self.kv_disabled.load(Ordering::Relaxed) {
                    Err(Status::unimplemented("KV event publisher not configured"))
                } else {
                    let mut status = Status::unavailable("engine is still connecting");
                    status.metadata_mut().insert(
                        ENGINE_UNAVAILABLE_METADATA_KEY,
                        tonic::metadata::MetadataValue::from_static("1"),
                    );
                    Err(status)
                }
            }
            async fn subscribe_load_records(&self) -> Result<LoadRecordStream, Status> {
                Err(Status::unimplemented("unused"))
            }
        }

        let make_fixture = |url: &'static str| {
            let kv_disabled = Arc::new(AtomicBool::new(false));
            let primary_ready = Arc::new(AtomicBool::new(false));
            let load_calls = Arc::new(AtomicUsize::new(0));
            let worker: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new(url)
                    .worker_type(WorkerType::Regular)
                    .connection_mode(ConnectionMode::Grpc)
                    .circuit_breaker_config(CircuitBreakerConfig::default())
                    .engine_connection(StartupDisabledKvEngine {
                        kv_disabled: Arc::clone(&kv_disabled),
                        primary_ready: Arc::clone(&primary_ready),
                        load_calls: Arc::clone(&load_calls),
                    })
                    .build(),
            );
            (worker, kv_disabled, primary_ready, load_calls)
        };
        let sink = Arc::new(Said::default());

        // Scenario A: first `Unimplemented` arrives during the pending-failure
        // grace period (before `Unreachable` veto) once the handshake finishes.
        {
            let (worker, kv_disabled, primary_ready, load_calls) =
                make_fixture("grpc://startup-no-kv-grace:8000");
            let wake = worker.runtime_state().map(|s| s.contact_wake());
            let sub = WorkerSubscription {
                worker: &worker,
                worker_url: "grpc://startup-no-kv-grace:8000",
                model_id: "m",
                role: Role::Index {
                    sink: sink.as_ref(),
                    id: 1,
                },
                load_sink: None,
                wake: wake.as_ref(),
            };
            let mut backoff = Backoff::new();
            let (_tx, mut rx) = oneshot::channel::<()>();

            let round = Rounds::subscription_round(&sub, &mut backoff, &mut rx).await;
            assert!(matches!(round, Round::Backoff));
            assert_eq!(load_calls.load(Ordering::Relaxed), 1);
            assert_eq!(worker.stall_reason(), None);
            assert!(
                worker
                    .runtime_state()
                    .expect("runtime state")
                    .transport_failure_pending(),
                "tagged startup Unavailable must arm transport_failure_pending"
            );

            kv_disabled.store(true, Ordering::Relaxed);
            primary_ready.store(true, Ordering::Relaxed);
            let (_tx2, rx2) = oneshot::channel::<()>();
            tokio::time::timeout(
                Duration::from_secs(5),
                Rounds::subscription_loop(
                    Arc::clone(&worker),
                    worker.url().to_string(),
                    Some((Arc::clone(&sink), 1)),
                    "m".to_string(),
                    rx2,
                    None,
                ),
            )
            .await
            .expect("Scenario A must finish promptly");
            assert!(
                sink.calls().iter().any(|c| c == "removed 1"),
                "Unimplemented must retire the unsupported KV feed from the sink"
            );
            assert_eq!(load_calls.load(Ordering::Relaxed), 2);
            assert!(
                !worker
                    .runtime_state()
                    .expect("runtime state")
                    .transport_failure_pending(),
                "first Unimplemented after handshake recovery must clear pending startup failure"
            );
            assert_eq!(worker.stall_reason(), None);
        }

        // Scenario B: first `Unimplemented` arrives after an `Unreachable` veto
        // and open circuit breaker once the handshake finishes.
        {
            let (worker, kv_disabled, primary_ready, load_calls) =
                make_fixture("grpc://startup-no-kv-vetoed:8000");
            let wake = worker.runtime_state().map(|s| s.contact_wake());
            let sub = WorkerSubscription {
                worker: &worker,
                worker_url: "grpc://startup-no-kv-vetoed:8000",
                model_id: "m",
                role: Role::Index {
                    sink: sink.as_ref(),
                    id: 2,
                },
                load_sink: None,
                wake: wake.as_ref(),
            };
            let mut backoff = Backoff::new();
            let (_tx, mut rx) = oneshot::channel::<()>();

            let round = Rounds::subscription_round(&sub, &mut backoff, &mut rx).await;
            assert!(matches!(round, Round::Backoff));
            for _ in 0..8 {
                worker.record_circuit_breaker_outcome(false);
            }
            worker
                .runtime_state()
                .expect("runtime state")
                .set_stall(Some(StallReason::Unreachable));

            kv_disabled.store(true, Ordering::Relaxed);
            primary_ready.store(true, Ordering::Relaxed);
            let (_tx2, rx2) = oneshot::channel::<()>();
            tokio::time::timeout(
                Duration::from_secs(5),
                Rounds::subscription_loop(
                    Arc::clone(&worker),
                    worker.url().to_string(),
                    Some((Arc::clone(&sink), 2)),
                    "m".to_string(),
                    rx2,
                    None,
                ),
            )
            .await
            .expect("Scenario B must finish promptly");
            assert!(sink.calls().iter().any(|c| c == "removed 2"));
            assert_eq!(load_calls.load(Ordering::Relaxed), 2);
            assert!(!worker
                .runtime_state()
                .expect("runtime state")
                .transport_failure_pending());
            assert_eq!(
                worker.stall_reason(),
                None,
                "first Unimplemented after handshake recovery must clear Unreachable veto"
            );
            assert!(
                worker.circuit_breaker_can_execute(),
                "first Unimplemented after handshake recovery must reset open breaker"
            );
        }

        // Scenario C: if `Unimplemented` arrives while the primary is still
        // failing, `subscription_loop` retires the unsupported feed from the
        // sink immediately and then keeps retrying guarded primary confirmation
        // with bounded backoff until the worker either recovers or shuts down.
        {
            let (worker, kv_disabled, _primary_ready, load_calls) =
                make_fixture("grpc://startup-no-kv-still-down:8000");
            let wake = worker.runtime_state().map(|s| s.contact_wake());
            let sub = WorkerSubscription {
                worker: &worker,
                worker_url: "grpc://startup-no-kv-still-down:8000",
                model_id: "m",
                role: Role::Index {
                    sink: sink.as_ref(),
                    id: 3,
                },
                load_sink: None,
                wake: wake.as_ref(),
            };
            let mut backoff = Backoff::new();
            let (_tx, mut rx) = oneshot::channel::<()>();

            let round = Rounds::subscription_round(&sub, &mut backoff, &mut rx).await;
            assert!(matches!(round, Round::Backoff));
            kv_disabled.store(true, Ordering::Relaxed);
            let calls_check = Arc::clone(&load_calls);
            let sink_check = Arc::clone(&sink);
            let (tx2, rx2) = oneshot::channel::<()>();
            tokio::time::timeout(Duration::from_secs(5), async {
                tokio::join!(
                    Rounds::subscription_loop(
                        Arc::clone(&worker),
                        worker.url().to_string(),
                        Some((Arc::clone(&sink), 3)),
                        "m".to_string(),
                        rx2,
                        None,
                    ),
                    async move {
                        let deadline = Instant::now() + Duration::from_secs(2);
                        while calls_check.load(Ordering::Relaxed) < 3
                            || !sink_check.calls().iter().any(|c| c == "removed 3")
                        {
                            assert!(
                                Instant::now() < deadline,
                                "Unimplemented must retire feed and keep retrying primary confirmation while failing; calls={:?}",
                                sink_check.calls()
                            );
                            tokio::time::sleep(Duration::from_millis(10)).await;
                        }
                        let _ = tx2.send(());
                    }
                )
            })
            .await
            .expect("Scenario C must finish promptly on shutdown");
            assert!(load_calls.load(Ordering::Relaxed) >= 3);
            assert!(
                worker
                    .runtime_state()
                    .expect("runtime state")
                    .transport_failure_pending(),
                "pending failure must stay armed if primary reconfirmation still fails"
            );
        }
    }

    /// A short-lived stream (immediate EOF or first-message non-connection
    /// error like `OutOfRange`) that ends without genuine contact must not
    /// cancel recovery: `subscription_round` runs one bounded,
    /// shutdown-cancellable primary probe before returning so a recovered
    /// `NotReady` worker clears its veto and emits `WorkerSignal::Connected`.
    #[tokio::test]
    async fn isolated_short_lived_stream_still_completes_primary_recovery_probe() {
        use std::{
            collections::HashMap,
            sync::atomic::{AtomicBool, AtomicUsize, Ordering},
        };

        use tokio::sync::mpsc;
        use tonic::Status;

        use crate::{
            connection::engine::{AdminAnswer, HealthAnswer, PrimaryErrorOrigin},
            identity::basic::{ConnectionMode, WorkerType},
            registry::event::WorkerSignal,
            worker::{ProfileOptions, WorkerLoadResponse, WorkerStatus},
        };

        struct ShortStreamEngine {
            emit_out_of_range: bool,
            load_calls: Arc<AtomicUsize>,
        }

        #[tonic::async_trait]
        impl EngineConnection for ShortStreamEngine {
            fn carries_admin_calls(&self) -> bool {
                false
            }
            fn is_alive(&self) -> bool {
                true
            }
            fn isolates_kv_events(&self) -> bool {
                true
            }
            fn classify_primary_error(&self, status: &Status) -> PrimaryStatusKind {
                PrimaryStatusKind::from_status(status, PrimaryErrorOrigin::WireStatus)
            }
            async fn health_answer(&self) -> Result<HealthAnswer, Status> {
                Err(Status::unimplemented("unused"))
            }
            async fn get_loads(&self) -> Result<WorkerLoadResponse, Status> {
                // Count probe starts BEFORE the sleep so the assertion verifies
                // the exact same in-flight probe was preserved across stream
                // completion rather than restarted from scratch.
                self.load_calls.fetch_add(1, Ordering::Relaxed);
                tokio::time::sleep(Duration::from_millis(50)).await;
                Ok(WorkerLoadResponse::default())
            }
            async fn flush_cache(&self, _: f32) -> Result<AdminAnswer, Status> {
                Err(Status::unimplemented("unused"))
            }
            async fn start_profile(&self, _: &ProfileOptions) -> Result<AdminAnswer, Status> {
                Err(Status::unimplemented("unused"))
            }
            async fn stop_profile(&self) -> Result<AdminAnswer, Status> {
                Err(Status::unimplemented("unused"))
            }
            async fn model_labels(&self) -> Result<HashMap<String, String>, Status> {
                Ok(HashMap::new())
            }
            async fn server_labels(&self) -> Result<HashMap<String, String>, Status> {
                Ok(HashMap::new())
            }
            async fn subscribe_kv_events(
                &self,
                _: u64,
            ) -> Result<tonic::Streaming<KvEventBatch>, Status> {
                Err(Status::unimplemented("unused"))
            }
            async fn subscribe_load_records(&self) -> Result<LoadRecordStream, Status> {
                if self.emit_out_of_range {
                    Ok(Box::pin(futures::stream::iter(vec![Err(
                        Status::out_of_range("cursor expired"),
                    )])))
                } else {
                    Ok(Box::pin(futures::stream::empty()))
                }
            }
        }

        for (case, emit_out_of_range) in [("eof", false), ("out_of_range", true)] {
            let load_calls = Arc::new(AtomicUsize::new(0));
            let connected_seen = Arc::new(AtomicBool::new(false));
            let (signal_tx, mut signal_rx) = mpsc::unbounded_channel();
            let worker: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new(format!("grpc://short-stream-{case}:8000"))
                    .worker_type(WorkerType::Regular)
                    .connection_mode(ConnectionMode::Grpc)
                    .connect_signal_tx(signal_tx)
                    .engine_connection(ShortStreamEngine {
                        emit_out_of_range,
                        load_calls: Arc::clone(&load_calls),
                    })
                    .build(),
            );
            worker.set_status(WorkerStatus::NotReady);
            liveness::on_contact_failed(&worker, "prior outage");
            worker
                .runtime_state()
                .expect("runtime state")
                .set_stall(Some(StallReason::Unreachable));

            let wake = worker.runtime_state().map(|s| s.contact_wake());
            let sub = WorkerSubscription {
                worker: &worker,
                worker_url: worker.url(),
                model_id: "m",
                role: Role::<Said>::Loads,
                load_sink: None,
                wake: wake.as_ref(),
            };
            let mut backoff = Backoff::new();
            let (_tx, mut rx) = oneshot::channel::<()>();

            let round = Rounds::subscription_round(&sub, &mut backoff, &mut rx).await;
            assert!(matches!(round, Round::Backoff), "{case}");
            assert_eq!(
                load_calls.load(Ordering::Relaxed),
                1,
                "{case}: post-drain primary probe must run to completion"
            );
            assert_eq!(
                worker.stall_reason(),
                None,
                "{case}: post-drain primary probe must clear Unreachable veto"
            );
            assert!(
                !worker
                    .runtime_state()
                    .expect("runtime state")
                    .transport_failure_pending(),
                "{case}: post-drain primary probe must clear pending transport failure"
            );
            while let Ok(sig) = signal_rx.try_recv() {
                if matches!(sig, WorkerSignal::Connected(_)) {
                    connected_seen.store(true, Ordering::Relaxed);
                }
            }
            assert!(
                connected_seen.load(Ordering::Relaxed),
                "{case}: NotReady worker must emit WorkerSignal::Connected on recovery"
            );
        }
    }

    /// A delayed primary failure must not undo recovery already recorded by a
    /// genuine load record on a stream that remains open after its first item.
    #[tokio::test]
    async fn delayed_primary_failure_cannot_undo_stream_contact_recovery() {
        use std::{
            collections::HashMap,
            sync::atomic::{AtomicUsize, Ordering},
        };

        use futures::StreamExt as _;
        use tonic::Status;

        use crate::{
            connection::engine::{
                AdminAnswer, HealthAnswer, PrimaryErrorOrigin, ENGINE_UNAVAILABLE_METADATA_KEY,
            },
            identity::basic::{ConnectionMode, WorkerType},
            worker::{ProfileOptions, WorkerLoadResponse},
        };

        struct DelayedFailEngine {
            fail_gate: Arc<tokio::sync::Notify>,
            probe_started: Arc<tokio::sync::Notify>,
            load_calls: Arc<AtomicUsize>,
        }

        #[tonic::async_trait]
        impl EngineConnection for DelayedFailEngine {
            fn carries_admin_calls(&self) -> bool {
                false
            }
            fn is_alive(&self) -> bool {
                true
            }
            fn isolates_kv_events(&self) -> bool {
                true
            }
            fn classify_primary_error(&self, status: &Status) -> PrimaryStatusKind {
                PrimaryStatusKind::from_status(status, PrimaryErrorOrigin::WireStatus)
            }
            async fn health_answer(&self) -> Result<HealthAnswer, Status> {
                Err(Status::unimplemented("unused"))
            }
            async fn get_loads(&self) -> Result<WorkerLoadResponse, Status> {
                self.load_calls.fetch_add(1, Ordering::Relaxed);
                self.probe_started.notify_one();
                self.fail_gate.notified().await;
                let mut status = Status::unavailable("delayed engine-link failure");
                status.metadata_mut().insert(
                    ENGINE_UNAVAILABLE_METADATA_KEY,
                    tonic::metadata::MetadataValue::from_static("1"),
                );
                Err(status)
            }
            async fn flush_cache(&self, _: f32) -> Result<AdminAnswer, Status> {
                Err(Status::unimplemented("unused"))
            }
            async fn start_profile(&self, _: &ProfileOptions) -> Result<AdminAnswer, Status> {
                Err(Status::unimplemented("unused"))
            }
            async fn stop_profile(&self) -> Result<AdminAnswer, Status> {
                Err(Status::unimplemented("unused"))
            }
            async fn model_labels(&self) -> Result<HashMap<String, String>, Status> {
                Ok(HashMap::new())
            }
            async fn server_labels(&self) -> Result<HashMap<String, String>, Status> {
                Ok(HashMap::new())
            }
            async fn subscribe_kv_events(
                &self,
                _: u64,
            ) -> Result<tonic::Streaming<KvEventBatch>, Status> {
                Err(Status::unimplemented("unused"))
            }
            async fn subscribe_load_records(&self) -> Result<LoadRecordStream, Status> {
                let fail_gate = Arc::clone(&self.fail_gate);
                let probe_started = Arc::clone(&self.probe_started);
                let first = futures::stream::once(async move {
                    // Wait until the concurrent `get_loads()` probe is
                    // suspended, then deliver a genuine load record and
                    // release the delayed failure on the same turn.
                    probe_started.notified().await;
                    fail_gate.notify_one();
                    Ok(KvEventBatch {
                        sequence_number: 0,
                        dp_rank: Some(0),
                        events: Vec::new(),
                        load: Some(EngineLoad {
                            running_requests: 1,
                            load_only: true,
                            ..Default::default()
                        }),
                        ..Default::default()
                    })
                });
                Ok(Box::pin(first.chain(futures::stream::pending())))
            }
        }

        let fail_gate = Arc::new(tokio::sync::Notify::new());
        let probe_started = Arc::new(tokio::sync::Notify::new());
        let load_calls = Arc::new(AtomicUsize::new(0));
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://delayed-fail-race:8000")
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Grpc)
                .engine_connection(DelayedFailEngine {
                    fail_gate: Arc::clone(&fail_gate),
                    probe_started: Arc::clone(&probe_started),
                    load_calls: Arc::clone(&load_calls),
                })
                .build(),
        );
        liveness::on_contact_failed(&worker, "prior outage");
        worker
            .runtime_state()
            .expect("runtime state")
            .set_stall(Some(StallReason::Unreachable));

        let wake = worker.runtime_state().map(|s| s.contact_wake());
        let sub = WorkerSubscription {
            worker: &worker,
            worker_url: worker.url(),
            model_id: "m",
            role: Role::<Said>::Loads,
            load_sink: None,
            wake: wake.as_ref(),
        };
        let mut backoff = Backoff::new();
        let (shutdown_tx, mut shutdown_rx) = oneshot::channel::<()>();
        let worker_poll = Arc::clone(&worker);
        let (round, ()) = tokio::join!(
            Rounds::subscription_round(&sub, &mut backoff, &mut shutdown_rx),
            async move {
                // Wait for the genuine record to clear the veto, then give the
                // delayed primary failure ample time to fire if it could race.
                let deadline = Instant::now() + Duration::from_secs(2);
                while worker_poll.stall_reason().is_some() {
                    assert!(Instant::now() < deadline, "record must clear veto");
                    tokio::time::sleep(Duration::from_millis(5)).await;
                }
                tokio::time::sleep(Duration::from_millis(50)).await;
                let _ = shutdown_tx.send(());
            }
        );

        assert!(
            matches!(round, Round::Shutdown),
            "delayed primary failure must not abort a live stream after genuine contact"
        );
        assert_eq!(load_calls.load(Ordering::Relaxed), 1);
        assert_eq!(worker.stall_reason(), None);
        assert!(
            !worker
                .runtime_state()
                .expect("runtime state")
                .transport_failure_pending(),
            "delayed primary failure must not re-arm transport_failure_pending"
        );
    }

    /// On an idle stream, inconclusive primary confirmation probes must retry
    /// with exponential backoff (`INITIAL_RECONNECT_DELAY_MS`, then
    /// `2 * INITIAL_RECONNECT_DELAY_MS`) before succeeding.
    #[tokio::test(start_paused = true)]
    async fn isolated_inconclusive_primary_retries_use_exponential_backoff() {
        use std::{
            collections::HashMap,
            sync::{
                atomic::{AtomicUsize, Ordering},
                Mutex,
            },
        };

        use tonic::Status;

        use crate::{
            connection::engine::{AdminAnswer, HealthAnswer, PrimaryErrorOrigin},
            identity::basic::{ConnectionMode, WorkerType},
            worker::{ProfileOptions, WorkerLoadResponse},
        };

        struct TwoInconclusiveEngine {
            calls: Arc<AtomicUsize>,
            timestamps: Arc<Mutex<Vec<tokio::time::Instant>>>,
        }

        #[tonic::async_trait]
        impl EngineConnection for TwoInconclusiveEngine {
            fn carries_admin_calls(&self) -> bool {
                false
            }
            fn is_alive(&self) -> bool {
                true
            }
            fn isolates_kv_events(&self) -> bool {
                true
            }
            fn classify_primary_error(&self, status: &Status) -> PrimaryStatusKind {
                PrimaryStatusKind::from_status(status, PrimaryErrorOrigin::WireStatus)
            }
            async fn health_answer(&self) -> Result<HealthAnswer, Status> {
                Err(Status::unimplemented("unused"))
            }
            async fn get_loads(&self) -> Result<WorkerLoadResponse, Status> {
                let n = self.calls.fetch_add(1, Ordering::Relaxed) + 1;
                self.timestamps
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .push(tokio::time::Instant::now());
                if n <= 2 {
                    Err(Status::internal("inconclusive scheduler error"))
                } else {
                    Ok(WorkerLoadResponse::default())
                }
            }
            async fn flush_cache(&self, _: f32) -> Result<AdminAnswer, Status> {
                Err(Status::unimplemented("unused"))
            }
            async fn start_profile(&self, _: &ProfileOptions) -> Result<AdminAnswer, Status> {
                Err(Status::unimplemented("unused"))
            }
            async fn stop_profile(&self) -> Result<AdminAnswer, Status> {
                Err(Status::unimplemented("unused"))
            }
            async fn model_labels(&self) -> Result<HashMap<String, String>, Status> {
                Ok(HashMap::new())
            }
            async fn server_labels(&self) -> Result<HashMap<String, String>, Status> {
                Ok(HashMap::new())
            }
            async fn subscribe_kv_events(
                &self,
                _: u64,
            ) -> Result<tonic::Streaming<KvEventBatch>, Status> {
                Err(Status::unimplemented("unused"))
            }
            async fn subscribe_load_records(&self) -> Result<LoadRecordStream, Status> {
                Ok(Box::pin(futures::stream::pending()))
            }
        }

        let calls = Arc::new(AtomicUsize::new(0));
        let timestamps = Arc::new(Mutex::new(Vec::new()));
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://inconclusive-backoff:8000")
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Grpc)
                .engine_connection(TwoInconclusiveEngine {
                    calls: Arc::clone(&calls),
                    timestamps: Arc::clone(&timestamps),
                })
                .build(),
        );
        liveness::on_contact_failed(&worker, "prior outage");
        worker
            .runtime_state()
            .expect("runtime state")
            .set_stall(Some(StallReason::Unreachable));

        let wake = worker.runtime_state().map(|s| s.contact_wake());
        let sub = WorkerSubscription {
            worker: &worker,
            worker_url: worker.url(),
            model_id: "m",
            role: Role::<Said>::Loads,
            load_sink: None,
            wake: wake.as_ref(),
        };
        let mut backoff = Backoff::new();
        let (shutdown_tx, mut shutdown_rx) = oneshot::channel::<()>();
        let worker_poll = Arc::clone(&worker);
        let (round, ()) = tokio::time::timeout(Duration::from_secs(10), async {
            tokio::join!(
                Rounds::subscription_round(&sub, &mut backoff, &mut shutdown_rx),
                async move {
                    while worker_poll.stall_reason().is_some() {
                        tokio::time::sleep(Duration::from_millis(10)).await;
                    }
                    let _ = shutdown_tx.send(());
                }
            )
        })
        .await
        .expect("exponential-backoff primary retries must complete promptly");

        assert!(matches!(round, Round::Shutdown));
        assert_eq!(calls.load(Ordering::Relaxed), 3);
        let times = timestamps
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        assert_eq!(times.len(), 3);
        assert_eq!(
            times[1].duration_since(times[0]),
            Duration::from_millis(INITIAL_RECONNECT_DELAY_MS),
            "first retry must wait INITIAL_RECONNECT_DELAY_MS"
        );
        assert_eq!(
            times[2].duration_since(times[1]),
            Duration::from_millis(INITIAL_RECONNECT_DELAY_MS * 2),
            "second retry must double to 2 * INITIAL_RECONNECT_DELAY_MS"
        );
        assert_eq!(worker.stall_reason(), None);
        assert!(!worker
            .runtime_state()
            .expect("runtime state")
            .transport_failure_pending());
    }

    /// If another path (such as a concurrent load poll) restores contact while
    /// the post-drain bounded primary probe is waiting on `get_loads()`, a
    /// delayed primary failure must not re-arm `transport_failure_pending` or
    /// re-veto the recovered worker.
    #[tokio::test]
    async fn post_drain_primary_probe_does_not_undo_concurrent_contact_recovery() {
        use std::{
            collections::HashMap,
            sync::atomic::{AtomicUsize, Ordering},
        };

        use tonic::Status;

        use crate::{
            connection::engine::{
                AdminAnswer, HealthAnswer, PrimaryErrorOrigin, ENGINE_UNAVAILABLE_METADATA_KEY,
            },
            identity::basic::{ConnectionMode, WorkerType},
            worker::{ProfileOptions, WorkerLoadResponse},
        };

        struct PostDrainRaceEngine {
            probe_started: Arc<tokio::sync::Notify>,
            release_failure: Arc<tokio::sync::Notify>,
            load_calls: Arc<AtomicUsize>,
        }

        #[tonic::async_trait]
        impl EngineConnection for PostDrainRaceEngine {
            fn carries_admin_calls(&self) -> bool {
                false
            }
            fn is_alive(&self) -> bool {
                true
            }
            fn isolates_kv_events(&self) -> bool {
                true
            }
            fn classify_primary_error(&self, status: &Status) -> PrimaryStatusKind {
                PrimaryStatusKind::from_status(status, PrimaryErrorOrigin::WireStatus)
            }
            async fn health_answer(&self) -> Result<HealthAnswer, Status> {
                Err(Status::unimplemented("unused"))
            }
            async fn get_loads(&self) -> Result<WorkerLoadResponse, Status> {
                self.load_calls.fetch_add(1, Ordering::Relaxed);
                self.probe_started.notify_one();
                self.release_failure.notified().await;
                let mut status = Status::unavailable("delayed failure after recovery");
                status.metadata_mut().insert(
                    ENGINE_UNAVAILABLE_METADATA_KEY,
                    tonic::metadata::MetadataValue::from_static("1"),
                );
                Err(status)
            }
            async fn flush_cache(&self, _: f32) -> Result<AdminAnswer, Status> {
                Err(Status::unimplemented("unused"))
            }
            async fn start_profile(&self, _: &ProfileOptions) -> Result<AdminAnswer, Status> {
                Err(Status::unimplemented("unused"))
            }
            async fn stop_profile(&self) -> Result<AdminAnswer, Status> {
                Err(Status::unimplemented("unused"))
            }
            async fn model_labels(&self) -> Result<HashMap<String, String>, Status> {
                Ok(HashMap::new())
            }
            async fn server_labels(&self) -> Result<HashMap<String, String>, Status> {
                Ok(HashMap::new())
            }
            async fn subscribe_kv_events(
                &self,
                _: u64,
            ) -> Result<tonic::Streaming<KvEventBatch>, Status> {
                Err(Status::unimplemented("unused"))
            }
            async fn subscribe_load_records(&self) -> Result<LoadRecordStream, Status> {
                // Immediate EOF so the round transitions straight into
                // `finish_one_bounded_probe`.
                Ok(Box::pin(futures::stream::empty()))
            }
        }

        let probe_started = Arc::new(tokio::sync::Notify::new());
        let release_failure = Arc::new(tokio::sync::Notify::new());
        let load_calls = Arc::new(AtomicUsize::new(0));
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://post-drain-contact-race:8000")
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Grpc)
                .engine_connection(PostDrainRaceEngine {
                    probe_started: Arc::clone(&probe_started),
                    release_failure: Arc::clone(&release_failure),
                    load_calls: Arc::clone(&load_calls),
                })
                .build(),
        );
        liveness::on_contact_failed(&worker, "prior outage");
        worker
            .runtime_state()
            .expect("runtime state")
            .set_stall(Some(StallReason::Unreachable));

        let wake = worker.runtime_state().map(|s| s.contact_wake());
        let sub = WorkerSubscription {
            worker: &worker,
            worker_url: worker.url(),
            model_id: "m",
            role: Role::<Said>::Loads,
            load_sink: None,
            wake: wake.as_ref(),
        };
        let mut backoff = Backoff::new();
        let (_tx, mut rx) = oneshot::channel::<()>();
        let worker_recover = Arc::clone(&worker);
        let started_wait = Arc::clone(&probe_started);
        let release_go = Arc::clone(&release_failure);
        let (round, ()) = tokio::time::timeout(Duration::from_secs(5), async {
            tokio::join!(
                Rounds::subscription_round(&sub, &mut backoff, &mut rx),
                async move {
                    started_wait.notified().await;
                    // Give the EOF stream a turn to enter `finish_one_bounded_probe`,
                    // then restore contact via another path and release the delayed
                    // failure at the same time.
                    tokio::time::sleep(Duration::from_millis(20)).await;
                    liveness::on_contact(&worker_recover);
                    release_go.notify_one();
                }
            )
        })
        .await
        .expect("post-drain probe race test must finish promptly");

        assert!(matches!(round, Round::Backoff));
        assert_eq!(
            load_calls.load(Ordering::Relaxed),
            1,
            "the in-flight probe must not be restarted on EOF"
        );
        assert_eq!(worker.stall_reason(), None);
        assert!(
            !worker
                .runtime_state()
                .expect("runtime state")
                .transport_failure_pending(),
            "post-drain delayed failure must not re-arm transport_failure_pending after contact"
        );
    }

    /// A `DataLoss` stream error (publisher restart) must invalidate the KV
    /// index via `sink.resync(..., DataLoss)` BEFORE awaiting the post-drain
    /// primary confirmation probe, so stale entries are never left routable
    /// while `get_loads()` is in flight.
    #[tokio::test]
    async fn data_loss_invalidates_kv_index_before_post_drain_primary_probe() {
        use std::{
            collections::HashMap,
            sync::atomic::{AtomicUsize, Ordering},
        };

        use tonic::Status;

        use crate::{
            connection::engine::{AdminAnswer, HealthAnswer, PrimaryErrorOrigin},
            identity::basic::{ConnectionMode, WorkerType},
            worker::{ProfileOptions, WorkerLoadResponse},
        };

        struct DataLossProbeEngine {
            inner: ScriptedEngine,
            probe_started: Arc<tokio::sync::Notify>,
            release_probe: Arc<tokio::sync::Notify>,
            load_calls: Arc<AtomicUsize>,
        }

        #[tonic::async_trait]
        impl EngineConnection for DataLossProbeEngine {
            fn carries_admin_calls(&self) -> bool {
                false
            }
            fn is_alive(&self) -> bool {
                true
            }
            fn isolates_kv_events(&self) -> bool {
                true
            }
            fn classify_primary_error(&self, status: &Status) -> PrimaryStatusKind {
                PrimaryStatusKind::from_status(status, PrimaryErrorOrigin::WireStatus)
            }
            async fn health_answer(&self) -> Result<HealthAnswer, Status> {
                Err(Status::unimplemented("unused"))
            }
            async fn get_loads(&self) -> Result<WorkerLoadResponse, Status> {
                self.load_calls.fetch_add(1, Ordering::Relaxed);
                self.probe_started.notify_one();
                self.release_probe.notified().await;
                Ok(WorkerLoadResponse::default())
            }
            async fn flush_cache(&self, _: f32) -> Result<AdminAnswer, Status> {
                Err(Status::unimplemented("unused"))
            }
            async fn start_profile(&self, _: &ProfileOptions) -> Result<AdminAnswer, Status> {
                Err(Status::unimplemented("unused"))
            }
            async fn stop_profile(&self) -> Result<AdminAnswer, Status> {
                Err(Status::unimplemented("unused"))
            }
            async fn model_labels(&self) -> Result<HashMap<String, String>, Status> {
                Ok(HashMap::new())
            }
            async fn server_labels(&self) -> Result<HashMap<String, String>, Status> {
                Ok(HashMap::new())
            }
            async fn subscribe_kv_events(
                &self,
                start_seq: u64,
            ) -> Result<tonic::Streaming<KvEventBatch>, Status> {
                self.inner.subscribe_kv_events(start_seq).await
            }
            async fn subscribe_load_records(&self) -> Result<LoadRecordStream, Status> {
                Err(Status::unimplemented("unused"))
            }
        }

        let probe_started = Arc::new(tokio::sync::Notify::new());
        let release_probe = Arc::new(tokio::sync::Notify::new());
        let load_calls = Arc::new(AtomicUsize::new(0));
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://data-loss-resync-order:8000")
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Grpc)
                .engine_connection(DataLossProbeEngine {
                    inner: ScriptedEngine::new(Script::Stream(vec![Err(Status::data_loss(
                        "publisher restarted",
                    ))])),
                    probe_started: Arc::clone(&probe_started),
                    release_probe: Arc::clone(&release_probe),
                    load_calls: Arc::clone(&load_calls),
                })
                .build(),
        );
        liveness::on_contact_failed(&worker, "pending startup failure");

        let sink = Arc::new(Said::default());
        let wake = worker.runtime_state().map(|s| s.contact_wake());
        let sub = WorkerSubscription {
            worker: &worker,
            worker_url: worker.url(),
            model_id: "m",
            role: Role::Index {
                sink: sink.as_ref(),
                id: 9,
            },
            load_sink: None,
            wake: wake.as_ref(),
        };
        let mut backoff = Backoff::new();
        let (_tx, mut rx) = oneshot::channel::<()>();
        let sink_check = Arc::clone(&sink);
        let started_wait = Arc::clone(&probe_started);
        let release_go = Arc::clone(&release_probe);
        let (round, ()) = tokio::time::timeout(Duration::from_secs(5), async {
            tokio::join!(
                Rounds::subscription_round(&sub, &mut backoff, &mut rx),
                async move {
                    started_wait.notified().await;
                    // While `get_loads()` is STILL blocked on `release_go`,
                    // `sink.resync` for `DataLoss` must already have run.
                    let deadline = Instant::now() + Duration::from_secs(2);
                    while !sink_check
                        .calls()
                        .iter()
                        .any(|call| call == "resync 9 None data_loss")
                    {
                        assert!(
                            Instant::now() < deadline,
                            "DataLoss must invalidate the KV index before post-drain get_loads finishes; calls={:?}",
                            sink_check.calls()
                        );
                        tokio::time::sleep(Duration::from_millis(5)).await;
                    }
                    release_go.notify_one();
                }
            )
        })
        .await
        .expect("DataLoss ordering test must finish promptly");

        assert!(matches!(round, Round::Again));
        assert_eq!(
            load_calls.load(Ordering::Relaxed),
            1,
            "the in-flight primary probe must be preserved across DataLoss"
        );
        assert!(!worker
            .runtime_state()
            .expect("runtime state")
            .transport_failure_pending());
    }

    /// A `load_only` heartbeat that clears an earlier failure before the stream
    /// fails with `Unavailable` in the same poll must NOT reuse the stale
    /// in-flight probe (whose cancellation would look like `Reachable`); it
    /// must run a fresh primary confirmation so a concurrent primary outage
    /// arms `transport_failure_pending` and returns `Round::Backoff`.
    #[tokio::test]
    async fn heartbeat_then_unavailable_runs_fresh_primary_confirmation() {
        use std::{
            collections::HashMap,
            sync::atomic::{AtomicUsize, Ordering},
        };

        use futures::StreamExt;
        use tonic::Status;

        use crate::{
            connection::engine::{
                AdminAnswer, HealthAnswer, PrimaryErrorOrigin, ENGINE_UNAVAILABLE_METADATA_KEY,
            },
            identity::basic::{ConnectionMode, WorkerType},
            worker::{ProfileOptions, WorkerLoadResponse},
        };

        struct HeartbeatErrorEngine {
            inner: Option<ScriptedEngine>,
            probe_started: Arc<tokio::sync::Notify>,
            park_first_probe: bool,
            load_calls: Arc<AtomicUsize>,
        }

        #[tonic::async_trait]
        impl EngineConnection for HeartbeatErrorEngine {
            fn carries_admin_calls(&self) -> bool {
                false
            }
            fn is_alive(&self) -> bool {
                true
            }
            fn isolates_kv_events(&self) -> bool {
                true
            }
            fn classify_primary_error(&self, status: &Status) -> PrimaryStatusKind {
                PrimaryStatusKind::from_status(status, PrimaryErrorOrigin::WireStatus)
            }
            async fn health_answer(&self) -> Result<HealthAnswer, Status> {
                Err(Status::unimplemented("unused"))
            }
            async fn get_loads(&self) -> Result<WorkerLoadResponse, Status> {
                let call = self.load_calls.fetch_add(1, Ordering::Relaxed);
                if call == 0 {
                    self.probe_started.notify_one();
                    if self.park_first_probe {
                        // Keep the pre-heartbeat probe suspended so it is still
                        // in-flight when the heartbeat + Unavailable arrive.
                        return std::future::pending().await;
                    }
                    tokio::time::sleep(Duration::from_millis(50)).await;
                }
                let mut status = Status::unavailable("primary engine down");
                status.metadata_mut().insert(
                    ENGINE_UNAVAILABLE_METADATA_KEY,
                    tonic::metadata::MetadataValue::from_static("1"),
                );
                Err(status)
            }
            async fn flush_cache(&self, _: f32) -> Result<AdminAnswer, Status> {
                Err(Status::unimplemented("unused"))
            }
            async fn start_profile(&self, _: &ProfileOptions) -> Result<AdminAnswer, Status> {
                Err(Status::unimplemented("unused"))
            }
            async fn stop_profile(&self) -> Result<AdminAnswer, Status> {
                Err(Status::unimplemented("unused"))
            }
            async fn model_labels(&self) -> Result<HashMap<String, String>, Status> {
                Ok(HashMap::new())
            }
            async fn server_labels(&self) -> Result<HashMap<String, String>, Status> {
                Ok(HashMap::new())
            }
            async fn subscribe_kv_events(
                &self,
                start_seq: u64,
            ) -> Result<tonic::Streaming<KvEventBatch>, Status> {
                match &self.inner {
                    Some(inner) => inner.subscribe_kv_events(start_seq).await,
                    None => Err(Status::unimplemented("unused")),
                }
            }
            async fn subscribe_load_records(&self) -> Result<LoadRecordStream, Status> {
                let probe_started = Arc::clone(&self.probe_started);
                let heartbeat = KvEventBatch {
                    load: Some(EngineLoad {
                        load_only: true,
                        ..Default::default()
                    }),
                    ..Default::default()
                };
                // Wait once for `watch_while_draining` to start probe #1 into
                // `in_flight`, then deliver heartbeat + Unavailable in the same
                // poll.
                let stream = futures::stream::once(async move {
                    probe_started.notified().await;
                    Ok(heartbeat)
                })
                .chain(futures::stream::iter([Err(Status::unavailable(
                    "isolated channel dropped",
                ))]));
                Ok(Box::pin(stream))
            }
        }

        // Case 1: in-memory LoadRecordStream deterministically delivers the
        // heartbeat and Unavailable in the same poll while probe #1 is still
        // suspended in `PrimaryConfirmer::in_flight`.
        let load_calls = Arc::new(AtomicUsize::new(0));
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://heartbeat-same-poll-loads:8000")
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Grpc)
                .engine_connection(HeartbeatErrorEngine {
                    inner: None,
                    probe_started: Arc::new(tokio::sync::Notify::new()),
                    park_first_probe: true,
                    load_calls: Arc::clone(&load_calls),
                })
                .build(),
        );
        liveness::on_contact_failed(&worker, "prior outage");
        let wake = worker.runtime_state().map(|s| s.contact_wake());
        let sub = WorkerSubscription {
            worker: &worker,
            worker_url: worker.url(),
            model_id: "m",
            role: Role::<Said>::Loads,
            load_sink: None,
            wake: wake.as_ref(),
        };
        let mut backoff = Backoff::new();
        let (_tx, mut rx) = oneshot::channel::<()>();
        let round = tokio::time::timeout(
            Duration::from_secs(5),
            Rounds::subscription_round(&sub, &mut backoff, &mut rx),
        )
        .await
        .expect("same-poll heartbeat+Unavailable loads test must finish promptly");
        assert!(
            matches!(round, Round::Backoff),
            "fresh primary failure after heartbeat+Unavailable must return Round::Backoff"
        );
        assert_eq!(
            load_calls.load(Ordering::Relaxed),
            2,
            "stale pre-heartbeat probe must be dropped in favor of fresh primary confirmation"
        );
        assert!(
            worker
                .runtime_state()
                .expect("runtime state")
                .transport_failure_pending(),
            "fresh primary failure must re-arm transport_failure_pending"
        );

        // Case 2: indexed stream with elevated backoff; `load_only` clears the
        // old failure without resetting backoff, and the subsequent
        // `Unavailable` still runs fresh primary confirmation and arms the
        // liveness veto instead of entering quiet backoff.
        let heartbeat = KvEventBatch {
            load: Some(EngineLoad {
                load_only: true,
                ..Default::default()
            }),
            ..Default::default()
        };
        let indexed_calls = Arc::new(AtomicUsize::new(0));
        let indexed_worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://heartbeat-same-poll-index:8000")
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Grpc)
                .engine_connection(HeartbeatErrorEngine {
                    inner: Some(ScriptedEngine::new(Script::Stream(vec![
                        Ok(heartbeat),
                        Err(Status::unavailable("isolated channel dropped")),
                    ]))),
                    probe_started: Arc::new(tokio::sync::Notify::new()),
                    park_first_probe: true,
                    load_calls: Arc::clone(&indexed_calls),
                })
                .build(),
        );
        liveness::on_contact_failed(&indexed_worker, "prior outage");
        let sink = Said::default();
        let indexed_wake = indexed_worker.runtime_state().map(|s| s.contact_wake());
        let indexed_sub = WorkerSubscription {
            worker: &indexed_worker,
            worker_url: indexed_worker.url(),
            model_id: "m",
            role: Role::Index {
                sink: &sink,
                id: 11,
            },
            load_sink: None,
            wake: indexed_wake.as_ref(),
        };
        let mut indexed_backoff = Backoff::new();
        indexed_backoff.grow();
        let elevated_delay = indexed_backoff.delay_ms();
        let (_tx2, mut rx2) = oneshot::channel::<()>();
        let indexed_round = tokio::time::timeout(
            Duration::from_secs(5),
            Rounds::subscription_round(&indexed_sub, &mut indexed_backoff, &mut rx2),
        )
        .await
        .expect("indexed heartbeat+Unavailable test must finish promptly");
        assert!(matches!(indexed_round, Round::Backoff));
        assert_eq!(indexed_backoff.delay_ms(), elevated_delay);
        assert_eq!(
            indexed_calls.load(Ordering::Relaxed),
            2,
            "indexed heartbeat+Unavailable must drop the parked probe and run fresh confirmation"
        );
        assert!(indexed_worker
            .runtime_state()
            .expect("runtime state")
            .transport_failure_pending());
    }

    /// A first-message `Unavailable` on an isolated stream while the prior
    /// failure is still pending must reuse the already in-flight primary probe,
    /// and concurrent contact restoring the worker during that blocked probe
    /// must yield `Round::BackoffQuiet` with no pending failure and only one
    /// probe started.
    #[tokio::test]
    async fn first_message_unavailable_reuses_inflight_probe_and_honors_concurrent_contact() {
        use std::{
            collections::HashMap,
            sync::atomic::{AtomicUsize, Ordering},
        };

        use tonic::Status;

        use crate::{
            connection::engine::{
                AdminAnswer, HealthAnswer, PrimaryErrorOrigin, ENGINE_UNAVAILABLE_METADATA_KEY,
            },
            identity::basic::{ConnectionMode, WorkerType},
            worker::{ProfileOptions, WorkerLoadResponse},
        };

        struct FirstUnavailableRaceEngine {
            probe_started: Arc<tokio::sync::Notify>,
            stream_go: Arc<tokio::sync::Notify>,
            release_failure: Arc<tokio::sync::Notify>,
            load_calls: Arc<AtomicUsize>,
        }

        #[tonic::async_trait]
        impl EngineConnection for FirstUnavailableRaceEngine {
            fn carries_admin_calls(&self) -> bool {
                false
            }
            fn is_alive(&self) -> bool {
                true
            }
            fn isolates_kv_events(&self) -> bool {
                true
            }
            fn classify_primary_error(&self, status: &Status) -> PrimaryStatusKind {
                PrimaryStatusKind::from_status(status, PrimaryErrorOrigin::WireStatus)
            }
            async fn health_answer(&self) -> Result<HealthAnswer, Status> {
                Err(Status::unimplemented("unused"))
            }
            async fn get_loads(&self) -> Result<WorkerLoadResponse, Status> {
                self.load_calls.fetch_add(1, Ordering::Relaxed);
                self.probe_started.notify_one();
                self.stream_go.notify_one();
                self.release_failure.notified().await;
                let mut status = Status::unavailable("delayed primary failure");
                status.metadata_mut().insert(
                    ENGINE_UNAVAILABLE_METADATA_KEY,
                    tonic::metadata::MetadataValue::from_static("1"),
                );
                Err(status)
            }
            async fn flush_cache(&self, _: f32) -> Result<AdminAnswer, Status> {
                Err(Status::unimplemented("unused"))
            }
            async fn start_profile(&self, _: &ProfileOptions) -> Result<AdminAnswer, Status> {
                Err(Status::unimplemented("unused"))
            }
            async fn stop_profile(&self) -> Result<AdminAnswer, Status> {
                Err(Status::unimplemented("unused"))
            }
            async fn model_labels(&self) -> Result<HashMap<String, String>, Status> {
                Ok(HashMap::new())
            }
            async fn server_labels(&self) -> Result<HashMap<String, String>, Status> {
                Ok(HashMap::new())
            }
            async fn subscribe_kv_events(
                &self,
                _: u64,
            ) -> Result<tonic::Streaming<KvEventBatch>, Status> {
                Err(Status::unimplemented("unused"))
            }
            async fn subscribe_load_records(&self) -> Result<LoadRecordStream, Status> {
                let stream_go = Arc::clone(&self.stream_go);
                Ok(Box::pin(futures::stream::once(async move {
                    stream_go.notified().await;
                    Err(Status::unavailable(
                        "isolated channel dropped on first message",
                    ))
                })))
            }
        }

        let probe_started = Arc::new(tokio::sync::Notify::new());
        let stream_go = Arc::new(tokio::sync::Notify::new());
        let release_failure = Arc::new(tokio::sync::Notify::new());
        let load_calls = Arc::new(AtomicUsize::new(0));
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://first-unavailable-probe-reuse:8000")
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Grpc)
                .engine_connection(FirstUnavailableRaceEngine {
                    probe_started: Arc::clone(&probe_started),
                    stream_go: Arc::clone(&stream_go),
                    release_failure: Arc::clone(&release_failure),
                    load_calls: Arc::clone(&load_calls),
                })
                .build(),
        );
        liveness::on_contact_failed(&worker, "prior outage");
        worker
            .runtime_state()
            .expect("runtime state")
            .set_stall(Some(StallReason::Unreachable));

        let wake = worker.runtime_state().map(|s| s.contact_wake());
        let sub = WorkerSubscription {
            worker: &worker,
            worker_url: worker.url(),
            model_id: "m",
            role: Role::<Said>::Loads,
            load_sink: None,
            wake: wake.as_ref(),
        };
        let mut backoff = Backoff::new();
        let (_tx, mut rx) = oneshot::channel::<()>();
        let round_fut = Rounds::subscription_round(&sub, &mut backoff, &mut rx);
        tokio::pin!(round_fut);

        let started_wait = Arc::clone(&probe_started);
        tokio::select! {
            biased;
            _ = &mut round_fut => panic!("round returned before primary probe started"),
            () = started_wait.notified() => {}
        }
        assert!(
            tokio::time::timeout(Duration::from_millis(20), &mut round_fut)
                .await
                .is_err(),
            "round must stay pending waiting on the reused probe before contact arrives"
        );
        assert!(
            Rounds::has_pending_primary_failure(&worker),
            "pending failure must still be armed before concurrent contact is injected"
        );

        liveness::on_contact(&worker);
        release_failure.notify_one();
        let round = tokio::time::timeout(Duration::from_secs(5), &mut round_fut)
            .await
            .expect("first-message Unavailable reuse test must finish promptly");

        assert!(
            matches!(round, Round::BackoffQuiet),
            "concurrent contact during reused probe must yield BackoffQuiet"
        );
        assert_eq!(
            load_calls.load(Ordering::Relaxed),
            1,
            "first-message Unavailable must reuse the already in-flight probe"
        );
        assert_eq!(worker.stall_reason(), None);
        assert!(
            !worker
                .runtime_state()
                .expect("runtime state")
                .transport_failure_pending(),
            "concurrent contact during reused probe must leave no pending failure"
        );
    }

    /// If `watch_while_draining` already completed an inconclusive probe and
    /// is sleeping before retry (`in_flight` cleared) when the stream yields
    /// `Unavailable`, the new confirmation probe must still be guarded via
    /// `PrimaryConfirmer::finish_one_bounded_probe` so a delayed primary
    /// failure cannot overwrite concurrent contact.
    #[tokio::test]
    async fn unavailable_after_inconclusive_sleep_guards_probe_against_concurrent_contact() {
        use std::{
            collections::HashMap,
            sync::atomic::{AtomicUsize, Ordering},
        };

        use tonic::Status;

        use crate::{
            connection::engine::{
                AdminAnswer, HealthAnswer, PrimaryErrorOrigin, ENGINE_UNAVAILABLE_METADATA_KEY,
            },
            identity::basic::{ConnectionMode, WorkerType},
            worker::{ProfileOptions, WorkerLoadResponse},
        };

        struct SleepGapProbeEngine {
            first_done: Arc<tokio::sync::Notify>,
            second_started: Arc<tokio::sync::Notify>,
            release_second: Arc<tokio::sync::Notify>,
            load_calls: Arc<AtomicUsize>,
        }

        #[tonic::async_trait]
        impl EngineConnection for SleepGapProbeEngine {
            fn carries_admin_calls(&self) -> bool {
                false
            }
            fn is_alive(&self) -> bool {
                true
            }
            fn isolates_kv_events(&self) -> bool {
                true
            }
            fn classify_primary_error(&self, status: &Status) -> PrimaryStatusKind {
                PrimaryStatusKind::from_status(status, PrimaryErrorOrigin::WireStatus)
            }
            async fn health_answer(&self) -> Result<HealthAnswer, Status> {
                Err(Status::unimplemented("unused"))
            }
            async fn get_loads(&self) -> Result<WorkerLoadResponse, Status> {
                let call = self.load_calls.fetch_add(1, Ordering::Relaxed);
                if call == 0 {
                    // First probe is inconclusive (untagged Unavailable), so
                    // `watch_while_draining` clears `in_flight` and enters its
                    // retry sleep.
                    self.first_done.notify_one();
                    return Err(Status::unavailable("inconclusive transient"));
                }
                self.second_started.notify_one();
                self.release_second.notified().await;
                let mut status = Status::unavailable("delayed primary failure");
                status.metadata_mut().insert(
                    ENGINE_UNAVAILABLE_METADATA_KEY,
                    tonic::metadata::MetadataValue::from_static("1"),
                );
                Err(status)
            }
            async fn flush_cache(&self, _: f32) -> Result<AdminAnswer, Status> {
                Err(Status::unimplemented("unused"))
            }
            async fn start_profile(&self, _: &ProfileOptions) -> Result<AdminAnswer, Status> {
                Err(Status::unimplemented("unused"))
            }
            async fn stop_profile(&self) -> Result<AdminAnswer, Status> {
                Err(Status::unimplemented("unused"))
            }
            async fn model_labels(&self) -> Result<HashMap<String, String>, Status> {
                Ok(HashMap::new())
            }
            async fn server_labels(&self) -> Result<HashMap<String, String>, Status> {
                Ok(HashMap::new())
            }
            async fn subscribe_kv_events(
                &self,
                _: u64,
            ) -> Result<tonic::Streaming<KvEventBatch>, Status> {
                Err(Status::unimplemented("unused"))
            }
            async fn subscribe_load_records(&self) -> Result<LoadRecordStream, Status> {
                let first_done = Arc::clone(&self.first_done);
                Ok(Box::pin(futures::stream::once(async move {
                    first_done.notified().await;
                    // Give `watch_while_draining` a turn to clear `in_flight`
                    // and enter its 100 ms retry sleep before failing the stream.
                    tokio::time::sleep(Duration::from_millis(15)).await;
                    Err(Status::unavailable("stream failed during retry sleep"))
                })))
            }
        }

        let first_done = Arc::new(tokio::sync::Notify::new());
        let second_started = Arc::new(tokio::sync::Notify::new());
        let release_second = Arc::new(tokio::sync::Notify::new());
        let load_calls = Arc::new(AtomicUsize::new(0));
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://sleep-gap-contact-race:8000")
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Grpc)
                .engine_connection(SleepGapProbeEngine {
                    first_done: Arc::clone(&first_done),
                    second_started: Arc::clone(&second_started),
                    release_second: Arc::clone(&release_second),
                    load_calls: Arc::clone(&load_calls),
                })
                .build(),
        );
        liveness::on_contact_failed(&worker, "prior outage");
        worker
            .runtime_state()
            .expect("runtime state")
            .set_stall(Some(StallReason::Unreachable));

        let wake = worker.runtime_state().map(|s| s.contact_wake());
        let sub = WorkerSubscription {
            worker: &worker,
            worker_url: worker.url(),
            model_id: "m",
            role: Role::<Said>::Loads,
            load_sink: None,
            wake: wake.as_ref(),
        };
        let mut backoff = Backoff::new();
        let (_tx, mut rx) = oneshot::channel::<()>();
        let worker_recover = Arc::clone(&worker);
        let second_wait = Arc::clone(&second_started);
        let release_go = Arc::clone(&release_second);
        let (round, ()) = tokio::time::timeout(Duration::from_secs(5), async {
            tokio::join!(
                Rounds::subscription_round(&sub, &mut backoff, &mut rx),
                async move {
                    second_wait.notified().await;
                    tokio::time::sleep(Duration::from_millis(10)).await;
                    liveness::on_contact(&worker_recover);
                    release_go.notify_one();
                }
            )
        })
        .await
        .expect("sleep-gap contact race test must finish promptly");

        assert!(matches!(round, Round::BackoffQuiet));
        assert_eq!(load_calls.load(Ordering::Relaxed), 2);
        assert_eq!(worker.stall_reason(), None);
        assert!(!worker
            .runtime_state()
            .expect("runtime state")
            .transport_failure_pending());
    }

    /// A failed primary probe ready on the same poll as a publisher-restart
    /// `DataLoss` must not discard `sink.resync(..., DataLoss)`.
    #[tokio::test]
    async fn simultaneous_data_loss_and_failed_primary_probe_preserves_resync() {
        use std::{
            collections::HashMap,
            sync::atomic::{AtomicUsize, Ordering},
        };

        use tonic::Status;

        use crate::{
            connection::engine::{
                AdminAnswer, HealthAnswer, PrimaryErrorOrigin, ENGINE_UNAVAILABLE_METADATA_KEY,
            },
            identity::basic::{ConnectionMode, WorkerType},
            worker::{ProfileOptions, WorkerLoadResponse},
        };

        struct SimultaneousDataLossEngine {
            inner: ScriptedEngine,
            load_calls: Arc<AtomicUsize>,
        }

        #[tonic::async_trait]
        impl EngineConnection for SimultaneousDataLossEngine {
            fn carries_admin_calls(&self) -> bool {
                false
            }
            fn is_alive(&self) -> bool {
                true
            }
            fn isolates_kv_events(&self) -> bool {
                true
            }
            fn classify_primary_error(&self, status: &Status) -> PrimaryStatusKind {
                PrimaryStatusKind::from_status(status, PrimaryErrorOrigin::WireStatus)
            }
            async fn health_answer(&self) -> Result<HealthAnswer, Status> {
                Err(Status::unimplemented("unused"))
            }
            async fn get_loads(&self) -> Result<WorkerLoadResponse, Status> {
                self.load_calls.fetch_add(1, Ordering::Relaxed);
                let mut status = Status::unavailable("primary engine down");
                status.metadata_mut().insert(
                    ENGINE_UNAVAILABLE_METADATA_KEY,
                    tonic::metadata::MetadataValue::from_static("1"),
                );
                Err(status)
            }
            async fn flush_cache(&self, _: f32) -> Result<AdminAnswer, Status> {
                Err(Status::unimplemented("unused"))
            }
            async fn start_profile(&self, _: &ProfileOptions) -> Result<AdminAnswer, Status> {
                Err(Status::unimplemented("unused"))
            }
            async fn stop_profile(&self) -> Result<AdminAnswer, Status> {
                Err(Status::unimplemented("unused"))
            }
            async fn model_labels(&self) -> Result<HashMap<String, String>, Status> {
                Ok(HashMap::new())
            }
            async fn server_labels(&self) -> Result<HashMap<String, String>, Status> {
                Ok(HashMap::new())
            }
            async fn subscribe_kv_events(
                &self,
                start_seq: u64,
            ) -> Result<tonic::Streaming<KvEventBatch>, Status> {
                let stream = self.inner.subscribe_kv_events(start_seq).await?;
                // Let the loopback HTTP/2 DataLoss trailers buffer on the
                // stream so both DataLoss and the synchronous primary failure
                // are ready on the very first poll of `tokio::select!`.
                tokio::time::sleep(Duration::from_millis(25)).await;
                Ok(stream)
            }
            async fn subscribe_load_records(&self) -> Result<LoadRecordStream, Status> {
                Err(Status::unimplemented("unused"))
            }
        }

        let load_calls = Arc::new(AtomicUsize::new(0));
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://simultaneous-dataloss-primary-fail:8000")
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Grpc)
                .engine_connection(SimultaneousDataLossEngine {
                    inner: ScriptedEngine::new(Script::Stream(vec![Err(Status::data_loss(
                        "publisher restarted",
                    ))])),
                    load_calls: Arc::clone(&load_calls),
                })
                .build(),
        );
        liveness::on_contact_failed(&worker, "prior outage");

        let sink = Said::default();
        let wake = worker.runtime_state().map(|s| s.contact_wake());
        let sub = WorkerSubscription {
            worker: &worker,
            worker_url: worker.url(),
            model_id: "m",
            role: Role::Index {
                sink: &sink,
                id: 13,
            },
            load_sink: None,
            wake: wake.as_ref(),
        };
        let mut backoff = Backoff::new();
        let (_tx, mut rx) = oneshot::channel::<()>();
        let round = tokio::time::timeout(
            Duration::from_secs(5),
            Rounds::subscription_round(&sub, &mut backoff, &mut rx),
        )
        .await
        .expect("simultaneous DataLoss + failed primary probe test must finish promptly");

        assert!(
            sink.calls()
                .iter()
                .any(|call| call == "resync 13 None data_loss"),
            "simultaneous failed primary probe must not discard DataLoss resync; calls={:?}",
            sink.calls()
        );
        assert!(
            matches!(round, Round::Backoff),
            "confirmed primary failure after DataLoss must back off instead of spinning"
        );
        assert_eq!(load_calls.load(Ordering::Relaxed), 1);
        assert!(worker
            .runtime_state()
            .expect("runtime state")
            .transport_failure_pending());
    }

    /// A KV-specific `Internal` refusal (e.g. failed ZMQ publisher relay) or
    /// `Unimplemented` refusal with an initial inconclusive primary probe must
    /// keep retrying guarded primary confirmation with bounded backoff while an
    /// earlier startup failure/veto remains pending so a recovered `NotReady`
    /// primary is never stranded.
    #[tokio::test]
    async fn kv_refusals_retry_guarded_primary_confirmation_until_recovery() {
        use std::{
            collections::HashMap,
            sync::atomic::{AtomicUsize, Ordering},
        };

        use tonic::Status;

        use crate::{
            connection::engine::{AdminAnswer, HealthAnswer, PrimaryErrorOrigin},
            identity::basic::{ConnectionMode, WorkerType},
            worker::{ProfileOptions, WorkerLoadResponse},
        };

        struct RefusalRecoveryEngine {
            subscribe_status: Status,
            load_calls: Arc<AtomicUsize>,
        }

        #[tonic::async_trait]
        impl EngineConnection for RefusalRecoveryEngine {
            fn carries_admin_calls(&self) -> bool {
                false
            }
            fn is_alive(&self) -> bool {
                true
            }
            fn isolates_kv_events(&self) -> bool {
                true
            }
            fn classify_primary_error(&self, status: &Status) -> PrimaryStatusKind {
                PrimaryStatusKind::from_status(status, PrimaryErrorOrigin::WireStatus)
            }
            async fn health_answer(&self) -> Result<HealthAnswer, Status> {
                Err(Status::unimplemented("unused"))
            }
            async fn get_loads(&self) -> Result<WorkerLoadResponse, Status> {
                let call = self.load_calls.fetch_add(1, Ordering::Relaxed);
                if call == 0 {
                    // First probe inconclusive (untagged Unavailable).
                    return Err(Status::unavailable("transient inconclusive"));
                }
                Ok(WorkerLoadResponse::default())
            }
            async fn flush_cache(&self, _: f32) -> Result<AdminAnswer, Status> {
                Err(Status::unimplemented("unused"))
            }
            async fn start_profile(&self, _: &ProfileOptions) -> Result<AdminAnswer, Status> {
                Err(Status::unimplemented("unused"))
            }
            async fn stop_profile(&self) -> Result<AdminAnswer, Status> {
                Err(Status::unimplemented("unused"))
            }
            async fn model_labels(&self) -> Result<HashMap<String, String>, Status> {
                Ok(HashMap::new())
            }
            async fn server_labels(&self) -> Result<HashMap<String, String>, Status> {
                Ok(HashMap::new())
            }
            async fn subscribe_kv_events(
                &self,
                _: u64,
            ) -> Result<tonic::Streaming<KvEventBatch>, Status> {
                Err(self.subscribe_status.clone())
            }
            async fn subscribe_load_records(&self) -> Result<LoadRecordStream, Status> {
                Err(self.subscribe_status.clone())
            }
        }

        // Case 1: `Internal` refusal (e.g. KV publisher down) probes the
        // primary while the startup veto is pending, backs off on inconclusive,
        // and recovers the worker on the next round.
        let internal_calls = Arc::new(AtomicUsize::new(0));
        let internal_worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://kv-internal-recovery:8000")
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Grpc)
                .engine_connection(RefusalRecoveryEngine {
                    subscribe_status: Status::internal("relay is down"),
                    load_calls: Arc::clone(&internal_calls),
                })
                .build(),
        );
        liveness::on_contact_failed(&internal_worker, "startup handshake");
        internal_worker
            .runtime_state()
            .expect("runtime state")
            .set_stall(Some(StallReason::Unreachable));
        let sink = Said::default();
        let wake = internal_worker.runtime_state().map(|s| s.contact_wake());
        let sub = WorkerSubscription {
            worker: &internal_worker,
            worker_url: internal_worker.url(),
            model_id: "m",
            role: Role::Index {
                sink: &sink,
                id: 15,
            },
            load_sink: None,
            wake: wake.as_ref(),
        };
        let mut backoff = Backoff::new();
        let (_tx, mut rx) = oneshot::channel::<()>();

        let r1 = Rounds::subscription_round(&sub, &mut backoff, &mut rx).await;
        assert!(matches!(r1, Round::Backoff));
        assert_eq!(internal_calls.load(Ordering::Relaxed), 1);
        assert_eq!(
            internal_worker.stall_reason(),
            Some(StallReason::Unreachable)
        );

        let r2 = Rounds::subscription_round(&sub, &mut backoff, &mut rx).await;
        assert!(matches!(r2, Round::BackoffQuiet));
        assert_eq!(internal_calls.load(Ordering::Relaxed), 2);
        assert_eq!(internal_worker.stall_reason(), None);
        assert!(!internal_worker
            .runtime_state()
            .expect("runtime state")
            .transport_failure_pending());

        // Once recovered, subsequent `Internal` refusals stop probing primary.
        let r3 = Rounds::subscription_round(&sub, &mut backoff, &mut rx).await;
        assert!(matches!(r3, Round::Backoff));
        assert_eq!(internal_calls.load(Ordering::Relaxed), 2);

        // Case 2: `Unimplemented` retires the unsupported feed from the sink
        // immediately before retrying guarded confirmation with bounded backoff
        // until the primary recovers.
        let unimpl_calls = Arc::new(AtomicUsize::new(0));
        let unimpl_worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://kv-unimpl-recovery:8000")
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Grpc)
                .engine_connection(RefusalRecoveryEngine {
                    subscribe_status: Status::unimplemented("KV events disabled"),
                    load_calls: Arc::clone(&unimpl_calls),
                })
                .build(),
        );
        liveness::on_contact_failed(&unimpl_worker, "startup handshake");
        unimpl_worker
            .runtime_state()
            .expect("runtime state")
            .set_stall(Some(StallReason::Unreachable));
        let unimpl_sink = Arc::new(Said::default());
        let (_tx2, rx2) = oneshot::channel::<()>();
        tokio::time::timeout(
            Duration::from_secs(5),
            Rounds::subscription_loop(
                Arc::clone(&unimpl_worker),
                unimpl_worker.url().to_string(),
                Some((Arc::clone(&unimpl_sink), 16)),
                "m".to_string(),
                rx2,
                None,
            ),
        )
        .await
        .expect("Unimplemented retry recovery test must finish promptly");
        assert!(unimpl_sink.calls().iter().any(|c| c == "removed 16"));
        assert_eq!(unimpl_calls.load(Ordering::Relaxed), 2);
        assert_eq!(unimpl_worker.stall_reason(), None);
        assert!(!unimpl_worker
            .runtime_state()
            .expect("runtime state")
            .transport_failure_pending());
    }

    /// When `prepare_kv_events_channel` fails while an earlier primary failure
    /// or `Unreachable` veto is still pending, its confirmation probe must run
    /// through `PrimaryConfirmer::finish_one_bounded_probe` so a delayed
    /// primary failure cannot overwrite newer concurrent contact.
    #[tokio::test]
    async fn prepare_channel_failure_guards_probe_against_concurrent_contact() {
        use std::{
            collections::HashMap,
            sync::atomic::{AtomicUsize, Ordering},
        };

        use tonic::Status;

        use crate::{
            connection::engine::{
                AdminAnswer, HealthAnswer, PrimaryErrorOrigin, ENGINE_UNAVAILABLE_METADATA_KEY,
            },
            identity::basic::{ConnectionMode, WorkerType},
            worker::{ProfileOptions, WorkerLoadResponse},
        };

        struct PrepareFailRaceEngine {
            probe_started: Arc<tokio::sync::Notify>,
            release_failure: Arc<tokio::sync::Notify>,
            load_calls: Arc<AtomicUsize>,
        }

        #[tonic::async_trait]
        impl EngineConnection for PrepareFailRaceEngine {
            fn carries_admin_calls(&self) -> bool {
                false
            }
            fn is_alive(&self) -> bool {
                true
            }
            fn isolates_kv_events(&self) -> bool {
                true
            }
            fn classify_primary_error(&self, status: &Status) -> PrimaryStatusKind {
                PrimaryStatusKind::from_status(status, PrimaryErrorOrigin::WireStatus)
            }
            async fn prepare_kv_events_channel(&self) -> Result<(), Status> {
                Err(Status::unavailable("sibling channel dial refused"))
            }
            async fn health_answer(&self) -> Result<HealthAnswer, Status> {
                Err(Status::unimplemented("unused"))
            }
            async fn get_loads(&self) -> Result<WorkerLoadResponse, Status> {
                self.load_calls.fetch_add(1, Ordering::Relaxed);
                self.probe_started.notify_one();
                self.release_failure.notified().await;
                let mut status = Status::unavailable("delayed primary failure");
                status.metadata_mut().insert(
                    ENGINE_UNAVAILABLE_METADATA_KEY,
                    tonic::metadata::MetadataValue::from_static("1"),
                );
                Err(status)
            }
            async fn flush_cache(&self, _: f32) -> Result<AdminAnswer, Status> {
                Err(Status::unimplemented("unused"))
            }
            async fn start_profile(&self, _: &ProfileOptions) -> Result<AdminAnswer, Status> {
                Err(Status::unimplemented("unused"))
            }
            async fn stop_profile(&self) -> Result<AdminAnswer, Status> {
                Err(Status::unimplemented("unused"))
            }
            async fn model_labels(&self) -> Result<HashMap<String, String>, Status> {
                Ok(HashMap::new())
            }
            async fn server_labels(&self) -> Result<HashMap<String, String>, Status> {
                Ok(HashMap::new())
            }
            async fn subscribe_kv_events(
                &self,
                _: u64,
            ) -> Result<tonic::Streaming<KvEventBatch>, Status> {
                Err(Status::unimplemented("unused"))
            }
            async fn subscribe_load_records(&self) -> Result<LoadRecordStream, Status> {
                Err(Status::unimplemented("unused"))
            }
        }

        let probe_started = Arc::new(tokio::sync::Notify::new());
        let release_failure = Arc::new(tokio::sync::Notify::new());
        let load_calls = Arc::new(AtomicUsize::new(0));
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://prepare-fail-contact-race:8000")
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Grpc)
                .engine_connection(PrepareFailRaceEngine {
                    probe_started: Arc::clone(&probe_started),
                    release_failure: Arc::clone(&release_failure),
                    load_calls: Arc::clone(&load_calls),
                })
                .build(),
        );
        liveness::on_contact_failed(&worker, "prior outage");
        worker
            .runtime_state()
            .expect("runtime state")
            .set_stall(Some(StallReason::Unreachable));

        let wake = worker.runtime_state().map(|s| s.contact_wake());
        let sub = WorkerSubscription {
            worker: &worker,
            worker_url: worker.url(),
            model_id: "m",
            role: Role::<Said>::Loads,
            load_sink: None,
            wake: wake.as_ref(),
        };
        let mut backoff = Backoff::new();
        let (_tx, mut rx) = oneshot::channel::<()>();
        let round_fut = Rounds::subscription_round(&sub, &mut backoff, &mut rx);
        tokio::pin!(round_fut);

        let started_wait = Arc::clone(&probe_started);
        tokio::select! {
            biased;
            _ = &mut round_fut => panic!("round returned before prepare_kv_events_channel probe started"),
            () = started_wait.notified() => {}
        }
        assert!(
            tokio::time::timeout(Duration::from_millis(20), &mut round_fut)
                .await
                .is_err(),
            "round must stay pending waiting on the guarded connect probe before contact arrives"
        );
        assert!(
            Rounds::has_pending_primary_failure(&worker),
            "pending failure must still be armed before concurrent contact is injected"
        );

        liveness::on_contact(&worker);
        release_failure.notify_one();
        let round = tokio::time::timeout(Duration::from_secs(5), &mut round_fut)
            .await
            .expect("prepare_kv_events_channel contact race test must finish promptly");

        assert!(matches!(round, Round::BackoffQuiet));
        assert_eq!(load_calls.load(Ordering::Relaxed), 1);
        assert_eq!(worker.stall_reason(), None);
        assert!(!worker
            .runtime_state()
            .expect("runtime state")
            .transport_failure_pending());
    }

    /// A `DataLoss` queued behind more than 16 ready buffered batches when
    /// primary confirmation fails must still invalidate the worker KV index.
    #[tokio::test]
    async fn simultaneous_data_loss_behind_buffered_batches_preserves_resync() {
        use std::collections::HashMap;

        use tonic::Status;

        use crate::{
            connection::engine::{
                AdminAnswer, HealthAnswer, PrimaryErrorOrigin, ENGINE_UNAVAILABLE_METADATA_KEY,
            },
            identity::basic::{ConnectionMode, WorkerType},
            worker::{ProfileOptions, WorkerLoadResponse},
        };

        struct BufferedDataLossEngine {
            inner: ScriptedEngine,
        }

        #[tonic::async_trait]
        impl EngineConnection for BufferedDataLossEngine {
            fn carries_admin_calls(&self) -> bool {
                false
            }
            fn is_alive(&self) -> bool {
                true
            }
            fn isolates_kv_events(&self) -> bool {
                true
            }
            fn classify_primary_error(&self, status: &Status) -> PrimaryStatusKind {
                PrimaryStatusKind::from_status(status, PrimaryErrorOrigin::WireStatus)
            }
            async fn health_answer(&self) -> Result<HealthAnswer, Status> {
                Err(Status::unimplemented("unused"))
            }
            async fn get_loads(&self) -> Result<WorkerLoadResponse, Status> {
                let mut status = Status::unavailable("primary engine down");
                status.metadata_mut().insert(
                    ENGINE_UNAVAILABLE_METADATA_KEY,
                    tonic::metadata::MetadataValue::from_static("1"),
                );
                Err(status)
            }
            async fn flush_cache(&self, _: f32) -> Result<AdminAnswer, Status> {
                Err(Status::unimplemented("unused"))
            }
            async fn start_profile(&self, _: &ProfileOptions) -> Result<AdminAnswer, Status> {
                Err(Status::unimplemented("unused"))
            }
            async fn stop_profile(&self) -> Result<AdminAnswer, Status> {
                Err(Status::unimplemented("unused"))
            }
            async fn model_labels(&self) -> Result<HashMap<String, String>, Status> {
                Ok(HashMap::new())
            }
            async fn server_labels(&self) -> Result<HashMap<String, String>, Status> {
                Ok(HashMap::new())
            }
            async fn subscribe_kv_events(
                &self,
                start_seq: u64,
            ) -> Result<tonic::Streaming<KvEventBatch>, Status> {
                let stream = self.inner.subscribe_kv_events(start_seq).await?;
                tokio::time::sleep(Duration::from_millis(25)).await;
                Ok(stream)
            }
            async fn subscribe_load_records(&self) -> Result<LoadRecordStream, Status> {
                Err(Status::unimplemented("unused"))
            }
        }

        let run_case = |url: &'static str, id: u8, batch_count: u64, trailing_data_loss: bool| async move {
            let mut items: Vec<Result<KvEventBatch, Status>> = (1..=batch_count)
                .map(|seq| {
                    Ok(KvEventBatch {
                        sequence_number: seq,
                        ..Default::default()
                    })
                })
                .collect();
            if trailing_data_loss {
                items.push(Err(Status::data_loss("publisher restarted behind burst")));
            }
            let worker: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new(url)
                    .worker_type(WorkerType::Regular)
                    .connection_mode(ConnectionMode::Grpc)
                    .engine_connection(BufferedDataLossEngine {
                        inner: ScriptedEngine::new(Script::Stream(items)),
                    })
                    .build(),
            );
            liveness::on_contact_failed(&worker, "prior outage");

            let sink = Said::default();
            let wake = worker.runtime_state().map(|s| s.contact_wake());
            let sub = WorkerSubscription {
                worker: &worker,
                worker_url: worker.url(),
                model_id: "m",
                role: Role::Index { sink: &sink, id },
                load_sink: None,
                wake: wake.as_ref(),
            };
            let mut backoff = Backoff::new();
            let (_tx, mut rx) = oneshot::channel::<()>();
            let round = tokio::time::timeout(
                Duration::from_secs(5),
                Rounds::subscription_round(&sub, &mut backoff, &mut rx),
            )
            .await
            .expect("buffered DataLoss boundary test must finish promptly");
            assert!(matches!(round, Round::Backoff));
            sink.calls()
        };

        // Case 1: 64 ready batches + trailing DataLoss -> exact `data_loss`.
        let calls_64_loss = run_case("grpc://buffered-dataloss-64-loss:8000", 17, 64, true).await;
        assert!(
            calls_64_loss
                .iter()
                .any(|call| call == "resync 17 None data_loss"),
            "DataLoss behind 64 buffered batches must emit data_loss; calls={calls_64_loss:?}"
        );

        // Case 2: 64 ready batches + clean EOF -> no spurious resync.
        let calls_64_eof = run_case("grpc://buffered-dataloss-64-eof:8000", 18, 64, false).await;
        assert!(
            !calls_64_eof.iter().any(|call| call.starts_with("resync ")),
            "64 buffered batches followed by EOF must not trigger scan-limit resync; calls={calls_64_eof:?}"
        );

        // Case 3: 65 ready batches (>64 scan limit) -> conservative `stream_aborted`
        // (distinct from server `data_loss`).
        let calls_65_overflow =
            run_case("grpc://buffered-dataloss-65-overflow:8000", 19, 65, true).await;
        assert!(
            calls_65_overflow
                .iter()
                .any(|call| call == "resync 19 None stream_aborted"),
            ">64 buffered batches must emit stream_aborted instead of data_loss; calls={calls_65_overflow:?}"
        );
        assert!(
            !calls_65_overflow.iter().any(|call| call.contains("data_loss")),
            "scan-limit overflow must not be mislabeled as server data_loss; calls={calls_65_overflow:?}"
        );
    }

    /// After `Unimplemented`, primary confirmation must run concurrently with
    /// blocking sink removal (so a slow cleanup queue cannot delay recovery
    /// past the stall threshold) and reuse the already-acquired isolated
    /// connection without issuing a second `worker.engine_connection()` lookup.
    #[tokio::test]
    async fn isolated_unimplemented_confirms_primary_concurrently_with_slow_sink_removal_without_second_client_lookup(
    ) {
        use std::{
            any::Any,
            collections::HashMap,
            sync::{
                atomic::{AtomicUsize, Ordering},
                mpsc, Mutex,
            },
        };

        use tonic::Status;

        use crate::{
            connection::engine::{AdminAnswer, HealthAnswer, PrimaryErrorOrigin},
            health::{circuit_breaker::CircuitState, resilience::ResolvedResilience},
            identity::{
                basic::{BasicWorker, ConnectionMode, WorkerType},
                error::{WorkerError, WorkerResult},
                metadata::WorkerMetadata,
            },
            worker::{ProfileOptions, WorkerLoadResponse, WorkerStatus},
        };

        struct UnsupportedFastPrimaryEngine {
            load_calls: Arc<AtomicUsize>,
        }

        #[tonic::async_trait]
        impl EngineConnection for UnsupportedFastPrimaryEngine {
            fn carries_admin_calls(&self) -> bool {
                false
            }
            fn is_alive(&self) -> bool {
                true
            }
            fn isolates_kv_events(&self) -> bool {
                true
            }
            fn classify_primary_error(&self, status: &Status) -> PrimaryStatusKind {
                PrimaryStatusKind::from_status(status, PrimaryErrorOrigin::WireStatus)
            }
            async fn health_answer(&self) -> Result<HealthAnswer, Status> {
                Err(Status::unimplemented("unused"))
            }
            async fn get_loads(&self) -> Result<WorkerLoadResponse, Status> {
                self.load_calls.fetch_add(1, Ordering::Relaxed);
                Ok(WorkerLoadResponse::default())
            }
            async fn flush_cache(&self, _: f32) -> Result<AdminAnswer, Status> {
                Err(Status::unimplemented("unused"))
            }
            async fn start_profile(&self, _: &ProfileOptions) -> Result<AdminAnswer, Status> {
                Err(Status::unimplemented("unused"))
            }
            async fn stop_profile(&self) -> Result<AdminAnswer, Status> {
                Err(Status::unimplemented("unused"))
            }
            async fn model_labels(&self) -> Result<HashMap<String, String>, Status> {
                Ok(HashMap::new())
            }
            async fn server_labels(&self) -> Result<HashMap<String, String>, Status> {
                Ok(HashMap::new())
            }
            async fn subscribe_kv_events(
                &self,
                _: u64,
            ) -> Result<tonic::Streaming<KvEventBatch>, Status> {
                Err(Status::unimplemented("KV events disabled"))
            }
            async fn subscribe_load_records(&self) -> Result<LoadRecordStream, Status> {
                Err(Status::unimplemented("unused"))
            }
        }

        #[derive(Debug)]
        struct OneShotLookupWorker {
            inner: BasicWorker,
            lookups: Arc<AtomicUsize>,
        }

        #[tonic::async_trait]
        impl Worker for OneShotLookupWorker {
            fn as_any(&self) -> &dyn Any {
                self.inner.as_any()
            }
            fn url(&self) -> &str {
                self.inner.url()
            }
            fn api_key(&self) -> Option<&String> {
                self.inner.api_key()
            }
            fn worker_type(&self) -> &WorkerType {
                self.inner.worker_type()
            }
            fn connection_mode(&self) -> &ConnectionMode {
                self.inner.connection_mode()
            }
            fn status(&self) -> WorkerStatus {
                self.inner.status()
            }
            fn set_status(&self, status: WorkerStatus) {
                self.inner.set_status(status);
            }
            fn runtime_state(&self) -> Option<Arc<WorkerRuntime>> {
                self.inner.runtime_state()
            }
            fn load(&self) -> usize {
                self.inner.load()
            }
            fn increment_load(&self) {
                self.inner.increment_load();
            }
            fn decrement_load(&self) {
                self.inner.decrement_load();
            }
            fn routing_key_load(&self) -> usize {
                self.inner.routing_key_load()
            }
            fn routing_key_inflight(&self, routing_key: &str) -> usize {
                self.inner.routing_key_inflight(routing_key)
            }
            fn increment_routing_key_load(&self, routing_key: &str) {
                self.inner.increment_routing_key_load(routing_key);
            }
            fn decrement_routing_key_load(&self, routing_key: &str) {
                self.inner.decrement_routing_key_load(routing_key);
            }
            fn processed_requests(&self) -> usize {
                self.inner.processed_requests()
            }
            fn increment_processed(&self) {
                self.inner.increment_processed();
            }
            fn metadata(&self) -> &WorkerMetadata {
                self.inner.metadata()
            }
            fn circuit_breaker_state(&self) -> CircuitState {
                self.inner.circuit_breaker_state()
            }
            fn circuit_breaker_can_execute(&self) -> bool {
                self.inner.circuit_breaker_can_execute()
            }
            fn record_circuit_breaker_outcome(&self, success: bool) {
                self.inner.record_circuit_breaker_outcome(success);
            }
            fn resilience(&self) -> &ResolvedResilience {
                self.inner.resilience()
            }
            fn http_client(&self) -> Arc<reqwest::Client> {
                self.inner.http_client()
            }
            fn http_client_handle_if_initialized(&self) -> Option<Arc<reqwest::Client>> {
                self.inner.http_client_handle_if_initialized()
            }
            async fn check_health_async(&self) -> WorkerResult<()> {
                self.inner.check_health_async().await
            }
            async fn engine_connection(&self) -> WorkerResult<Option<Arc<dyn EngineConnection>>> {
                if self.lookups.fetch_add(1, Ordering::SeqCst) > 0 {
                    return Err(WorkerError::ConnectionFailed {
                        url: self.inner.url().to_owned(),
                        reason: "transient policy change on second lookup".to_owned(),
                    });
                }
                self.inner.engine_connection().await
            }
        }

        struct BlockingRemovedSink {
            removed_entered: Arc<tokio::sync::Notify>,
            release_rx: Mutex<Option<mpsc::Receiver<()>>>,
            removed_count: Arc<AtomicUsize>,
        }

        impl KvEventSink for BlockingRemovedSink {
            type Batch = KvEventBatch;
            type Id = u8;

            fn admit(&self, _: u8, _: u16, _: BatchFacts, _: &KvEventBatch) -> BatchOutcome {
                BatchOutcome::Applied
            }
            fn reconnected(&self, _: u8) {}
            fn resync(&self, _: u8, _: Option<u16>, _: ResyncReason) {}
            fn cursor(&self, _: u8, _: u16) -> Option<KvCursor> {
                None
            }
            fn removed(&self, _: u8) {
                self.removed_entered.notify_one();
                if let Some(rx) = self.release_rx.lock().expect("lock").take() {
                    let _ = rx.recv();
                }
                self.removed_count.fetch_add(1, Ordering::SeqCst);
            }
            fn block_size(&self, _: &str) -> Option<u32> {
                None
            }
            fn set_block_size(&self, _: &str, _: u32) {}
        }

        let load_calls = Arc::new(AtomicUsize::new(0));
        let lookups = Arc::new(AtomicUsize::new(0));
        let basic = BasicWorkerBuilder::new("grpc://concurrent-remove-unimplemented:8000")
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .engine_connection(UnsupportedFastPrimaryEngine {
                load_calls: Arc::clone(&load_calls),
            })
            .build();
        let worker: Arc<dyn Worker> = Arc::new(OneShotLookupWorker {
            inner: basic,
            lookups: Arc::clone(&lookups),
        });
        liveness::on_contact_failed(&worker, "prior startup outage");
        assert!(Rounds::has_pending_primary_failure(&worker));

        let removed_entered = Arc::new(tokio::sync::Notify::new());
        let removed_count = Arc::new(AtomicUsize::new(0));
        let (release_tx, release_rx) = mpsc::channel::<()>();
        let sink = Arc::new(BlockingRemovedSink {
            removed_entered: Arc::clone(&removed_entered),
            release_rx: Mutex::new(Some(release_rx)),
            removed_count: Arc::clone(&removed_count),
        });

        let (_shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
        let loop_fut = Rounds::subscription_loop(
            Arc::clone(&worker),
            worker.url().to_string(),
            Some((Arc::clone(&sink), 42)),
            "m".to_string(),
            shutdown_rx,
            None,
        );
        tokio::pin!(loop_fut);

        // Wait for blocking sink removal to start, then verify primary recovery
        // already completes while `sink.removed` is still blocked and without
        // issuing a second `engine_connection()` lookup.
        tokio::select! {
            biased;
            () = &mut loop_fut => panic!("subscription_loop exited before sink.removed was released"),
            () = removed_entered.notified() => {}
        }

        let deadline = Instant::now() + Duration::from_secs(2);
        while Rounds::has_pending_primary_failure(&worker) {
            assert!(
                Instant::now() < deadline,
                "primary confirmation must complete concurrently without waiting on blocked sink.removed"
            );
            tokio::select! {
                biased;
                () = &mut loop_fut => panic!("subscription_loop exited while sink.removed was still blocked"),
                () = tokio::time::sleep(Duration::from_millis(5)) => {}
            }
        }
        assert_eq!(
            removed_count.load(Ordering::SeqCst),
            0,
            "sink.removed must still be blocked when primary recovery completes"
        );
        assert_eq!(
            load_calls.load(Ordering::Relaxed),
            1,
            "primary confirmation must have succeeded using the retained connection"
        );
        assert_eq!(
            lookups.load(Ordering::SeqCst),
            1,
            "subscription_loop must not re-lookup worker.engine_connection() after Unimplemented"
        );

        let _ = release_tx.send(());
        tokio::time::timeout(Duration::from_secs(5), &mut loop_fut)
            .await
            .expect("subscription_loop must finish promptly once sink.removed unblocks");
        assert_eq!(removed_count.load(Ordering::SeqCst), 1);
    }
}
