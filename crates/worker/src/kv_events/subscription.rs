//! The subscription task of one worker: connect, read the stream, reconnect with backoff, hand on
//! pushed load records, and tell the sink what the stream brought and that the worker left.

use std::{
    sync::{Arc, Weak},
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
    worker::ConnectionMode,
};

/// What a worker's stream is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SubscriptionKind {
    Events,
    /// A servicer that predates `loads_only` streams its events too; they are dropped.
    Loads,
}

/// A worker's place in a sink, as a host hands it to the worker's task: the sink, and the worker's
/// id in it.
pub type KvEventFeed<S> = (Arc<S>, <S as KvEventSink>::Id);

/// Held weakly: the caller keeps the sink alive for as long as records should reach it, and a
/// record that finds the sink gone is dropped uncounted.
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

    /// A sink that forwards records to a monitor must forward this too, to clear prior width
    /// attestations when the load stream connects; one that drops them does nothing.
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

const INITIAL_RECONNECT_DELAY_MS: u64 = 100;

async fn woken(wake: Option<&Arc<tokio::sync::Notify>>) {
    match wake {
        Some(notify) => notify.notified().await,
        None => std::future::pending().await,
    }
}

/// `notify_one` keeps one contact until it is awaited; draining it means only a contact after this
/// point ends a wait.
fn drain_contact(wake: Option<&Arc<tokio::sync::Notify>>) {
    if let Some(notify) = wake {
        let mut notified = std::pin::pin!(notify.notified());
        let _ = notified.as_mut().enable();
    }
}

/// A port that accepts but does not serve yet (an engine still starting) hangs the call.
const SUBSCRIBE_DEADLINE: Duration = Duration::from_secs(2);

const KV_HDR: &str = "x-smg-kv-channel";
const KV_FAILOVER: &str = "failover";
const KV_RETIRED: &str = "retired";

type ProbeFuture = std::pin::Pin<Box<dyn std::future::Future<Output = Result<bool, ()>> + Send>>;
type Probe<'a> = (Arc<dyn EngineConnection>, &'a mut Backoff);

/// Locally set by `smg-grpc-client` (stripped from wire headers/trailers) to signal sibling
/// failover or primary probe retirement.
fn kv_tag(e: &tonic::Status, tag: &str) -> bool {
    matches!(e.metadata().get(KV_HDR), Some(v) if v == tag)
}

fn reached<T, E>(r: &Result<Result<T, tonic::Status>, E>) -> bool {
    let Ok(Err(e)) = r else { return r.is_ok() };
    !liveness::is_connection_code(e.code()) && std::error::Error::source(e).is_none()
}

async fn run_primary_probe(client: Arc<dyn EngineConnection>) -> Result<bool, ()> {
    for n in 0..2 {
        match &tokio::time::timeout(Duration::from_secs(5), client.model_labels()).await {
            Ok(Err(e)) if kv_tag(e, KV_RETIRED) && n == 0 => continue,
            Ok(Err(e)) if kv_tag(e, KV_RETIRED) => return Err(()),
            r => return Ok(reached(r)),
        }
    }
    Ok(false)
}

impl<S: KvEventSink> WorkerSubscription<'_, S> {
    async fn probe_primary(&self, ctx: Option<Probe<'_>>, stale: Duration) {
        use crate::identity::endpoint::Host::Ip;
        let ip = Endpoint::parse(self.worker.base_url()).is_ok_and(|e| matches!(e.host(), Ip(_)));
        let on = *self.worker.connection_mode() == ConnectionMode::Grpc && ip && !stale.is_zero();
        let Some((c, b)) = ctx.filter(|_| on) else {
            return std::future::pending().await;
        };
        let idle = (stale / 2).clamp(Duration::from_millis(20), Duration::from_secs(8));
        loop {
            let outcome = match b.in_flight_probe.as_mut() {
                Some(fut) => fut.await,
                None => {
                    let at = *b
                        .next_probe
                        .get_or_insert_with(|| tokio::time::Instant::now() + idle);
                    tokio::time::sleep_until(at).await;
                    let rt = self.worker.runtime_state();
                    let t = rt.map_or(Duration::MAX, |s| s.last_token_age());
                    if t < idle {
                        b.next_probe = Some(tokio::time::Instant::now() + (idle - t));
                        continue;
                    }
                    let f = Box::pin(run_primary_probe(Arc::clone(&c)));
                    b.in_flight_probe.insert(f).await
                }
            };
            b.in_flight_probe = None;
            let Ok(hit) = outcome else {
                return b.next_probe = None;
            };
            if hit {
                self.roster
                    .load()
                    .all()
                    .iter()
                    .for_each(liveness::on_contact);
            }
            b.next_probe = Some(tokio::time::Instant::now() + idle);
        }
    }
}

/// A call still unanswered this long after a contact with the worker is abandoned and retried; a
/// live server answers in milliseconds.
const SUBSCRIBE_RETRY_GRACE: Duration = Duration::from_millis(500);

/// The least a reconnect waits, contact or not: a server that keeps closing
/// the stream of a worker that is otherwise talking must not be hammered.
const RECONNECT_FLOOR: Duration = Duration::from_millis(INITIAL_RECONNECT_DELAY_MS);

/// Kept short: until the stream is back, the blocks a restarted worker stores are invisible to the
/// sink, since the servicers resume after the cursor and never resend them.
const MAX_RECONNECT_DELAY_MS: u64 = 5_000;

/// A sink's removal of a worker can be CPU-bound; it runs off Tokio workers, with this many at once
/// during fleet-wide drains.
pub const MAX_CONCURRENT_SINK_REMOVALS: usize = 4;
pub static SINK_REMOVAL_PERMITS: Semaphore = Semaphore::const_new(MAX_CONCURRENT_SINK_REMOVALS);

enum StreamResult {
    Ended,
    Error(tonic::Status),
    GapDetected { expected: u64, received: u64 },
    MalformedSnapshot(SnapshotMismatch),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SnapshotProgress {
    count: u32,
    next_index: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SnapshotMismatch {
    expected: Option<SnapshotProgress>,
    index: u32,
    count: u32,
}

fn error_class(code: tonic::Code) -> &'static str {
    KV_STREAM_ERRORS[kv_stream_error_slot(code)]
}

enum Round {
    Again,
    Failover,
    Backoff,
    Shutdown,
    Unsupported,
    RelayFailed,
}

enum Subscribed {
    Stream(LoadRecordStream),
    Refused(tonic::Status),
    Contacted,
    Shutdown,
}

enum Drained {
    Ended { result: StreamResult, applied: bool },
    Shutdown,
}

/// The reconnect backoff: the delay the next wait sleeps, doubled after each
/// wait up to the cap, and back at the initial delay once a stream delivered
/// a batch or the worker asked for a fresh start.
pub(super) struct Backoff {
    delay_ms: u64,
    next_probe: Option<tokio::time::Instant>,
    in_flight_probe: Option<ProbeFuture>,
}

impl Backoff {
    pub(super) const fn new() -> Self {
        Self {
            delay_ms: INITIAL_RECONNECT_DELAY_MS,
            next_probe: None,
            in_flight_probe: None,
        }
    }

    fn clear_probe(&mut self) {
        (self.next_probe, self.in_flight_probe) = (None, None);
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

    /// Rank 0's last applied sequence as the sink holds it (the servicers replay rank 0's
    /// publisher); 0 where the sink has no cursor or the stream feeds no sink.
    fn resume_sequence(self) -> u64 {
        match self {
            Self::Index { sink, id } => sink.cursor(id, 0).map_or(0, |cursor| cursor.applied),
            Self::Loads => 0,
        }
    }
}

struct WorkerSubscription<'a, S: KvEventSink> {
    worker: &'a Arc<dyn Worker>,
    worker_url: &'a str,
    roster: Arc<ArcSwap<EngineRoster>>,
    role: Role<'a, S>,
    model_id: &'a str,
    load_sink: Option<&'a Weak<dyn PushedLoadSink>>,
    wake: Option<&'a Arc<tokio::sync::Notify>>,
    avail: &'a parking_lot::Mutex<()>,
}

/// Returns `true` when the worker left; a contact ends the sleep early, but never before
/// `RECONNECT_FLOOR`, and only one made after the sleep began.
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

/// The shutdown arm is required: without it a call that never answers, retried at every contact,
/// would keep the task alive past the worker's removal.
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

pub(super) struct Rounds;

impl Rounds {
    pub(super) async fn run_sink_removal(
        worker_url: &str,
        f: impl FnOnce() -> usize + Send + 'static,
    ) -> usize {
        let Ok(permit) = SINK_REMOVAL_PERMITS.acquire().await else {
            error!(
                worker_url = %Endpoint::redacted_str(worker_url),
                "Index cleanup semaphore closed"
            );
            return 1;
        };
        let result = tokio::task::spawn_blocking(move || {
            let _permit = permit;
            f()
        })
        .await;

        match result {
            Ok(released) => released,
            Err(error) => {
                error!(
                    worker_url = %Endpoint::redacted_str(worker_url),
                    %error,
                    "Index worker cleanup task failed"
                );
                // Unknown after a panic: wake one waiter as before, not none.
                1
            }
        }
    }

    /// Main subscription loop for a single worker.
    ///
    /// With a `feed` (an events subscription: the sink and its id for the
    /// worker) it says to the sink what the stream brings and, on exit, that
    /// the worker left; without one it streams the worker's load records
    /// alone. Returns `true` when a failed-relay fallback disconnected and the
    /// caller should reopen events. A panic inside a round is an exit too: the
    /// sink hears that the worker left before the panic unwinds, and `freed`
    /// runs once the sink has heard it, ahead of any loads fallback.
    #[expect(
        clippy::too_many_arguments,
        reason = "subscription loop takes carrier, roster, feed, shutdown, load sink, backoff, freed, and availability"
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
        freed: impl FnOnce(usize),
        avail: &parking_lot::Mutex<()>,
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
        let wake = worker.runtime_state().map(|state| state.contact_wake());
        let subscription = WorkerSubscription {
            worker: &worker,
            worker_url: &worker_url,
            roster: Arc::clone(&roster),
            role,
            model_id: &model_id,
            load_sink: load_sink.as_ref(),
            wake: wake.as_ref(),
            avail,
        };

        // A panic inside a round is held until the sink has heard that the worker left, so its
        // blocks do not stay in the sink behind a dead task.
        let ended = std::panic::AssertUnwindSafe(Self::rounds_to_end(
            &subscription,
            shutdown_rx,
            backoff,
            true,
        ))
        .catch_unwind()
        .await;
        let events = feed.is_some();
        if events && matches!(ended, Ok(Round::Unsupported | Round::RelayFailed)) {
            Self::set_unavailable(&worker_url, &roster, avail, true);
        }
        if let Some((sink, id)) = feed {
            let released =
                Self::run_sink_removal(&worker_url, move || sink.removed_count(id)).await;
            freed(released);
        }
        let end = match ended {
            Ok(end) => end,
            Err(panic) => std::panic::resume_unwind(panic),
        };
        if !events {
            if matches!(end, Round::Unsupported) {
                liveness::retire_stream_stalls(roster.load().all());
            }
            return false;
        }
        let retry_loads = match end {
            Round::Unsupported => true,
            Round::RelayFailed => false,
            _ => return false,
        };
        if load_sink.is_some() {
            let loads = WorkerSubscription::<S> {
                worker: &worker,
                worker_url: &worker_url,
                roster,
                role: Role::Loads,
                model_id: &model_id,
                load_sink: load_sink.as_ref(),
                wake: wake.as_ref(),
                avail,
            };
            if retry_loads {
                backoff.reset();
            }
            let end = Self::rounds_to_end(&loads, shutdown_rx, backoff, retry_loads).await;
            if matches!(end, Round::Unsupported) {
                liveness::retire_stream_stalls(loads.roster.load().all());
            }
            return matches!(end, Round::Backoff);
        }
        if !retry_loads && !sleep_or_shutdown(backoff.delay(), None, shutdown_rx).await {
            drain_contact(wake.as_ref());
            backoff.grow();
            return true;
        }
        if retry_loads {
            liveness::retire_stream_stalls(roster.load().all());
        }
        false
    }

    fn set_unavailable(
        worker_url: &str,
        roster: &Arc<ArcSwap<EngineRoster>>,
        avail: &parking_lot::Mutex<()>,
        unavailable: bool,
    ) {
        let val = f64::from(u8::from(unavailable));
        let _guard = avail.lock();
        let snap = roster.load();
        for (m, gauge) in snap.members() {
            let hit = match m.runtime_state() {
                Some(s) if s.kv_event_totals().is_some_and(|t| t.events_subscribed) => {
                    s.set_kv_events_unavailable(unavailable);
                    true
                }
                None if m.url() == worker_url => true,
                _ => false,
            };
            if hit {
                if let Some(g) = gauge {
                    g.set(val);
                }
            }
        }
    }

    fn classify_terminal_error<S: KvEventSink>(
        sub: &WorkerSubscription<'_, S>,
        e: &tonic::Status,
    ) -> Option<Round> {
        match e.code() {
            tonic::Code::Unimplemented => {
                match sub.role {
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
                        model_id = sub.model_id,
                        reason = e.message(),
                        "Backend does not serve SubscribeKvEvents load records, \
                         disabling the load stream for this worker"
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
                Round::Failover if retry_backoff => {}
                Round::Failover | Round::Backoff => {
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

    async fn subscription_round<S: KvEventSink<Batch = KvEventBatch>>(
        sub: &WorkerSubscription<'_, S>,
        backoff: &mut Backoff,
        shutdown_rx: &mut oneshot::Receiver<()>,
    ) -> Round {
        let worker_url = sub.worker_url;
        let connected = tokio::select! {
            connected = sub.worker.engine_connection() => connected,
            _ = &mut *shutdown_rx => return Round::Shutdown,
        };
        let backend_client = match connected {
            Ok(Some(client)) => client,
            Ok(None) => {
                // HTTP workers are filtered out on add, so this should be unreachable; retry rather
                // than exit and leave a stale entry in worker_handles.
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
        // Enable the load timeline on every member before opening the stream, so even the first
        // pushed record reconciles against retained history.
        if sub.load_sink.and_then(Weak::upgrade).is_some() {
            for member in sub.roster.load().all() {
                member.enable_load_timeline();
            }
        }
        // The streams are the connection's own calls: one whose wire carries
        // none refuses them as unimplemented, and is read as an engine that
        // serves none.
        let zmq = *sub.worker.connection_mode() == ConnectionMode::Zmq;
        // ZMQ stays rank-pinned; shared gRPC streams name no rank.
        let dp_rank = zmq.then(|| sub.worker.dp_rank()).flatten();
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
                // Neither backoff nor liveness contact resets on connect: a stream that fails on
                // its first message would retry at the initial delay; both wait for a delivered
                // batch or record.
                if let Role::Index { sink, id } = sub.role {
                    Self::set_unavailable(worker_url, &sub.roster, sub.avail, false);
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
                    backoff.clear_probe();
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
                    backoff.clear_probe();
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

        let mut snapshot = None;
        let probe = Some((Arc::clone(&backend_client), &mut *backoff));
        let (result, applied) =
            match Self::drain_stream(sub, stream, &mut snapshot, shutdown_rx, probe).await {
                Drained::Ended { result, applied } => (result, applied),
                Drained::Shutdown => return Round::Shutdown,
            };
        if applied && !matches!(&result, StreamResult::MalformedSnapshot(_)) {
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
                    backoff.clear_probe();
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
                let contact_failed = if kv_tag(&e, KV_FAILOVER) {
                    let w = Duration::from_millis(200);
                    let probe = tokio::time::timeout(w, backend_client.model_labels()).await;
                    if reached(&probe) {
                        info!(
                            worker_url = %Endpoint::redacted_str(worker_url),
                            error = %e,
                            "KV event stream failed on the sibling connection; resubscribing on the primary"
                        );
                        backoff.clear_probe();
                        let roster = sub.roster.load();
                        roster.all().iter().for_each(liveness::on_contact);
                        let conn = liveness::is_connection_code(e.code());
                        return if conn {
                            Round::Failover
                        } else {
                            Round::Backoff
                        };
                    }
                    probe.is_ok()
                } else {
                    liveness::is_connection_code(e.code())
                };
                if contact_failed {
                    backoff.clear_probe();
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
                // No backoff: the rank state asks for a gap replay once, and if the server skips
                // ahead again the gap is settled instead of retried.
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

    async fn drain_stream<S: KvEventSink<Batch = KvEventBatch>>(
        sub: &WorkerSubscription<'_, S>,
        stream: impl futures::Stream<Item = Result<KvEventBatch, tonic::Status>> + Unpin,
        snapshot: &mut Option<SnapshotProgress>,
        shutdown_rx: &mut oneshot::Receiver<()>,
        probe_ctx: Option<Probe<'_>>,
    ) -> Drained {
        let mut applied = false;
        let runtime = sub.worker.runtime_state();
        let on_load =
            |batch: &KvEventBatch, load: &EngineLoad| Self::forward_record(sub, batch, load);
        let probe = sub.probe_primary(probe_ctx, liveness::budgets().stale);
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
                    () = probe => StreamResult::Error(tonic::Status::unavailable("primary probe")),
                    _ = &mut *shutdown_rx => return Drained::Shutdown,
                }
            }
            Role::Loads => {
                let on_batch = |_: &KvEventBatch| applied = true;
                tokio::select! {
                    result = Self::process_records(
                        stream, runtime.as_deref(), sub.worker_url, on_batch, on_load,
                    ) => result,
                    () = probe => StreamResult::Error(tonic::Status::unavailable("primary probe")),
                    _ = &mut *shutdown_rx => return Drained::Shutdown,
                }
            }
        };
        Drained::Ended { result, applied }
    }

    async fn process_records(
        mut stream: impl futures::Stream<Item = Result<KvEventBatch, tonic::Status>> + Unpin,
        runtime: Option<&WorkerRuntime>,
        worker_url: &str,
        mut on_batch: impl FnMut(&KvEventBatch),
        mut on_load: impl FnMut(&KvEventBatch, &EngineLoad),
    ) -> StreamResult {
        use futures::StreamExt;

        // Each read takes one unit of the task's coop budget, so a stream whose batches stand ready
        // gives its thread back.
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

        let mut misfit_rank_said = false;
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

/// `None` for a rank that fits no `u16`, which is no rank of an engine.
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

/// `block_in_place` is used only on a multi-thread runtime, where this loop runs as a spawned task;
/// a single-thread runtime admits in place.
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

/// Returns whether the chunk opened a snapshot, or an error when it does not continue a well-formed
/// snapshot.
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
        connection::engine::{EngineConnector, ZmqLink},
        identity::basic::{ConnectionMode, StallReason},
        test_support::{
            no_health_check, BasicWorkerBuilder, LoadReaders, Script, ScriptedEngine,
            WorkerMonitor, WorkerRegistry,
        },
        worker::{RuntimeType, WorkerType},
    };

    const URL: &str = "grpc://w1:9000";

    fn connected(script: Script) -> (Arc<dyn Worker>, Arc<ScriptedEngine>) {
        let engine = Arc::new(ScriptedEngine::new(script));
        (engine.worker(URL), engine)
    }

    fn first_message_fails() -> Script {
        Script::Stream(vec![Err(Status::out_of_range(
            "the first message is larger than the decode limit",
        ))])
    }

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
                |_| {},
                &parking_lot::Mutex::new(()),
            )
            .await;
        });
        (task, leave)
    }

    #[derive(Default)]
    struct Said {
        calls: Mutex<Vec<String>>,
        applied: u64,
        admit_panics: bool,
        removed_panics: bool,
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
            assert!(!self.removed_panics, "the sink panics inside removed");
        }

        fn block_size(&self, _: &str) -> Option<u32> {
            None
        }

        fn set_block_size(&self, _: &str, _: u32) {}
    }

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
                avail: &parking_lot::Mutex::new(()),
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
                Rounds::drain_stream(&sub, stream, &mut snapshot, &mut shutdown_rx, None),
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
            Ok(record(5, Some(0), false)),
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
            avail: &parking_lot::Mutex::new(()),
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
            Rounds::drain_stream(&sub, stream, &mut snapshot, &mut shutdown_rx, None),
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
                avail: &parking_lot::Mutex::new(()),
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
                Rounds::drain_stream(&sub, stream, &mut snapshot, &mut shutdown_rx, None),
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
        // One thread, so the subscription task's metrics land on this thread's recorder.
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        metrics::with_local_recorder(&recorder, || {
            runtime.block_on(async {
                let (task, leave) = spawned_loop(&worker);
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

    fn said_subscription<'a>(
        worker: &'a Arc<dyn Worker>,
        sink: &'a Said,
        avail: &'a parking_lot::Mutex<()>,
    ) -> WorkerSubscription<'a, Said> {
        WorkerSubscription {
            worker,
            worker_url: worker.url(),
            roster: EngineRoster::single_cell(worker),
            role: Role::Index { sink, id: 7 },
            model_id: "m",
            load_sink: None,
            wake: None,
            avail,
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_round_subscribes_from_the_sinks_cursor() {
        let (worker, engine) = connected(Script::Hang);
        let sink = Said {
            applied: 41,
            ..Said::default()
        };
        let avail = parking_lot::Mutex::new(());
        let sub = said_subscription(&worker, &sink, &avail);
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
                |_| {},
                &parking_lot::Mutex::new(()),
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
        let avail = parking_lot::Mutex::new(());
        let sub = said_subscription(&worker, &sink, &avail);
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
            let avail = parking_lot::Mutex::new(());
            let sub = said_subscription(&worker, &sink, &avail);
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
            let said: Vec<String> = calls
                .into_iter()
                .filter(|call| !call.starts_with("cursor"))
                .collect();
            assert_eq!(said, expected);
        }

        let sink = Arc::new(Said::default());
        let sink_bg = Arc::clone(&sink);
        Rounds::run_sink_removal("grpc://w1:9000", move || sink_bg.removed_count(7)).await;
        assert_eq!(sink.calls(), ["removed 7"]);
    }

    #[tokio::test]
    async fn remove_from_sink_returns_one_when_cleanup_panics() {
        let sink = Arc::new(Said {
            removed_panics: true,
            ..Said::default()
        });
        assert_eq!(
            Rounds::run_sink_removal("grpc://w1:9000", move || sink.removed_count(7)).await,
            1
        );
    }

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
        let avail = parking_lot::Mutex::new(());
        let sub = said_subscription(&worker, &sink, &avail);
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
        let avail = parking_lot::Mutex::new(());
        let sub = said_subscription(&worker, &sink, &avail);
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
        let avail = parking_lot::Mutex::new(());
        let sub = said_subscription(&worker, &sink, &avail);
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
        let avail = parking_lot::Mutex::new(());
        let sub = said_subscription(&worker, &sink, &avail);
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

    #[tracing_test::traced_test]
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_batch_of_a_rank_that_fits_none_is_said_to_no_sink() {
        use metrics_exporter_prometheus::PrometheusBuilder;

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
        let avail = parking_lot::Mutex::new(());
        let sub = said_subscription(&worker, &sink, &avail);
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
        let avail = parking_lot::Mutex::new(());
        let sub = said_subscription(&worker, &sink, &avail);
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

    #[tokio::test]
    async fn the_batches_one_poll_of_a_drain_takes_do_not_grow_with_the_ready_ones() {
        use std::{cell::Cell, future::Future};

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
            avail: &parking_lot::Mutex::new(()),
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
            avail: &parking_lot::Mutex::new(()),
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
            avail: &parking_lot::Mutex::new(()),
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
            avail: &parking_lot::Mutex::new(()),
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
            avail: &parking_lot::Mutex::new(()),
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
            avail: &parking_lot::Mutex::new(()),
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
            avail: &parking_lot::Mutex::new(()),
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
                Rounds::drain_stream(&sub, stream, &mut snapshot, &mut shutdown_rx, None),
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

    #[tokio::test]
    async fn silent_sibling_primary_probe_refreshes_liveness_without_pushing_load() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        use crate::{
            connection::engine::{AdminAnswer, HealthAnswer},
            worker::{ProfileOptions, WorkerLoadResponse},
        };

        #[derive(Debug)]
        struct ProbeEngine {
            probes: AtomicUsize,
            retire: Mutex<bool>,
            probed: tokio::sync::Notify,
        }

        #[async_trait::async_trait]
        impl EngineConnection for ProbeEngine {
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
            async fn model_labels(
                &self,
            ) -> Result<std::collections::HashMap<String, String>, Status> {
                self.probes.fetch_add(1, Ordering::SeqCst);
                self.probed.notify_one();
                if *self.retire.lock().unwrap() {
                    let mut status = Status::unavailable("keep-alive timed out");
                    status.metadata_mut().insert(
                        KV_HDR,
                        tonic::metadata::MetadataValue::from_static(KV_RETIRED),
                    );
                    return Err(status);
                }
                Ok(std::collections::HashMap::new())
            }
            async fn server_labels(
                &self,
            ) -> Result<std::collections::HashMap<String, String>, Status> {
                Err(Status::unimplemented("unused"))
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

        struct CountingLoadSink(Arc<AtomicUsize>);
        impl PushedLoadSink for CountingLoadSink {
            fn stream_connected(&self, _: &Arc<dyn Worker>) {}
            fn push_load(self: Arc<Self>, _: &Arc<dyn Worker>, _: i32, _: &EngineLoad, _: Instant) {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
        }

        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://127.0.0.1:9001")
                .connection_mode(ConnectionMode::Grpc)
                .health_config(no_health_check())
                .build(),
        );
        let state = worker.runtime_state().expect("runtime state");
        state.note_load_record();
        worker.set_stall(Some(StallReason::Unreachable));

        let pushed = Arc::new(AtomicUsize::new(0));
        let load_sink: Arc<dyn PushedLoadSink> = Arc::new(CountingLoadSink(Arc::clone(&pushed)));
        let load_weak = Arc::downgrade(&load_sink);
        let sink = Said::default();
        let sub = WorkerSubscription {
            worker: &worker,
            worker_url: worker.url(),
            roster: EngineRoster::single_cell(&worker),
            role: Role::Index { sink: &sink, id: 1 },
            model_id: "m",
            load_sink: Some(&load_weak),
            wake: None,
            avail: &parking_lot::Mutex::new(()),
        };
        let engine = Arc::new(ProbeEngine {
            probes: AtomicUsize::new(0),
            retire: Mutex::new(false),
            probed: tokio::sync::Notify::new(),
        });

        let stale = Duration::from_millis(60);
        let mut backoff = Backoff::new();
        let conn = Arc::clone(&engine) as Arc<dyn EngineConnection>;
        let mut probe_fut = std::pin::pin!(sub.probe_primary(Some((conn, &mut backoff)), stale));
        tokio::time::timeout(Duration::from_secs(2), async {
            loop {
                tokio::select! {
                    () = &mut probe_fut => panic!("healthy primary probe must not exit"),
                    () = engine.probed.notified() => {}
                }
                tokio::task::yield_now().await;
                if worker.stall_reason().is_none() {
                    break;
                }
            }
        })
        .await
        .expect("primary probe contact clears Unreachable without pushing load");
        assert!(engine.probes.load(Ordering::SeqCst) >= 1);
        assert_eq!(
            pushed.load(Ordering::SeqCst),
            0,
            "primary probe must never fabricate load records"
        );

        *engine.retire.lock().unwrap() = true;
        tokio::time::timeout(Duration::from_secs(2), probe_fut)
            .await
            .expect("two retired probes end probe_primary to break dead stream");
    }

    #[tokio::test]
    async fn sibling_failover_preserves_error_accounting_and_separates_retry_from_liveness() {
        use std::sync::atomic::{AtomicBool, Ordering};

        use crate::{
            connection::engine::{AdminAnswer, HealthAnswer},
            worker::{ProfileOptions, WorkerLoadResponse},
        };

        #[derive(Debug)]
        struct FailoverEngine {
            err: Status,
            primary_ok: AtomicBool,
        }

        #[async_trait::async_trait]
        impl EngineConnection for FailoverEngine {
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
            async fn model_labels(
                &self,
            ) -> Result<std::collections::HashMap<String, String>, Status> {
                if self.primary_ok.load(Ordering::SeqCst) {
                    Ok(std::collections::HashMap::new())
                } else {
                    Err(Status::unavailable("primary dead too"))
                }
            }
            async fn server_labels(
                &self,
            ) -> Result<std::collections::HashMap<String, String>, Status> {
                Err(Status::unimplemented("unused"))
            }
            async fn subscribe_kv_events(
                &self,
                start_seq: u64,
            ) -> Result<tonic::Streaming<KvEventBatch>, Status> {
                ScriptedEngine::new(Script::Stream(vec![Err(self.err.clone())]))
                    .subscribe_kv_events(start_seq)
                    .await
            }
            async fn subscribe_load_records(&self) -> Result<LoadRecordStream, Status> {
                let err = self.err.clone();
                Ok(Box::pin(futures::stream::once(async move { Err(err) })))
            }
        }

        #[async_trait::async_trait]
        impl EngineConnector for FailoverEngine {
            async fn connect_grpc(
                &self,
                _: &str,
                _: RuntimeType,
            ) -> Result<Arc<dyn EngineConnection>, String> {
                Ok(Arc::new(Self {
                    err: self.err.clone(),
                    primary_ok: AtomicBool::new(self.primary_ok.load(Ordering::SeqCst)),
                }))
            }
            async fn connect_zmq(&self, _: ZmqLink) -> Result<Arc<dyn EngineConnection>, String> {
                Err("unused".into())
            }
            async fn dial_grpc(&self, _: &str, _: Duration) -> Result<(), String> {
                Ok(())
            }
        }

        let run_case = |code: tonic::Code, primary_ok: bool| async move {
            let mut err = Status::new(code, "sibling fault");
            err.metadata_mut().insert(
                KV_HDR,
                tonic::metadata::MetadataValue::from_static(KV_FAILOVER),
            );
            let conn = Arc::new(FailoverEngine {
                err,
                primary_ok: AtomicBool::new(primary_ok),
            });
            let worker: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new("grpc://127.0.0.1:9002")
                    .connection_mode(ConnectionMode::Grpc)
                    .health_config(no_health_check())
                    .engine_connector(conn)
                    .build(),
            );
            worker.set_stall(Some(StallReason::Unreachable));
            let sub: WorkerSubscription<'_, Said> = WorkerSubscription {
                worker: &worker,
                worker_url: worker.url(),
                roster: EngineRoster::single_cell(&worker),
                role: Role::Loads,
                model_id: "m",
                load_sink: None,
                wake: None,
                avail: &parking_lot::Mutex::new(()),
            };
            let mut backoff = Backoff::new();
            let (_tx, mut shutdown_rx) = oneshot::channel();
            let round = Rounds::subscription_round(&sub, &mut backoff, &mut shutdown_rx).await;
            let totals = worker.runtime_state().unwrap().kv_event_totals().unwrap();
            (round, worker.stall_reason(), totals)
        };

        let (r_calm, stall_calm, totals_calm) =
            run_case(tonic::Code::ResourceExhausted, true).await;
        assert!(matches!(r_calm, Round::Backoff));
        assert!(stall_calm.is_none());
        assert_eq!(
            totals_calm.stream_errors[kv_stream_error_slot(tonic::Code::ResourceExhausted)],
            1
        );

        let (r_drop, stall_drop, totals_drop) = run_case(tonic::Code::Unknown, true).await;
        assert!(matches!(r_drop, Round::Failover));
        assert!(stall_drop.is_none());
        assert_eq!(
            totals_drop.stream_errors[kv_stream_error_slot(tonic::Code::Unknown)],
            1
        );

        let (r_both, stall_both, totals_both) = run_case(tonic::Code::Unavailable, false).await;
        assert!(matches!(r_both, Round::Backoff));
        assert_eq!(stall_both, Some(StallReason::Unreachable));
        assert_eq!(
            totals_both.stream_errors[kv_stream_error_slot(tonic::Code::Unavailable)],
            1
        );
    }

    #[tokio::test(start_paused = true)]
    async fn probe_primary_keeps_slow_fallback_stream_alive_and_waits_for_probe_2() {
        use std::{
            collections::VecDeque,
            sync::atomic::{AtomicUsize, Ordering},
        };

        use crate::{
            connection::engine::{AdminAnswer, HealthAnswer},
            worker::{ProfileOptions, WorkerLoadResponse},
        };

        let _ = liveness::now_ms();
        if liveness::now_ms() < 50 {
            tokio::time::resume();
            tokio::time::sleep(Duration::from_millis(50)).await;
            tokio::time::pause();
        }

        let retired = || {
            let mut s = Status::unavailable("keep-alive timed out");
            s.metadata_mut().insert(
                KV_HDR,
                tonic::metadata::MetadataValue::from_static(KV_RETIRED),
            );
            s
        };

        #[derive(Debug)]
        struct ScriptedProbe {
            steps: Mutex<VecDeque<oneshot::Receiver<Result<(), Status>>>>,
            started: AtomicUsize,
            finished: AtomicUsize,
            started_tick: tokio::sync::Notify,
            finished_tick: tokio::sync::Notify,
        }

        #[async_trait::async_trait]
        impl EngineConnection for ScriptedProbe {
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
            async fn model_labels(
                &self,
            ) -> Result<std::collections::HashMap<String, String>, Status> {
                self.started.fetch_add(1, Ordering::SeqCst);
                self.started_tick.notify_one();
                let rx = self.steps.lock().unwrap().pop_front();
                let res = match rx {
                    Some(rx) => rx.await.unwrap_or(Ok(())),
                    None => Ok(()),
                };
                self.finished.fetch_add(1, Ordering::SeqCst);
                self.finished_tick.notify_one();
                res.map(|()| std::collections::HashMap::new())
            }
            async fn server_labels(
                &self,
            ) -> Result<std::collections::HashMap<String, String>, Status> {
                Err(Status::unimplemented("unused"))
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

        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://127.0.0.1:9003")
                .connection_mode(ConnectionMode::Grpc)
                .health_config(no_health_check())
                .build(),
        );
        let state = worker.runtime_state().expect("runtime state");
        state.note_load_record();
        state.note_token_progress_at(0);
        let sink = Said::default();
        let sub = WorkerSubscription {
            worker: &worker,
            worker_url: worker.url(),
            roster: EngineRoster::single_cell(&worker),
            role: Role::Index { sink: &sink, id: 1 },
            model_id: "m",
            load_sink: None,
            wake: None,
            avail: &parking_lot::Mutex::new(()),
        };

        let stale = Duration::from_millis(60);
        let (_tx1_slow, rx1_slow) = oneshot::channel();
        let (_tx2_slow, rx2_slow) = oneshot::channel();
        let (tx3, rx3) = oneshot::channel();
        let _ = tx3.send(Err(retired()));
        let (tx4_delayed, rx4_delayed) = oneshot::channel();
        let (tx5, rx5) = oneshot::channel();
        let _ = tx5.send(Err(retired()));
        let (tx6_delayed, rx6_delayed) = oneshot::channel();
        let slow_engine = Arc::new(ScriptedProbe {
            steps: Mutex::new(VecDeque::from([
                rx1_slow,
                rx2_slow,
                rx3,
                rx4_delayed,
                rx5,
                rx6_delayed,
            ])),
            started: AtomicUsize::new(0),
            finished: AtomicUsize::new(0),
            started_tick: tokio::sync::Notify::new(),
            finished_tick: tokio::sync::Notify::new(),
        });

        let mut backoff = Backoff::new();
        let slow_conn = Arc::clone(&slow_engine) as Arc<dyn EngineConnection>;
        let mut probe_fut =
            std::pin::pin!(sub.probe_primary(Some((slow_conn, &mut backoff)), stale));
        // Subcase A + B: two hung GetModelInfo calls time out at 5s without tearing down stream,
        // then Probe 1 retires and Probe 2 stays alive past 4.5s (not cancelled at 3s).
        tokio::select! {
            () = &mut probe_fut => panic!("slow GetModelInfo or non-retired Probe 2 must not tear down stream"),
            () = async {
                while slow_engine.started.load(Ordering::SeqCst) < 4 {
                    slow_engine.started_tick.notified().await;
                }
                tokio::time::sleep(Duration::from_millis(4_500)).await;
                assert!(
                    !tx4_delayed.is_closed(),
                    "probe_primary must not cancel Probe 2 before Channel::probe's 4s wait"
                );
                let _ = tx4_delayed.send(Err(Status::unavailable("conn2 has rx progress")));
                while slow_engine.started.load(Ordering::SeqCst) < 6 {
                    slow_engine.started_tick.notified().await;
                }
                tokio::time::sleep(Duration::from_millis(4_500)).await;
                assert!(
                    !tx6_delayed.is_closed(),
                    "probe_primary must let Probe 2 finish its 4s retirement check"
                );
                let _ = tx6_delayed.send(Err(retired()));
            } => {}
        }

        // Subcase C: Probe 1 retired + Probe 2 (4.5s) retired breaks the stream.
        tokio::time::timeout(Duration::from_secs(2), probe_fut)
            .await
            .expect("two consecutive retired probes break stream even when Probe 2 takes 4.5s");
        assert_eq!(slow_engine.started.load(Ordering::SeqCst), 6);
        assert_eq!(slow_engine.finished.load(Ordering::SeqCst), 4);
    }

    #[tokio::test(start_paused = true)]
    async fn dispatched_requests_without_tokens_do_not_suppress_probe_primary() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        use crate::{
            connection::engine::{AdminAnswer, HealthAnswer},
            worker::{ProfileOptions, WorkerLoadResponse},
        };

        let _ = liveness::now_ms();
        if liveness::now_ms() < 50 {
            tokio::time::resume();
            tokio::time::sleep(Duration::from_millis(50)).await;
            tokio::time::pause();
        }

        #[derive(Debug)]
        struct RetireProbe {
            probes: AtomicUsize,
        }

        #[async_trait::async_trait]
        impl EngineConnection for RetireProbe {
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
            async fn model_labels(
                &self,
            ) -> Result<std::collections::HashMap<String, String>, Status> {
                self.probes.fetch_add(1, Ordering::SeqCst);
                let mut s = Status::unavailable("keep-alive timed out");
                s.metadata_mut().insert(
                    KV_HDR,
                    tonic::metadata::MetadataValue::from_static(KV_RETIRED),
                );
                Err(s)
            }
            async fn server_labels(
                &self,
            ) -> Result<std::collections::HashMap<String, String>, Status> {
                Err(Status::unimplemented("unused"))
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

        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://127.0.0.1:9004")
                .connection_mode(ConnectionMode::Grpc)
                .health_config(no_health_check())
                .build(),
        );
        let state = worker.runtime_state().expect("runtime state");
        state.note_load_record();
        state.note_token_progress_at(0);

        let stale = Duration::from_millis(60);
        let idle = stale / 2;
        for _ in 0..3 {
            state.increment_load();
            state.note_tracked_started();
            assert!(
                state.token_progress_age() < idle,
                "request dispatch resets token_progress_age via busy_since_ms"
            );
            assert!(
                state.last_token_age() >= idle,
                "last_token_age must ignore request dispatch when no token arrived"
            );
            state.note_tracked_ended();
            assert!(state.try_decrement_load());
        }
        state.increment_load();
        state.note_tracked_started();
        assert!(state.token_progress_age() < idle);

        let sink = Said::default();
        let sub = WorkerSubscription {
            worker: &worker,
            worker_url: worker.url(),
            roster: EngineRoster::single_cell(&worker),
            role: Role::Index { sink: &sink, id: 1 },
            model_id: "m",
            load_sink: None,
            wake: None,
            avail: &parking_lot::Mutex::new(()),
        };
        let engine = Arc::new(RetireProbe {
            probes: AtomicUsize::new(0),
        });
        let mut backoff = Backoff::new();
        let conn = Arc::clone(&engine) as Arc<dyn EngineConnection>;
        tokio::time::timeout(
            Duration::from_secs(2),
            sub.probe_primary(Some((conn, &mut backoff)), stale),
        )
        .await
        .expect("dispatched requests without tokens must not suppress probe_primary");
        assert_eq!(engine.probes.load(Ordering::SeqCst), 2);
    }

    #[tokio::test(start_paused = true)]
    async fn busy_dp_rank_does_not_suppress_carrier_primary_probe() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        use crate::{
            connection::engine::{AdminAnswer, HealthAnswer},
            worker::{ProfileOptions, WorkerLoadResponse},
        };

        let _ = liveness::now_ms();
        if liveness::now_ms() < 50 {
            tokio::time::resume();
            tokio::time::sleep(Duration::from_millis(50)).await;
            tokio::time::pause();
        }

        #[derive(Debug)]
        struct RetireProbe(AtomicUsize);

        #[async_trait::async_trait]
        impl EngineConnection for RetireProbe {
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
            async fn model_labels(
                &self,
            ) -> Result<std::collections::HashMap<String, String>, Status> {
                self.0.fetch_add(1, Ordering::SeqCst);
                let mut s = Status::unavailable("keep-alive timed out");
                s.metadata_mut().insert(
                    KV_HDR,
                    tonic::metadata::MetadataValue::from_static(KV_RETIRED),
                );
                Err(s)
            }
            async fn server_labels(
                &self,
            ) -> Result<std::collections::HashMap<String, String>, Status> {
                Err(Status::unimplemented("unused"))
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

        let rank0: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://127.0.0.1:9005")
                .connection_mode(ConnectionMode::Grpc)
                .dp_config(0, 2)
                .health_config(no_health_check())
                .build(),
        );
        let rank1: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://127.0.0.1:9005")
                .connection_mode(ConnectionMode::Grpc)
                .dp_config(1, 2)
                .health_config(no_health_check())
                .build(),
        );
        rank0.runtime_state().unwrap().note_token_progress_at(0);
        rank1.runtime_state().unwrap().note_token_progress();

        let roster = Arc::new(ArcSwap::from_pointee(EngineRoster::from_workers([
            &rank0, &rank1,
        ])));
        let sub: WorkerSubscription<'_, Said> = WorkerSubscription {
            worker: &rank0,
            worker_url: rank0.url(),
            roster,
            role: Role::Loads,
            model_id: "m",
            load_sink: None,
            wake: None,
            avail: &parking_lot::Mutex::new(()),
        };
        let engine = Arc::new(RetireProbe(AtomicUsize::new(0)));
        let mut backoff = Backoff::new();
        let conn = Arc::clone(&engine) as Arc<dyn EngineConnection>;
        tokio::time::timeout(
            Duration::from_secs(2),
            sub.probe_primary(Some((conn, &mut backoff)), Duration::from_millis(60)),
        )
        .await
        .expect("busy rank1 must not suppress probing carrier rank0's primary");
        assert_eq!(engine.0.load(Ordering::SeqCst), 2);
    }

    #[tokio::test(start_paused = true)]
    async fn kv_only_batches_without_load_records_still_trigger_primary_probe() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        use crate::{
            connection::engine::{AdminAnswer, HealthAnswer},
            worker::{ProfileOptions, WorkerLoadResponse},
        };

        let _ = liveness::now_ms();
        if liveness::now_ms() < 50 {
            tokio::time::resume();
            tokio::time::sleep(Duration::from_millis(50)).await;
            tokio::time::pause();
        }

        #[derive(Debug)]
        struct RetireProbe(AtomicUsize);

        #[async_trait::async_trait]
        impl EngineConnection for RetireProbe {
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
            async fn model_labels(
                &self,
            ) -> Result<std::collections::HashMap<String, String>, Status> {
                self.0.fetch_add(1, Ordering::SeqCst);
                let mut s = Status::unavailable("keep-alive timed out");
                s.metadata_mut().insert(
                    KV_HDR,
                    tonic::metadata::MetadataValue::from_static(KV_RETIRED),
                );
                Err(s)
            }
            async fn server_labels(
                &self,
            ) -> Result<std::collections::HashMap<String, String>, Status> {
                Err(Status::unimplemented("unused"))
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

        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://127.0.0.1:9006")
                .connection_mode(ConnectionMode::Grpc)
                .health_config(no_health_check())
                .build(),
        );
        let state = worker.runtime_state().unwrap();
        assert!(!state.pushes_load_records());
        state.note_token_progress_at(0);

        let sink = Said::default();
        let sub = WorkerSubscription {
            worker: &worker,
            worker_url: worker.url(),
            roster: EngineRoster::single_cell(&worker),
            role: Role::Index { sink: &sink, id: 1 },
            model_id: "m",
            load_sink: None,
            wake: None,
            avail: &parking_lot::Mutex::new(()),
        };
        use futures::StreamExt as _;
        let batch = KvEventBatch {
            sequence_number: 1,
            load: None,
            ..stored_batch(&[(1, 16)])
        };
        let stream =
            futures::stream::once(async move { Ok(batch) }).chain(futures::stream::pending());
        let mut stream = Box::pin(stream);
        let mut snapshot = None;
        let (_tx, mut shutdown_rx) = oneshot::channel();
        let engine = Arc::new(RetireProbe(AtomicUsize::new(0)));
        let mut backoff = Backoff::new();
        let conn = Arc::clone(&engine) as Arc<dyn EngineConnection>;
        let drained = tokio::time::timeout(
            Duration::from_secs(30),
            Rounds::drain_stream(
                &sub,
                &mut stream,
                &mut snapshot,
                &mut shutdown_rx,
                Some((conn, &mut backoff)),
            ),
        )
        .await
        .expect("KV-only stream without load records still triggers primary probe");
        assert!(!state.pushes_load_records());
        assert_eq!(engine.0.load(Ordering::SeqCst), 2);
        assert!(matches!(
            drained,
            Drained::Ended {
                result: StreamResult::Error(ref e),
                applied: true,
            } if e.code() == tonic::Code::Unavailable
        ));
    }

    #[tracing_test::traced_test]
    #[tokio::test]
    async fn sibling_failover_accepts_engine_status_without_excluding_worker() {
        use crate::{
            connection::engine::{AdminAnswer, HealthAnswer},
            worker::{ProfileOptions, WorkerLoadResponse},
        };

        #[derive(Debug)]
        struct EngineStatusPrimary {
            sib_err: Status,
            pri_err: Status,
        }

        #[async_trait::async_trait]
        impl EngineConnection for EngineStatusPrimary {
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
            async fn model_labels(
                &self,
            ) -> Result<std::collections::HashMap<String, String>, Status> {
                Err(self.pri_err.clone())
            }
            async fn server_labels(
                &self,
            ) -> Result<std::collections::HashMap<String, String>, Status> {
                Err(Status::unimplemented("unused"))
            }
            async fn subscribe_kv_events(
                &self,
                _: u64,
            ) -> Result<tonic::Streaming<KvEventBatch>, Status> {
                Err(Status::unimplemented("unused"))
            }
            async fn subscribe_load_records(&self) -> Result<LoadRecordStream, Status> {
                let err = self.sib_err.clone();
                Ok(Box::pin(futures::stream::once(async move { Err(err) })))
            }
        }

        #[async_trait::async_trait]
        impl EngineConnector for EngineStatusPrimary {
            async fn connect_grpc(
                &self,
                _: &str,
                _: RuntimeType,
            ) -> Result<Arc<dyn EngineConnection>, String> {
                Ok(Arc::new(Self {
                    sib_err: self.sib_err.clone(),
                    pri_err: self.pri_err.clone(),
                }))
            }
            async fn connect_zmq(&self, _: ZmqLink) -> Result<Arc<dyn EngineConnection>, String> {
                Err("unused".into())
            }
            async fn dial_grpc(&self, _: &str, _: Duration) -> Result<(), String> {
                Ok(())
            }
        }

        let run = |pri_err: Status| async move {
            let mut sib_err = Status::unavailable("sibling drop");
            sib_err.metadata_mut().insert(
                KV_HDR,
                tonic::metadata::MetadataValue::from_static(KV_FAILOVER),
            );
            let worker: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new("grpc://127.0.0.1:9007")
                    .connection_mode(ConnectionMode::Grpc)
                    .health_config(no_health_check())
                    .engine_connector(Arc::new(EngineStatusPrimary { sib_err, pri_err }))
                    .build(),
            );
            worker.set_stall(Some(StallReason::Unreachable));
            let sub: WorkerSubscription<'_, Said> = WorkerSubscription {
                worker: &worker,
                worker_url: worker.url(),
                roster: EngineRoster::single_cell(&worker),
                role: Role::Loads,
                model_id: "m",
                load_sink: None,
                wake: None,
                avail: &parking_lot::Mutex::new(()),
            };
            let mut backoff = Backoff::new();
            let (_tx, mut shutdown_rx) = oneshot::channel();
            let round = Rounds::subscription_round(&sub, &mut backoff, &mut shutdown_rx).await;
            let pending = worker.runtime_state().unwrap().transport_failure_pending();
            (round, worker.stall_reason(), pending)
        };

        for pri_err in [
            Status::unimplemented("no GetModelInfo"),
            Status::resource_exhausted("busy"),
        ] {
            let (round, stall, pending) = run(pri_err).await;
            assert!(matches!(round, Round::Failover));
            assert!(stall.is_none());
            assert!(!pending);
        }
        assert!(logs_contain(
            "KV event stream failed on the sibling connection; resubscribing on the primary"
        ));

        let (round_dead, stall_dead, pending_dead) = run(Status::unavailable("primary down")).await;
        assert!(matches!(round_dead, Round::Backoff));
        assert_eq!(stall_dead, Some(StallReason::Unreachable));
        assert!(pending_dead);
    }

    #[tokio::test(start_paused = true)]
    async fn short_lived_sibling_rounds_preserve_primary_probe_deadline() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        use crate::{
            connection::engine::{AdminAnswer, HealthAnswer},
            worker::{ProfileOptions, WorkerLoadResponse},
        };

        let _ = liveness::now_ms();
        if liveness::now_ms() < 50 {
            tokio::time::resume();
            tokio::time::sleep(Duration::from_millis(50)).await;
            tokio::time::pause();
        }

        #[derive(Debug)]
        struct ShortLivedEngine {
            rounds: Arc<AtomicUsize>,
            probes: Arc<AtomicUsize>,
            close_rxs: Arc<Mutex<std::collections::VecDeque<oneshot::Receiver<()>>>>,
        }

        #[async_trait::async_trait]
        impl EngineConnection for ShortLivedEngine {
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
            async fn model_labels(
                &self,
            ) -> Result<std::collections::HashMap<String, String>, Status> {
                self.probes.fetch_add(1, Ordering::SeqCst);
                let mut s = Status::unavailable("keep-alive timed out");
                s.metadata_mut().insert(
                    KV_HDR,
                    tonic::metadata::MetadataValue::from_static(KV_RETIRED),
                );
                Err(s)
            }
            async fn server_labels(
                &self,
            ) -> Result<std::collections::HashMap<String, String>, Status> {
                Err(Status::unimplemented("unused"))
            }
            async fn subscribe_kv_events(
                &self,
                _: u64,
            ) -> Result<tonic::Streaming<KvEventBatch>, Status> {
                Err(Status::unimplemented("unused"))
            }
            async fn subscribe_load_records(&self) -> Result<LoadRecordStream, Status> {
                self.rounds.fetch_add(1, Ordering::SeqCst);
                let close_rx = self.close_rxs.lock().unwrap().pop_front();
                let batch = KvEventBatch {
                    load: Some(EngineLoad {
                        load_only: true,
                        ..Default::default()
                    }),
                    ..Default::default()
                };
                Ok(Box::pin(futures::stream::unfold(
                    (Some(batch), close_rx),
                    |(item, close_rx)| async move {
                        if let Some(b) = item {
                            Some((Ok(b), (None, close_rx)))
                        } else {
                            if let Some(rx) = close_rx {
                                let _ = rx.await;
                            }
                            None
                        }
                    },
                )))
            }
        }

        #[async_trait::async_trait]
        impl EngineConnector for ShortLivedEngine {
            async fn connect_grpc(
                &self,
                _: &str,
                _: RuntimeType,
            ) -> Result<Arc<dyn EngineConnection>, String> {
                Ok(Arc::new(Self {
                    rounds: Arc::clone(&self.rounds),
                    probes: Arc::clone(&self.probes),
                    close_rxs: Arc::clone(&self.close_rxs),
                }))
            }
            async fn connect_zmq(&self, _: ZmqLink) -> Result<Arc<dyn EngineConnection>, String> {
                Err("unused".into())
            }
            async fn dial_grpc(&self, _: &str, _: Duration) -> Result<(), String> {
                Ok(())
            }
        }

        let rounds = Arc::new(AtomicUsize::new(0));
        let probes = Arc::new(AtomicUsize::new(0));
        let (close1_tx, close1_rx) = oneshot::channel();
        let (close2_tx, close2_rx) = oneshot::channel();
        let close_rxs = Arc::new(Mutex::new(std::collections::VecDeque::from([
            close1_rx, close2_rx,
        ])));
        let conn = Arc::new(ShortLivedEngine {
            rounds: Arc::clone(&rounds),
            probes: Arc::clone(&probes),
            close_rxs,
        });
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://127.0.0.1:9008")
                .connection_mode(ConnectionMode::Grpc)
                .health_config(no_health_check())
                .engine_connector(conn)
                .build(),
        );
        worker.runtime_state().unwrap().note_token_progress_at(0);

        let sub: WorkerSubscription<'_, Said> = WorkerSubscription {
            worker: &worker,
            worker_url: worker.url(),
            roster: EngineRoster::single_cell(&worker),
            role: Role::Loads,
            model_id: "m",
            load_sink: None,
            wake: None,
            avail: &parking_lot::Mutex::new(()),
        };
        let mut backoff = Backoff::new();
        let (_tx, mut shutdown_rx) = oneshot::channel();

        let (r1, ()) = tokio::join!(
            Rounds::subscription_round(&sub, &mut backoff, &mut shutdown_rx),
            async {
                tokio::time::sleep(Duration::from_secs(5)).await;
                let _ = close1_tx.send(());
            }
        );
        assert!(matches!(r1, Round::Backoff));
        assert!(backoff.next_probe.is_some());
        assert_eq!(probes.load(Ordering::SeqCst), 0);
        tokio::time::sleep(backoff.delay()).await;

        let (r2, ()) = tokio::join!(
            Rounds::subscription_round(&sub, &mut backoff, &mut shutdown_rx),
            async {
                tokio::time::sleep(Duration::from_secs(5)).await;
                let _ = close2_tx.send(());
            }
        );
        assert!(matches!(r2, Round::Backoff));
        assert_eq!(rounds.load(Ordering::SeqCst), 2);
        assert_eq!(
            probes.load(Ordering::SeqCst),
            2,
            "preserved deadline must trigger primary probe during the second 5s round"
        );
        let totals = worker.runtime_state().unwrap().kv_event_totals().unwrap();
        assert_eq!(
            totals.stream_errors[kv_stream_error_slot(tonic::Code::Unavailable)],
            1
        );
    }

    #[tokio::test(start_paused = true)]
    async fn retired_non_connection_code_probes_twice_and_tears_down_without_contact() {
        use std::{
            collections::VecDeque,
            sync::atomic::{AtomicUsize, Ordering},
        };

        use crate::{
            connection::engine::{AdminAnswer, HealthAnswer},
            worker::{ProfileOptions, WorkerLoadResponse},
        };

        #[derive(Debug)]
        struct ScriptedStatusProbe {
            probes: AtomicUsize,
            steps: Mutex<VecDeque<Status>>,
            probed: tokio::sync::Notify,
        }

        #[async_trait::async_trait]
        impl EngineConnection for ScriptedStatusProbe {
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
            async fn model_labels(
                &self,
            ) -> Result<std::collections::HashMap<String, String>, Status> {
                self.probes.fetch_add(1, Ordering::SeqCst);
                let err = self
                    .steps
                    .lock()
                    .unwrap()
                    .pop_front()
                    .unwrap_or_else(|| Status::unavailable("exhausted"));
                self.probed.notify_one();
                Err(err)
            }
            async fn server_labels(
                &self,
            ) -> Result<std::collections::HashMap<String, String>, Status> {
                Err(Status::unimplemented("unused"))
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

        let make_status = |code: tonic::Code, with_source: bool, retired: bool| {
            let mut s = Status::new(code, "h2 transport fault");
            if with_source {
                s.set_source(Arc::new(std::io::Error::other("h2 protocol error")));
                assert!(std::error::Error::source(&s).is_some());
            }
            if retired {
                s.metadata_mut().insert(
                    KV_HDR,
                    tonic::metadata::MetadataValue::from_static(KV_RETIRED),
                );
            }
            s
        };

        for (code, with_source) in [
            (tonic::Code::Internal, false),
            (tonic::Code::ResourceExhausted, false),
            (tonic::Code::Internal, true),
            (tonic::Code::ResourceExhausted, true),
            (tonic::Code::PermissionDenied, true),
        ] {
            let worker: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new("grpc://127.0.0.1:9009")
                    .connection_mode(ConnectionMode::Grpc)
                    .health_config(no_health_check())
                    .build(),
            );
            let state = worker.runtime_state().unwrap();
            state.note_load_record();
            state.note_token_progress_at(0);
            worker.set_stall(Some(StallReason::Unreachable));

            let sink = Said::default();
            let sub = WorkerSubscription {
                worker: &worker,
                worker_url: worker.url(),
                roster: EngineRoster::single_cell(&worker),
                role: Role::Index { sink: &sink, id: 1 },
                model_id: "m",
                load_sink: None,
                wake: None,
                avail: &parking_lot::Mutex::new(()),
            };
            let engine = Arc::new(ScriptedStatusProbe {
                probes: AtomicUsize::new(0),
                steps: Mutex::new(VecDeque::from([
                    make_status(code, true, false),
                    make_status(code, with_source, true),
                    make_status(code, with_source, true),
                ])),
                probed: tokio::sync::Notify::new(),
            });
            let mut backoff = Backoff::new();
            let stale = Duration::from_millis(60);
            {
                let conn = Arc::clone(&engine) as Arc<dyn EngineConnection>;
                let mut probe_fut =
                    std::pin::pin!(sub.probe_primary(Some((conn, &mut backoff)), stale));
                tokio::select! {
                    () = &mut probe_fut => {
                        panic!("{code:?}: non-retired sourced transport fault must not tear down stream");
                    }
                    () = engine.probed.notified() => {}
                }
                tokio::task::yield_now().await;
                assert_eq!(engine.probes.load(Ordering::SeqCst), 1);
                assert_eq!(
                    worker.stall_reason(),
                    Some(StallReason::Unreachable),
                    "{code:?}: non-retired sourced transport fault must not call on_contact"
                );

                tokio::time::timeout(Duration::from_secs(2), probe_fut)
                    .await
                    .unwrap_or_else(|_| {
                        panic!(
                            "{code:?} (source={with_source}): two KV_RETIRED probes must tear down stream"
                        )
                    });
            }
            assert_eq!(
                engine.probes.load(Ordering::SeqCst),
                3,
                "{code:?} (source={with_source}): KV_RETIRED Probe 1 must run Probe 2"
            );
            assert!(backoff.next_probe.is_none());
            assert_eq!(
                worker.stall_reason(),
                Some(StallReason::Unreachable),
                "{code:?} (source={with_source}): KV_RETIRED probes must not call on_contact"
            );
        }
    }

    #[tokio::test]
    async fn sibling_failover_rejects_sourced_transport_status_as_primary_contact() {
        use crate::{
            connection::engine::{AdminAnswer, HealthAnswer},
            worker::{ProfileOptions, WorkerLoadResponse},
        };

        #[derive(Debug)]
        struct SourcedPrimaryFailover {
            sib_err: Status,
            pri_err: Status,
        }

        #[async_trait::async_trait]
        impl EngineConnection for SourcedPrimaryFailover {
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
            async fn model_labels(
                &self,
            ) -> Result<std::collections::HashMap<String, String>, Status> {
                Err(self.pri_err.clone())
            }
            async fn server_labels(
                &self,
            ) -> Result<std::collections::HashMap<String, String>, Status> {
                Err(Status::unimplemented("unused"))
            }
            async fn subscribe_kv_events(
                &self,
                _: u64,
            ) -> Result<tonic::Streaming<KvEventBatch>, Status> {
                Err(Status::unimplemented("unused"))
            }
            async fn subscribe_load_records(&self) -> Result<LoadRecordStream, Status> {
                let err = self.sib_err.clone();
                Ok(Box::pin(futures::stream::once(async move { Err(err) })))
            }
        }

        #[async_trait::async_trait]
        impl EngineConnector for SourcedPrimaryFailover {
            async fn connect_grpc(
                &self,
                _: &str,
                _: RuntimeType,
            ) -> Result<Arc<dyn EngineConnection>, String> {
                Ok(Arc::new(Self {
                    sib_err: self.sib_err.clone(),
                    pri_err: self.pri_err.clone(),
                }))
            }
            async fn connect_zmq(&self, _: ZmqLink) -> Result<Arc<dyn EngineConnection>, String> {
                Err("unused".into())
            }
            async fn dial_grpc(&self, _: &str, _: Duration) -> Result<(), String> {
                Ok(())
            }
        }

        let run = |pri_err: Status| async move {
            let mut sib_err = Status::unavailable("sibling drop");
            sib_err.metadata_mut().insert(
                KV_HDR,
                tonic::metadata::MetadataValue::from_static(KV_FAILOVER),
            );
            let worker: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new("grpc://127.0.0.1:9010")
                    .connection_mode(ConnectionMode::Grpc)
                    .health_config(no_health_check())
                    .engine_connector(Arc::new(SourcedPrimaryFailover { sib_err, pri_err }))
                    .build(),
            );
            worker.set_stall(Some(StallReason::Unreachable));
            let sub: WorkerSubscription<'_, Said> = WorkerSubscription {
                worker: &worker,
                worker_url: worker.url(),
                roster: EngineRoster::single_cell(&worker),
                role: Role::Loads,
                model_id: "m",
                load_sink: None,
                wake: None,
                avail: &parking_lot::Mutex::new(()),
            };
            let mut backoff = Backoff::new();
            let (_tx, mut shutdown_rx) = oneshot::channel();
            let round = Rounds::subscription_round(&sub, &mut backoff, &mut shutdown_rx).await;
            let state = worker.runtime_state().unwrap();
            let pending = state.transport_failure_pending();
            let totals = state.kv_event_totals().unwrap();
            (round, worker.stall_reason(), pending, totals)
        };

        for code in [
            tonic::Code::Internal,
            tonic::Code::ResourceExhausted,
            tonic::Code::PermissionDenied,
        ] {
            let mut pri_err = Status::new(code, "h2 protocol error");
            pri_err.set_source(Arc::new(std::io::Error::other("h2 reset")));
            assert!(std::error::Error::source(&pri_err).is_some());

            let (round, stall, pending, totals) = run(pri_err).await;
            assert!(
                matches!(round, Round::Backoff),
                "{code:?} sourced primary fault must return Round::Backoff"
            );
            assert_eq!(
                stall,
                Some(StallReason::Unreachable),
                "{code:?} sourced primary fault must not call on_contact"
            );
            assert!(
                pending,
                "{code:?} sourced primary fault must fall through to on_contact_failed"
            );
            assert_eq!(
                totals.stream_errors[kv_stream_error_slot(tonic::Code::Unavailable)],
                1
            );
        }
    }

    #[tokio::test(start_paused = true)]
    async fn short_lived_sibling_eof_churn_does_not_cancel_delayed_primary_probe() {
        use std::{
            collections::VecDeque,
            sync::atomic::{AtomicUsize, Ordering},
        };

        use crate::{
            connection::engine::{AdminAnswer, HealthAnswer},
            worker::{ProfileOptions, WorkerLoadResponse},
        };

        let _ = liveness::now_ms();
        if liveness::now_ms() < 50 {
            tokio::time::resume();
            tokio::time::sleep(Duration::from_millis(50)).await;
            tokio::time::pause();
        }

        #[derive(Debug)]
        struct DelayedProbeEngine {
            rounds: Arc<AtomicUsize>,
            probes_started: Arc<AtomicUsize>,
            probes_completed: Arc<AtomicUsize>,
            probe_rxs: Arc<Mutex<VecDeque<oneshot::Receiver<()>>>>,
            close_rxs: Arc<Mutex<VecDeque<oneshot::Receiver<()>>>>,
            probe_started_tick: Arc<tokio::sync::Notify>,
        }

        #[async_trait::async_trait]
        impl EngineConnection for DelayedProbeEngine {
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
            async fn model_labels(
                &self,
            ) -> Result<std::collections::HashMap<String, String>, Status> {
                self.probes_started.fetch_add(1, Ordering::SeqCst);
                self.probe_started_tick.notify_one();
                let rx = self.probe_rxs.lock().unwrap().pop_front();
                if let Some(rx) = rx {
                    let _ = rx.await;
                }
                self.probes_completed.fetch_add(1, Ordering::SeqCst);
                let mut s = Status::unavailable("keep-alive timed out");
                s.metadata_mut().insert(
                    KV_HDR,
                    tonic::metadata::MetadataValue::from_static(KV_RETIRED),
                );
                Err(s)
            }
            async fn server_labels(
                &self,
            ) -> Result<std::collections::HashMap<String, String>, Status> {
                Err(Status::unimplemented("unused"))
            }
            async fn subscribe_kv_events(
                &self,
                _: u64,
            ) -> Result<tonic::Streaming<KvEventBatch>, Status> {
                Err(Status::unimplemented("unused"))
            }
            async fn subscribe_load_records(&self) -> Result<LoadRecordStream, Status> {
                self.rounds.fetch_add(1, Ordering::SeqCst);
                let close_rx = self.close_rxs.lock().unwrap().pop_front();
                let batch = KvEventBatch {
                    load: Some(EngineLoad {
                        load_only: true,
                        ..Default::default()
                    }),
                    ..Default::default()
                };
                Ok(Box::pin(futures::stream::unfold(
                    (Some(batch), close_rx),
                    |(item, close_rx)| async move {
                        if let Some(b) = item {
                            Some((Ok(b), (None, close_rx)))
                        } else {
                            if let Some(rx) = close_rx {
                                let _ = rx.await;
                            }
                            None
                        }
                    },
                )))
            }
        }

        #[async_trait::async_trait]
        impl EngineConnector for DelayedProbeEngine {
            async fn connect_grpc(
                &self,
                _: &str,
                _: RuntimeType,
            ) -> Result<Arc<dyn EngineConnection>, String> {
                Ok(Arc::new(Self {
                    rounds: Arc::clone(&self.rounds),
                    probes_started: Arc::clone(&self.probes_started),
                    probes_completed: Arc::clone(&self.probes_completed),
                    probe_rxs: Arc::clone(&self.probe_rxs),
                    close_rxs: Arc::clone(&self.close_rxs),
                    probe_started_tick: Arc::clone(&self.probe_started_tick),
                }))
            }
            async fn connect_zmq(&self, _: ZmqLink) -> Result<Arc<dyn EngineConnection>, String> {
                Err("unused".into())
            }
            async fn dial_grpc(&self, _: &str, _: Duration) -> Result<(), String> {
                Ok(())
            }
        }

        let rounds = Arc::new(AtomicUsize::new(0));
        let probes_started = Arc::new(AtomicUsize::new(0));
        let probes_completed = Arc::new(AtomicUsize::new(0));
        let probe_started_tick = Arc::new(tokio::sync::Notify::new());
        let (p1_tx, p1_rx) = oneshot::channel();
        let (p2_tx, p2_rx) = oneshot::channel();
        let mut close_txs = VecDeque::new();
        let mut close_rxs = VecDeque::new();
        for _ in 0..8 {
            let (tx, rx) = oneshot::channel();
            close_txs.push_back(tx);
            close_rxs.push_back(rx);
        }
        let conn = Arc::new(DelayedProbeEngine {
            rounds: Arc::clone(&rounds),
            probes_started: Arc::clone(&probes_started),
            probes_completed: Arc::clone(&probes_completed),
            probe_rxs: Arc::new(Mutex::new(VecDeque::from([p1_rx, p2_rx]))),
            close_rxs: Arc::new(Mutex::new(close_rxs)),
            probe_started_tick: Arc::clone(&probe_started_tick),
        });
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://127.0.0.1:9011")
                .connection_mode(ConnectionMode::Grpc)
                .health_config(no_health_check())
                .engine_connector(conn)
                .build(),
        );
        worker.runtime_state().unwrap().note_token_progress_at(0);

        let sub: WorkerSubscription<'_, Said> = WorkerSubscription {
            worker: &worker,
            worker_url: worker.url(),
            roster: EngineRoster::single_cell(&worker),
            role: Role::Loads,
            model_id: "m",
            load_sink: None,
            wake: None,
            avail: &parking_lot::Mutex::new(()),
        };
        let mut backoff = Backoff::new();
        let (_tx, mut shutdown_rx) = oneshot::channel();

        // Rounds 1-4: 2s EOF churn; Probe 1 starts during round 4 and must survive EOF.
        for _ in 0..4 {
            let tx = close_txs.pop_front().unwrap();
            let (r, ()) = tokio::join!(
                Rounds::subscription_round(&sub, &mut backoff, &mut shutdown_rx),
                async {
                    tokio::time::sleep(Duration::from_secs(2)).await;
                    let _ = tx.send(());
                }
            );
            assert!(matches!(r, Round::Backoff));
            tokio::time::sleep(backoff.delay()).await;
        }
        assert_eq!(probes_started.load(Ordering::SeqCst), 1);
        assert!(
            !p1_tx.is_closed(),
            "EOF reconnect must not cancel in-flight Probe 1"
        );
        assert!(backoff.in_flight_probe.is_some());

        // Round 5: still before Probe 1 finishes at 4s; EOF again, Probe 1 still survives.
        let tx5 = close_txs.pop_front().unwrap();
        let (r5, ()) = tokio::join!(
            Rounds::subscription_round(&sub, &mut backoff, &mut shutdown_rx),
            async {
                tokio::time::sleep(Duration::from_secs(2)).await;
                let _ = tx5.send(());
            }
        );
        assert!(matches!(r5, Round::Backoff));
        assert!(
            !p1_tx.is_closed(),
            "second EOF must still keep in-flight Probe 1 alive"
        );
        tokio::time::sleep(backoff.delay()).await;

        // Round 6: Probe 1 finishes (retired), Probe 2 starts, then EOF hits before Probe 2 finishes.
        let tx6 = close_txs.pop_front().unwrap();
        let (r6, ()) = tokio::join!(
            Rounds::subscription_round(&sub, &mut backoff, &mut shutdown_rx),
            async {
                let _ = p1_tx.send(());
                while probes_started.load(Ordering::SeqCst) < 2 {
                    probe_started_tick.notified().await;
                }
                tokio::time::sleep(Duration::from_secs(2)).await;
                let _ = tx6.send(());
            }
        );
        assert!(matches!(r6, Round::Backoff));
        assert_eq!(probes_started.load(Ordering::SeqCst), 2);
        assert!(
            !p2_tx.is_closed(),
            "EOF reconnect must not cancel in-flight Probe 2"
        );
        tokio::time::sleep(backoff.delay()).await;

        // Round 7: Probe 2 finishes (retired) -> tears down stream and clears probe state.
        let (r7, ()) = tokio::join!(
            Rounds::subscription_round(&sub, &mut backoff, &mut shutdown_rx),
            async {
                let _ = p2_tx.send(());
            }
        );
        assert!(matches!(r7, Round::Backoff));
        assert_eq!(probes_completed.load(Ordering::SeqCst), 2);
        assert_eq!(rounds.load(Ordering::SeqCst), 7);
        assert!(backoff.in_flight_probe.is_none());
        assert!(backoff.next_probe.is_none());
        let totals = worker.runtime_state().unwrap().kv_event_totals().unwrap();
        assert_eq!(
            totals.stream_errors[kv_stream_error_slot(tonic::Code::Unavailable)],
            1
        );
    }

    #[tokio::test]
    async fn sibling_failover_exits_temporary_loads_fallback_to_reopen_events() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        use crate::{
            connection::engine::{AdminAnswer, HealthAnswer},
            worker::{ProfileOptions, WorkerLoadResponse},
        };

        #[derive(Debug)]
        struct RelayFailoverEngine {
            loads_calls: Arc<AtomicUsize>,
        }

        #[async_trait::async_trait]
        impl EngineConnection for RelayFailoverEngine {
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
            async fn model_labels(
                &self,
            ) -> Result<std::collections::HashMap<String, String>, Status> {
                Ok(std::collections::HashMap::new())
            }
            async fn server_labels(
                &self,
            ) -> Result<std::collections::HashMap<String, String>, Status> {
                Err(Status::unimplemented("unused"))
            }
            async fn subscribe_kv_events(
                &self,
                _: u64,
            ) -> Result<tonic::Streaming<KvEventBatch>, Status> {
                Err(Status::failed_precondition("relay down"))
            }
            async fn subscribe_load_records(&self) -> Result<LoadRecordStream, Status> {
                self.loads_calls.fetch_add(1, Ordering::SeqCst);
                let mut err = Status::cancelled("sibling cancelled");
                err.metadata_mut().insert(
                    KV_HDR,
                    tonic::metadata::MetadataValue::from_static(KV_FAILOVER),
                );
                Ok(Box::pin(futures::stream::once(async move { Err(err) })))
            }
        }

        #[async_trait::async_trait]
        impl EngineConnector for RelayFailoverEngine {
            async fn connect_grpc(
                &self,
                _: &str,
                _: RuntimeType,
            ) -> Result<Arc<dyn EngineConnection>, String> {
                Ok(Arc::new(Self {
                    loads_calls: Arc::clone(&self.loads_calls),
                }))
            }
            async fn connect_zmq(&self, _: ZmqLink) -> Result<Arc<dyn EngineConnection>, String> {
                Err("unused".into())
            }
            async fn dial_grpc(&self, _: &str, _: Duration) -> Result<(), String> {
                Ok(())
            }
        }

        struct DummyLoadSink;
        impl PushedLoadSink for DummyLoadSink {
            fn stream_connected(&self, _: &Arc<dyn Worker>) {}
            fn push_load(self: Arc<Self>, _: &Arc<dyn Worker>, _: i32, _: &EngineLoad, _: Instant) {
            }
        }

        let loads_calls = Arc::new(AtomicUsize::new(0));
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://127.0.0.1:9012")
                .connection_mode(ConnectionMode::Grpc)
                .health_config(no_health_check())
                .engine_connector(Arc::new(RelayFailoverEngine {
                    loads_calls: Arc::clone(&loads_calls),
                }))
                .build(),
        );
        let sink = Arc::new(Said::default());
        let load_sink: Arc<dyn PushedLoadSink> = Arc::new(DummyLoadSink);
        let mut backoff = Backoff::new();
        let (_tx, mut shutdown_rx) = oneshot::channel();
        let avail = parking_lot::Mutex::new(());
        let reopen = tokio::time::timeout(
            Duration::from_secs(5),
            Rounds::subscription_loop(
                Arc::clone(&worker),
                worker.url().to_owned(),
                EngineRoster::single_cell(&worker),
                Some((sink, 1)),
                "m".to_owned(),
                &mut shutdown_rx,
                Some(Arc::downgrade(&load_sink)),
                &mut backoff,
                |_| {},
                &avail,
            ),
        )
        .await
        .expect("sibling failover must exit temporary Role::Loads instead of looping forever");
        assert!(
            reopen,
            "temporary loads fallback must return true to reopen Events"
        );
        assert_eq!(loads_calls.load(Ordering::SeqCst), 1);
    }

    #[tokio::test(start_paused = true)]
    async fn primary_probe_and_failover_refresh_all_shared_dp_roster_ranks() {
        use crate::{
            connection::engine::{AdminAnswer, HealthAnswer},
            worker::{ProfileOptions, WorkerLoadResponse},
        };

        let _ = liveness::now_ms();
        if liveness::now_ms() < 50 {
            tokio::time::resume();
            tokio::time::sleep(Duration::from_millis(50)).await;
            tokio::time::pause();
        }

        #[derive(Debug)]
        struct OkRosterEngine {
            probed: Arc<tokio::sync::Notify>,
        }

        #[async_trait::async_trait]
        impl EngineConnection for OkRosterEngine {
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
            async fn model_labels(
                &self,
            ) -> Result<std::collections::HashMap<String, String>, Status> {
                self.probed.notify_one();
                Ok(std::collections::HashMap::new())
            }
            async fn server_labels(
                &self,
            ) -> Result<std::collections::HashMap<String, String>, Status> {
                Err(Status::unimplemented("unused"))
            }
            async fn subscribe_kv_events(
                &self,
                _: u64,
            ) -> Result<tonic::Streaming<KvEventBatch>, Status> {
                Err(Status::unimplemented("unused"))
            }
            async fn subscribe_load_records(&self) -> Result<LoadRecordStream, Status> {
                let mut err = Status::cancelled("sibling cancelled");
                err.metadata_mut().insert(
                    KV_HDR,
                    tonic::metadata::MetadataValue::from_static(KV_FAILOVER),
                );
                Ok(Box::pin(futures::stream::once(async move { Err(err) })))
            }
        }

        #[async_trait::async_trait]
        impl EngineConnector for OkRosterEngine {
            async fn connect_grpc(
                &self,
                _: &str,
                _: RuntimeType,
            ) -> Result<Arc<dyn EngineConnection>, String> {
                Ok(Arc::new(Self {
                    probed: Arc::clone(&self.probed),
                }))
            }
            async fn connect_zmq(&self, _: ZmqLink) -> Result<Arc<dyn EngineConnection>, String> {
                Err("unused".into())
            }
            async fn dial_grpc(&self, _: &str, _: Duration) -> Result<(), String> {
                Ok(())
            }
        }

        let probed = Arc::new(tokio::sync::Notify::new());
        let connector = Arc::new(OkRosterEngine {
            probed: Arc::clone(&probed),
        });
        let rank0: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://127.0.0.1:9013")
                .connection_mode(ConnectionMode::Grpc)
                .dp_config(0, 2)
                .health_config(no_health_check())
                .engine_connector(Arc::clone(&connector) as Arc<dyn EngineConnector>)
                .build(),
        );
        let rank1: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://127.0.0.1:9013")
                .connection_mode(ConnectionMode::Grpc)
                .dp_config(1, 2)
                .health_config(no_health_check())
                .build(),
        );
        rank0.runtime_state().unwrap().note_token_progress_at(0);
        rank0.set_stall(Some(StallReason::Unreachable));
        rank1.set_stall(Some(StallReason::Unreachable));

        let roster = Arc::new(ArcSwap::from_pointee(EngineRoster::from_workers([
            &rank0, &rank1,
        ])));
        let sub: WorkerSubscription<'_, Said> = WorkerSubscription {
            worker: &rank0,
            worker_url: rank0.url(),
            roster: Arc::clone(&roster),
            role: Role::Loads,
            model_id: "m",
            load_sink: None,
            wake: None,
            avail: &parking_lot::Mutex::new(()),
        };
        let mut backoff = Backoff::new();
        {
            let conn = Arc::clone(&connector) as Arc<dyn EngineConnection>;
            let mut probe_fut = std::pin::pin!(
                sub.probe_primary(Some((conn, &mut backoff)), Duration::from_millis(60),)
            );
            tokio::select! {
                () = &mut probe_fut => panic!("healthy primary probe must not exit"),
                () = async {
                    probed.notified().await;
                    tokio::task::yield_now().await;
                } => {}
            }
        }
        assert!(rank0.stall_reason().is_none(), "carrier rank0 refreshed");
        assert!(
            rank1.stall_reason().is_none(),
            "non-carrier rank1 must also be refreshed by primary probe"
        );

        rank0.set_stall(Some(StallReason::Unreachable));
        rank1.set_stall(Some(StallReason::Unreachable));
        let (_tx, mut shutdown_rx) = oneshot::channel();
        let round = Rounds::subscription_round(&sub, &mut backoff, &mut shutdown_rx).await;
        assert!(matches!(round, Round::Failover));
        assert!(
            rank0.stall_reason().is_none(),
            "carrier refreshed on failover"
        );
        assert!(
            rank1.stall_reason().is_none(),
            "non-carrier rank1 must also be refreshed on confirmed failover"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn sibling_failover_classifies_primary_transport_failure_vs_timeout() {
        use crate::{
            connection::engine::{AdminAnswer, HealthAnswer},
            worker::{ProfileOptions, WorkerLoadResponse},
        };

        #[derive(Debug)]
        enum PrimaryBehavior {
            Err(Status),
            Hang,
        }

        #[derive(Debug)]
        struct ClassifyEngine {
            sib_code: tonic::Code,
            primary: PrimaryBehavior,
        }

        #[async_trait::async_trait]
        impl EngineConnection for ClassifyEngine {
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
            async fn model_labels(
                &self,
            ) -> Result<std::collections::HashMap<String, String>, Status> {
                match &self.primary {
                    PrimaryBehavior::Err(s) => Err(s.clone()),
                    PrimaryBehavior::Hang => std::future::pending().await,
                }
            }
            async fn server_labels(
                &self,
            ) -> Result<std::collections::HashMap<String, String>, Status> {
                Err(Status::unimplemented("unused"))
            }
            async fn subscribe_kv_events(
                &self,
                _: u64,
            ) -> Result<tonic::Streaming<KvEventBatch>, Status> {
                Err(Status::unimplemented("unused"))
            }
            async fn subscribe_load_records(&self) -> Result<LoadRecordStream, Status> {
                let mut err = Status::new(self.sib_code, "sibling fault");
                err.metadata_mut().insert(
                    KV_HDR,
                    tonic::metadata::MetadataValue::from_static(KV_FAILOVER),
                );
                Ok(Box::pin(futures::stream::once(async move { Err(err) })))
            }
        }

        #[async_trait::async_trait]
        impl EngineConnector for ClassifyEngine {
            async fn connect_grpc(
                &self,
                _: &str,
                _: RuntimeType,
            ) -> Result<Arc<dyn EngineConnection>, String> {
                let primary = match &self.primary {
                    PrimaryBehavior::Err(s) => PrimaryBehavior::Err(s.clone()),
                    PrimaryBehavior::Hang => PrimaryBehavior::Hang,
                };
                Ok(Arc::new(Self {
                    sib_code: self.sib_code,
                    primary,
                }))
            }
            async fn connect_zmq(&self, _: ZmqLink) -> Result<Arc<dyn EngineConnection>, String> {
                Err("unused".into())
            }
            async fn dial_grpc(&self, _: &str, _: Duration) -> Result<(), String> {
                Ok(())
            }
        }

        let run = |sib_code: tonic::Code, primary: PrimaryBehavior| async move {
            let worker: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new("grpc://127.0.0.1:9014")
                    .connection_mode(ConnectionMode::Grpc)
                    .health_config(no_health_check())
                    .engine_connector(Arc::new(ClassifyEngine { sib_code, primary }))
                    .build(),
            );
            let sub: WorkerSubscription<'_, Said> = WorkerSubscription {
                worker: &worker,
                worker_url: worker.url(),
                roster: EngineRoster::single_cell(&worker),
                role: Role::Loads,
                model_id: "m",
                load_sink: None,
                wake: None,
                avail: &parking_lot::Mutex::new(()),
            };
            let mut backoff = Backoff::new();
            let (_tx, mut shutdown_rx) = oneshot::channel();
            let round = Rounds::subscription_round(&sub, &mut backoff, &mut shutdown_rx).await;
            let state = worker.runtime_state().unwrap();
            (
                round,
                state.transport_failure_pending(),
                state.kv_event_totals().unwrap(),
            )
        };

        let (r_reset, pending_reset, totals_reset) = run(
            tonic::Code::ResourceExhausted,
            PrimaryBehavior::Err(Status::unavailable("primary reset")),
        )
        .await;
        assert!(matches!(r_reset, Round::Backoff));
        assert!(
            pending_reset,
            "confirmed primary transport failure must record on_contact_failed even after sibling ResourceExhausted"
        );
        assert_eq!(
            totals_reset.stream_errors[kv_stream_error_slot(tonic::Code::ResourceExhausted)],
            1,
            "sibling error code must be preserved in stream-error accounting"
        );

        let (r_slow, pending_slow, totals_slow) =
            run(tonic::Code::Cancelled, PrimaryBehavior::Hang).await;
        assert!(matches!(r_slow, Round::Backoff));
        assert!(
            !pending_slow,
            "inconclusive 200ms probe timeout must not record on_contact_failed after sibling Cancelled"
        );
        assert_eq!(
            totals_slow.stream_errors[kv_stream_error_slot(tonic::Code::Cancelled)],
            1,
            "sibling Cancelled code must be preserved in stream-error accounting"
        );
    }
}
