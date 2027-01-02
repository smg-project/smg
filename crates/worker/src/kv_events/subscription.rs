//! The subscription task of one worker: connect, read the stream, reconnect with backoff, hand on
//! pushed load records, and tell the sink what the stream brought and that the worker left.

use std::{
    collections::{hash_map::RandomState, VecDeque},
    hash::{BuildHasher, Hasher},
    num::NonZeroUsize,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc, LazyLock, Weak,
    },
    task::{Context, Poll, Wake, Waker},
    thread::available_parallelism,
    time::{Duration, Instant},
};

use arc_swap::ArcSwap;
use futures::{FutureExt as _, Stream};
use prost::Message as _;
use tokio::{
    sync::{oneshot, Semaphore},
    task::coop::cooperative,
};
use tracing::{debug, error, info, warn};

use super::{
    port::{BatchFacts, BatchOutcome, KvEventSink, ResyncReason, ResyncWatch, SnapshotChunk},
    roster::EngineRoster,
    stats::{kv_stream_error_slot, KvBatchDisposition, KvGapOutcome, KV_STREAM_ERRORS},
    FLOW_CONTROL_LAG,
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

    /// Take a record received at `received_at` with conservative `sent_by` anchor for `sampled_at`
    /// and placeholder `observe_at` dispatch accounting only (not an upper bound on sample time,
    /// and never for poll ordering or freshness). The default forwards `received_at` unchanged for
    /// SemVer safety; monitor sinks should override this to call
    /// [`WorkerMonitor::apply_pushed_load_sent_by`].
    fn push_load_sent_by(
        self: Arc<Self>,
        worker: &Arc<dyn Worker>,
        dp_rank: i32,
        record: &EngineLoad,
        received_at: Instant,
        _sent_by: Instant,
    ) {
        self.push_load(worker, dp_rank, record, received_at);
    }

    /// A sink that forwards records to a monitor must forward this too, to clear prior width
    /// attestations when the load stream connects; one that drops them does nothing.
    fn stream_connected(&self, worker: &Arc<dyn Worker>);

    /// A reconcile or an add found that the registered worker needs no stream (whether it had one or
    /// not), or the host refused the carrier's stream with terminal
    /// [`KvEventOpen::Skip`](super::KvEventOpen::Skip); a sink that forwards records to a monitor
    /// withdraws its pushed loads here. Runs under the collector's slot lock, which every worker's
    /// stream shares, so it must not block or call the collector.
    fn stream_retired(&self, _worker: &Arc<dyn Worker>) {}

    #[doc(hidden)]
    fn stream_retired_if(&self, worker: &Arc<dyn Worker>, _expected_seq: Option<u64>) {
        self.stream_retired(worker);
    }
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

    fn push_load_sent_by(
        self: Arc<Self>,
        worker: &Arc<dyn Worker>,
        dp_rank: i32,
        record: &EngineLoad,
        received_at: Instant,
        sent_by: Instant,
    ) {
        self.apply_pushed_load_sent_by(worker, dp_rank, record, received_at, sent_by);
    }

    fn stream_connected(&self, worker: &Arc<dyn Worker>) {
        self.reset_pushed_verification(worker);
    }

    fn stream_retired(&self, worker: &Arc<dyn Worker>) {
        self.retire_pushed_loads(worker);
    }

    fn stream_retired_if(&self, worker: &Arc<dyn Worker>, expected_seq: Option<u64>) {
        self.retire_pushed_loads_if(worker, expected_seq);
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

/// A call still unanswered this long after a contact with the worker is abandoned and retried; a
/// live server answers in milliseconds.
const SUBSCRIBE_RETRY_GRACE: Duration = Duration::from_millis(500);

/// Floor a contact wake cuts backoff to; stops a talking worker hammering the server.
const RECONNECT_FLOOR: Duration = Duration::from_millis(INITIAL_RECONNECT_DELAY_MS);

/// Kept short: until the stream is back, the blocks a restarted worker stores are invisible to the
/// sink, since the servicers resume after the cursor and never resend them.
const MAX_RECONNECT_DELAY_MS: u64 = 5_000;

/// Silence limit for gRPC streams after pushing a load record (4x 5 s idle heartbeat).
const STREAM_SILENCE_TIMEOUT: Duration = Duration::from_secs(20);

const MIN_CONCURRENT_SINK_REMOVALS: usize = 4;

/// Upper bound on concurrent CPU-bound worker removals off Tokio workers during fleet-wide drains;
/// runtime concurrency scales with `available_parallelism()` in `[4, MAX_CONCURRENT_SINK_REMOVALS]`.
pub const MAX_CONCURRENT_SINK_REMOVALS: usize = 32;
pub static SINK_REMOVAL_PERMITS: Semaphore = Semaphore::const_new(MAX_CONCURRENT_SINK_REMOVALS);

fn sink_removal_concurrency(available_parallelism: usize) -> usize {
    available_parallelism.clamp(MIN_CONCURRENT_SINK_REMOVALS, MAX_CONCURRENT_SINK_REMOVALS)
}

static HOST_SINK_REMOVAL_PERMITS: LazyLock<Semaphore> = LazyLock::new(|| {
    let cpus = available_parallelism().map_or(MIN_CONCURRENT_SINK_REMOVALS, NonZeroUsize::get);
    Semaphore::new(sink_removal_concurrency(cpus))
});

enum StreamResult {
    Ended,
    Error(tonic::Status),
    GapDetected { expected: u64, received: u64 },
    MalformedSnapshot(SnapshotMismatch),
    ResyncRequested,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SnapshotProgress {
    count: u32,
    next_index: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SnapshotMismatch {
    Chunk {
        expected: Option<SnapshotProgress>,
        index: u32,
        count: u32,
    },
    NonSnapshotBatch {
        expected: SnapshotProgress,
        sequence: u64,
    },
}

fn error_class(code: tonic::Code) -> &'static str {
    KV_STREAM_ERRORS[kv_stream_error_slot(code)]
}

enum Round {
    Again,
    Backoff,
    Shutdown,
    Unsupported,
    RelayFailed,
}

enum Subscribed {
    Stream(LoadRecordStream),
    Refused(tonic::Status),
    Contacted,
    ResyncRequested,
    Shutdown,
}

enum Drained {
    Ended { result: StreamResult, applied: bool },
    Shutdown,
}

/// Per-subscriber seed mixed from process entropy and a monotonic counter.
fn random_seed() -> u64 {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let mut hasher = RandomState::new().build_hasher();
    hasher.write_u64(COUNTER.fetch_add(1, Ordering::Relaxed));
    hasher.finish()
}

/// SplitMix64 step with full 2^64 period from any seed, including zero.
fn next_u64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Equal jitter in `[step_ms / 2, step_ms]` inclusive from a uniform `u64`.
fn jittered_delay_ms(step_ms: u64, draw: u64) -> u64 {
    let floor = step_ms / 2;
    let span = step_ms - floor + 1;
    let offset = ((u128::from(draw) * u128::from(span)) >> 64) as u64;
    floor + offset
}

/// Reconnect backoff: step doubles to [`MAX_RECONNECT_DELAY_MS`], wait drawn
/// evenly in `[step / 2, step]`; resets on a delivered batch or explicit reset.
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

enum Role<'a, S: KvEventSink> {
    Index { sink: &'a Arc<S>, id: S::Id },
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
    incarnation: AtomicU64,
}

impl<S: KvEventSink> WorkerSubscription<'_, S> {
    fn resume_cursor(&self) -> (u64, u64) {
        match self.role {
            Role::Index { sink, id } => match sink.cursor(id, 0) {
                Some(c) if c.publisher_incarnation != 0 => (c.applied, c.publisher_incarnation),
                c => (
                    c.map_or(0, |c| c.applied),
                    self.incarnation.load(Ordering::Relaxed),
                ),
            },
            Role::Loads => (0, 0),
        }
    }

    /// The stream is on the carrier's own connection: it says nothing of another member's.
    fn note_record(&self, member: &Arc<dyn Worker>) {
        if Arc::ptr_eq(member, self.worker) {
            liveness::on_contact(member);
        } else {
            liveness::on_sibling_record(member);
        }
    }

    /// A failure of that connection, or no answer on it in time, carries a source. A status without
    /// one is the engine's answer, or that of what stands for it: to every member.
    fn note_failure(&self, member: &Arc<dyn Worker>, error: &tonic::Status, what: &'static str) {
        if Arc::ptr_eq(member, self.worker) {
            liveness::on_contact_failed(member, what);
        } else if std::error::Error::source(error).is_none() {
            liveness::on_sibling_refused(member);
        }
    }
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
        biased;
        _ = &mut *shutdown_rx => true,
        () = tokio::time::sleep(delay) => false,
        () = async {
            tokio::time::sleep(delay.min(RECONNECT_FLOOR)).await;
            woken(wake).await;
        } => false,
    }
}

async fn wait_resync(resync: Option<(&mut ResyncWatch, &parking_lot::Mutex<()>)>) {
    match resync {
        Some((watch, avail)) => {
            let applied = watch.applied;
            let _ = watch.changes.wait_for(|&rev| rev != applied).await;
            if *watch.changes.borrow() == applied {
                std::future::pending::<()>().await;
            }
            // Fence with enrollment's `avail` hold so the newcomer is in `sub.roster`.
            drop(avail.lock());
        }
        None => std::future::pending().await,
    }
}

/// The shutdown arm is required: without it a call that never answers, retried at every contact,
/// would keep the task alive past the worker's removal.
#[expect(
    clippy::too_many_arguments,
    reason = "subscribe call passes connection, cursor, kind, rank, wake, shutdown, resync, and deadline"
)]
async fn subscribe_with_resync(
    backend_client: &dyn EngineConnection,
    (start_seq, publisher_incarnation): (u64, u64),
    kind: SubscriptionKind,
    dp_rank: Option<usize>,
    wake: Option<&Arc<tokio::sync::Notify>>,
    shutdown_rx: &mut oneshot::Receiver<()>,
    resync: Option<(&mut ResyncWatch, &parking_lot::Mutex<()>)>,
    deadline: Duration,
) -> Subscribed {
    let call = async {
        match kind {
            SubscriptionKind::Events => backend_client
                .subscribe_kv_events_at(start_seq, publisher_incarnation)
                .await
                .map(|stream| Box::pin(stream) as LoadRecordStream),
            SubscriptionKind::Loads => backend_client.subscribe_load_records_for(dp_rank).await,
        }
    };
    tokio::select! {
        biased;
        _ = &mut *shutdown_rx => Subscribed::Shutdown,
        () = wait_resync(resync) => Subscribed::ResyncRequested,
        attempt = tokio::time::timeout(deadline, call) => match attempt {
            Ok(Ok(stream)) => Subscribed::Stream(stream),
            Ok(Err(status)) => Subscribed::Refused(status),
            Err(late) => {
                let words = format!("SubscribeKvEvents did not answer within {deadline:?}");
                let mut status = tonic::Status::unavailable(words);
                status.set_source(Arc::new(late));
                Subscribed::Refused(status)
            }
        },
        () = async {
            woken(wake).await;
            tokio::time::sleep(SUBSCRIBE_RETRY_GRACE).await;
        } => Subscribed::Contacted,
    }
}

const FLOW_RING_STRIDE: u64 = 8 * 1024;
const FLOW_RING_CAP: usize = 80;
const GRPC_PREFIX_BYTES: u64 = 5;

/// Bounds a gRPC batch's `sampled_at` anchor against reader stalls and buffered bursts.
/// `Poll::Pending` proves the receive buffer drained; during a continuous burst, a bounded ring
/// advances the anchor once `FLOW_CONTROL_LAG` bytes have been returned (real `received_at`
/// handles freshness separately). A batch whose prefix was buffered at the 256 KiB window edge
/// before `next_batch` starts consumes it on poll 1 and anchors on the tail's wake.
#[derive(Clone, Debug)]
struct ReceiptClock {
    track: bool,
    since: Instant,
    returned_bytes: u64,
    ring: VecDeque<(u64, Instant)>,
}

impl ReceiptClock {
    fn new(track: bool, since: Instant) -> Self {
        Self {
            track,
            since,
            returned_bytes: 0,
            ring: VecDeque::new(),
        }
    }

    fn receipt(
        &mut self,
        waited: bool,
        woken: Option<Instant>,
        before_poll: Instant,
        now: Instant,
        wire_bytes: u64,
    ) -> Instant {
        if !self.track {
            return now;
        }
        let start = self.returned_bytes;
        let end = start.saturating_add(wire_bytes);
        self.returned_bytes = end;
        if waited {
            self.since = woken.map_or(now, |at| at.min(now)).max(self.since);
            self.ring.clear();
            if wire_bytes > 0 {
                self.ring.push_back((end, self.since));
            }
            return self.since;
        }
        if let Some(cutoff) = start.checked_sub(FLOW_CONTROL_LAG) {
            while self.ring.front().is_some_and(|&(bytes, _)| bytes <= cutoff) {
                if let Some((_, at)) = self.ring.pop_front() {
                    self.since = self.since.max(at);
                }
            }
        }
        if wire_bytes > 0 {
            let at = before_poll.min(now);
            let push = match self.ring.back_mut() {
                Some(&mut (prev, ref mut prev_at)) if prev == start => {
                    *prev_at = (*prev_at).max(at);
                    false
                }
                Some(&mut (prev, _)) => end.saturating_sub(prev) >= FLOW_RING_STRIDE,
                None => true,
            };
            if push && self.ring.len() < FLOW_RING_CAP {
                self.ring.push_back((start, at));
            }
        }
        self.since
    }
}

struct WakeTracker(parking_lot::Mutex<(Option<Waker>, Option<Instant>)>);

impl Wake for WakeTracker {
    fn wake(self: Arc<Self>) {
        self.wake_by_ref();
    }

    fn wake_by_ref(self: &Arc<Self>) {
        let waker = {
            let mut state = self.0.lock();
            state
                .1
                .get_or_insert_with(|| tokio::time::Instant::now().into_std());
            state.0.take()
        };
        if let Some(waker) = waker {
            waker.wake();
        }
    }
}

struct TrackedStream<S> {
    stream: S,
    clock: ReceiptClock,
    tracker: Arc<WakeTracker>,
    waker: Waker,
}

impl<S: Stream<Item = Result<KvEventBatch, tonic::Status>> + Unpin> TrackedStream<S> {
    fn new(stream: S, track: bool, opened_at: Instant) -> Self {
        let tracker = Arc::new(WakeTracker(parking_lot::Mutex::new((None, None))));
        let waker = Waker::from(Arc::clone(&tracker));
        Self {
            stream,
            clock: ReceiptClock::new(track, opened_at),
            tracker,
            waker,
        }
    }

    async fn next_batch(
        &mut self,
    ) -> Option<(Result<KvEventBatch, tonic::Status>, Instant, Instant)> {
        let mut waited = false;
        std::future::poll_fn(|cx| {
            if !self.clock.track {
                return std::pin::Pin::new(&mut self.stream)
                    .poll_next(cx)
                    .map(|item| {
                        let now = tokio::time::Instant::now().into_std();
                        item.map(|batch| (batch, now, now))
                    });
            }
            let mut state = self.tracker.0.lock();
            if !state.0.as_ref().is_some_and(|w| w.will_wake(cx.waker())) {
                state.0 = Some(cx.waker().clone());
            }
            if !waited {
                state.1 = None;
            }
            drop(state);
            let before_poll = tokio::time::Instant::now().into_std();
            let mut tracked = Context::from_waker(&self.waker);
            match std::pin::Pin::new(&mut self.stream).poll_next(&mut tracked) {
                Poll::Pending => {
                    waited = true;
                    Poll::Pending
                }
                Poll::Ready(item) => {
                    let now = tokio::time::Instant::now().into_std();
                    let mut state = self.tracker.0.lock();
                    state.0 = None;
                    let woken = state.1.take().filter(|_| waited);
                    drop(state);
                    let wire_bytes = item
                        .as_ref()
                        .and_then(|res| res.as_ref().ok())
                        .map_or(0, |batch| {
                            GRPC_PREFIX_BYTES.saturating_add(batch.encoded_len() as u64)
                        });
                    let sent_by = self
                        .clock
                        .receipt(waited, woken, before_poll, now, wire_bytes);
                    Poll::Ready(item.map(|batch| (batch, now, sent_by)))
                }
            }
        })
        .await
    }
}

/// Read the next batch, failing with `DeadlineExceeded` after `limit` of silence. `silence` is
/// re-armed only once it fires, so it must be created with `limit` and every call sharing it must
/// pass that same `limit`: a shorter one would time out late.
async fn next_within<St>(
    stream: &mut TrackedStream<St>,
    mut silence: std::pin::Pin<&mut tokio::time::Sleep>,
    limit: Option<Duration>,
) -> Option<(Result<KvEventBatch, tonic::Status>, Instant, Instant)>
where
    St: Stream<Item = Result<KvEventBatch, tonic::Status>> + Unpin,
{
    use std::future::Future as _;

    let mut next = std::pin::pin!(cooperative(stream.next_batch()));
    let mut waiting_since: Option<tokio::time::Instant> = None;
    std::future::poll_fn(|cx| {
        if let Poll::Ready(item) = next.as_mut().poll(cx) {
            return Poll::Ready(item);
        }
        let Some(limit) = limit else {
            return Poll::Pending;
        };
        let started = *waiting_since.get_or_insert_with(tokio::time::Instant::now);
        let deadline = started + limit;
        if silence.as_mut().poll(cx).is_pending() {
            return Poll::Pending;
        }
        silence.as_mut().reset(deadline);
        if silence.as_mut().poll(cx).is_pending() {
            return Poll::Pending;
        }
        let now = tokio::time::Instant::now().into_std();
        Poll::Ready(Some((
            Err(tonic::Status::deadline_exceeded(format!(
                "KV event stream silent for {limit:?}"
            ))),
            now,
            now,
        )))
    })
    .await
}

pub(super) struct Rounds;

impl Rounds {
    pub(super) async fn run_sink_removal(
        worker_url: &str,
        f: impl FnOnce() -> usize + Send + 'static,
    ) -> usize {
        Self::run_sink_removal_with(
            &HOST_SINK_REMOVAL_PERMITS,
            &SINK_REMOVAL_PERMITS,
            worker_url,
            f,
        )
        .await
    }

    async fn run_sink_removal_with(
        host_permits: &'static Semaphore,
        permits: &'static Semaphore,
        worker_url: &str,
        f: impl FnOnce() -> usize + Send + 'static,
    ) -> usize {
        let Ok(host_permit) = host_permits.acquire().await else {
            error!(
                worker_url = %Endpoint::redacted_str(worker_url),
                "Host index cleanup semaphore closed"
            );
            return 1;
        };
        let Ok(permit) = permits.acquire().await else {
            error!(
                worker_url = %Endpoint::redacted_str(worker_url),
                "Index cleanup semaphore closed"
            );
            return 1;
        };
        let result = tokio::task::spawn_blocking(move || {
            let _permits = (permit, host_permit);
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

    async fn run_take_resync<S: KvEventSink + 'static>(
        sink: Arc<S>,
        id: S::Id,
    ) -> Option<ResyncWatch> {
        match tokio::task::spawn_blocking(move || sink.take_resync(id)).await {
            Ok(watch) => watch,
            Err(error) if error.is_panic() => std::panic::resume_unwind(error.into_panic()),
            Err(_) => None,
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
            Some((sink, id)) => Role::Index { sink, id: *id },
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
            incarnation: AtomicU64::new(0),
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
            let retained = roster.load_full();
            let released = Self::run_sink_removal(&worker_url, move || {
                let _retained = retained;
                sink.removed_count(id)
            })
            .await;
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
                incarnation: AtomicU64::new(0),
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
        let _guard = avail.lock();
        let snap = roster.load();
        Self::set_unavailable_locked(worker_url, &snap, unavailable);
    }

    fn set_unavailable_locked(worker_url: &str, snap: &EngineRoster, unavailable: bool) {
        let val = f64::from(u8::from(unavailable));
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

    async fn rounds_to_end<S: KvEventSink<Batch = KvEventBatch> + 'static>(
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

    async fn subscription_round<S: KvEventSink<Batch = KvEventBatch> + 'static>(
        sub: &WorkerSubscription<'_, S>,
        backoff: &mut Backoff,
        shutdown_rx: &mut oneshot::Receiver<()>,
    ) -> Round {
        let worker_url = sub.worker_url;
        let connected = tokio::select! {
            biased;
            _ = &mut *shutdown_rx => return Round::Shutdown,
            connected = sub.worker.engine_connection() => connected,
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

        let mut resync = match sub.role {
            Role::Index { sink, id } => Self::run_take_resync(Arc::clone(sink), id).await,
            Role::Loads => None,
        };
        if resync.as_ref().is_some_and(|watch| watch.resynced) {
            drop(sub.avail.lock());
            sub.incarnation.store(0, Ordering::Relaxed);
            backoff.reset();
        }
        let (start_seq, publisher_incarnation) = sub.resume_cursor();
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
        let subscribed = subscribe_with_resync(
            backend_client.as_ref(),
            (start_seq, publisher_incarnation),
            sub.role.kind(),
            dp_rank,
            sub.wake,
            shutdown_rx,
            resync.as_mut().map(|watch| (watch, sub.avail)),
            SUBSCRIBE_DEADLINE,
        )
        .await;
        let (stream, opened_at) = match subscribed {
            Subscribed::Stream(stream) => {
                let opened_at = tokio::time::Instant::now().into_std();
                info!(
                    worker_url = %Endpoint::redacted_str(worker_url),
                    start_seq,
                    publisher_incarnation,
                    "KV event stream connected"
                );
                Metrics::record_kv_event_subscription(worker_url);
                // Neither backoff nor liveness contact resets on connect: a stream that fails on
                // its first message would retry at the initial delay; both wait for a delivered
                // batch or record.
                {
                    let _g = sub.avail.lock();
                    let snap = sub.roster.load();
                    snap.mark_connected();
                    if let Role::Index { .. } = sub.role {
                        Self::set_unavailable_locked(worker_url, &snap, false);
                    }
                }
                if let Role::Index { sink, id } = sub.role {
                    sink.reconnected(id);
                }
                if let Some(sink) = sub.load_sink.and_then(Weak::upgrade) {
                    for member in sub.roster.load().all() {
                        sink.stream_connected(member);
                    }
                }
                (stream, opened_at)
            }
            Subscribed::Contacted => return Round::Again,
            Subscribed::ResyncRequested => {
                info!(
                    worker_url = %Endpoint::redacted_str(worker_url),
                    "KV event row requested in-place resync during subscribe, reconnecting from zero"
                );
                backoff.reset();
                return Round::Again;
            }
            Subscribed::Shutdown => return Round::Shutdown,
            Subscribed::Refused(e) => {
                if let Some(round) = Self::classify_terminal_error(sub, &e) {
                    return round;
                }
                if e.code() == tonic::Code::OutOfRange {
                    warn!(
                        worker_url = %Endpoint::redacted_str(worker_url),
                        start_seq,
                        publisher_incarnation,
                        "KV event replay cursor expired; clearing worker state and requesting a current snapshot"
                    );
                    if let Role::Index { sink, id } = sub.role {
                        in_blocking_section(|| {
                            sink.resync(id, None, ResyncReason::OutOfRange);
                        });
                        sub.incarnation.store(0, Ordering::Relaxed);
                        if let Some(state) = sub.worker.runtime_state() {
                            state.record_kv_event_resync(ResyncReason::OutOfRange);
                        }
                    }
                    backoff.reset();
                    return Round::Again;
                }
                if liveness::is_connection_code(e.code()) {
                    for member in sub.roster.load().all() {
                        sub.note_failure(member, &e, "kv subscribe");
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
        let (result, applied) = match Self::drain_stream_resync(
            sub,
            stream,
            opened_at,
            &mut snapshot,
            shutdown_rx,
            resync.as_mut(),
        )
        .await
        {
            Drained::Ended { result, applied } => (result, applied),
            Drained::Shutdown => return Round::Shutdown,
        };
        if applied && !matches!(&result, StreamResult::MalformedSnapshot(_)) {
            backoff.reset();
        }
        if snapshot.is_some() && !matches!(&result, StreamResult::ResyncRequested) {
            if let Role::Index { sink, id } = sub.role {
                in_blocking_section(|| {
                    sink.resync(id, None, ResyncReason::SnapshotAbandoned);
                });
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
                        in_blocking_section(|| sink.resync(id, None, ResyncReason::DataLoss));
                        sub.incarnation.store(0, Ordering::Relaxed);
                        if let Some(state) = sub.worker.runtime_state() {
                            state.record_kv_event_resync(ResyncReason::DataLoss);
                        }
                    }
                    backoff.reset();
                    return Round::Again;
                }
                if liveness::is_connection_code(e.code()) {
                    for member in sub.roster.load().all() {
                        sub.note_failure(member, &e, "kv stream");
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
            StreamResult::MalformedSnapshot(mismatch) => {
                match mismatch {
                    SnapshotMismatch::Chunk {
                        expected,
                        index,
                        count,
                    } => {
                        warn!(
                            worker_url = %Endpoint::redacted_str(worker_url),
                            expected_index = ?expected.map(|progress| progress.next_index),
                            expected_count = ?expected.map(|progress| progress.count),
                            received_index = index,
                            received_count = count,
                            "KV event stream sent a malformed relay snapshot; abandoning it, the next subscription starts over from zero"
                        );
                    }
                    SnapshotMismatch::NonSnapshotBatch { expected, sequence } => {
                        warn!(
                            worker_url = %Endpoint::redacted_str(worker_url),
                            expected_index = expected.next_index,
                            expected_count = expected.count,
                            received_sequence = sequence,
                            "KV event stream sent a non-snapshot batch during an open relay snapshot; abandoning it, the next subscription starts over from zero"
                        );
                    }
                }
                if let Role::Index { sink, id } = sub.role {
                    in_blocking_section(|| {
                        sink.resync(id, None, ResyncReason::SnapshotAbandoned);
                    });
                    if let Some(state) = sub.worker.runtime_state() {
                        state.record_kv_event_resync(ResyncReason::SnapshotAbandoned);
                    }
                }
                Round::Backoff
            }
            StreamResult::ResyncRequested => {
                info!(
                    worker_url = %Endpoint::redacted_str(worker_url),
                    "KV event row requested in-place resync, reconnecting from zero"
                );
                backoff.reset();
                Round::Again
            }
        }
    }

    fn forward_record<S: KvEventSink>(
        sub: &WorkerSubscription<'_, S>,
        batch: &KvEventBatch,
        load: &EngineLoad,
        received_at: Instant,
        sent_by: Instant,
    ) {
        let dp_rank = batch.dp_rank.unwrap_or(0);
        let roster = sub.roster.load();
        let mut resolved: Option<Option<Arc<dyn PushedLoadSink>>> = None;
        roster.for_rank_connected(dp_rank, |worker| {
            let _g = liveness::on_load_contact(worker, Arc::ptr_eq(worker, sub.worker));
            let sink = resolved.get_or_insert_with(|| sub.load_sink.and_then(Weak::upgrade));
            if let Some(sink) = sink {
                Arc::clone(sink).push_load_sent_by(worker, dp_rank, load, received_at, sent_by);
            }
        });
    }

    async fn drain_stream_resync<S: KvEventSink<Batch = KvEventBatch>>(
        sub: &WorkerSubscription<'_, S>,
        stream: impl Stream<Item = Result<KvEventBatch, tonic::Status>> + Unpin,
        opened_at: Instant,
        snapshot: &mut Option<SnapshotProgress>,
        shutdown_rx: &mut oneshot::Receiver<()>,
        resync: Option<&mut ResyncWatch>,
    ) -> Drained {
        let mut applied = false;
        let runtime = sub.worker.runtime_state();
        // Direct ZMQ streams stamp age_ms lazily on poll in this process; only remote gRPC
        // streams buffer already-encoded frames ahead of this reader.
        let track = *sub.worker.connection_mode() != ConnectionMode::Zmq;
        let tracked = TrackedStream::new(stream, track, opened_at);
        // Direct-ZMQ load streams replay cached samples on reopen, defeating liveness vetoes.
        let silence_timeout = (*sub.worker.connection_mode() == ConnectionMode::Grpc)
            .then_some(STREAM_SILENCE_TIMEOUT);
        let on_load =
            |b: &KvEventBatch, l: &EngineLoad, r, s| Self::forward_record(sub, b, l, r, s);
        let result = match sub.role {
            Role::Index { sink, id } => {
                let on_batch = |rank: u16, batch: &KvEventBatch| {
                    applied = true;
                    let inc = batch.publisher_incarnation;
                    if inc != 0 || batch.snapshot.as_ref().is_some_and(|c| c.index == 0) {
                        sub.incarnation.store(inc, Ordering::Relaxed);
                    }
                    let roster = sub.roster.load();
                    if !roster.for_rank(i32::from(rank), |worker| sub.note_record(worker)) {
                        roster.visit_if_live(sub.worker, liveness::on_contact);
                    }
                };
                tokio::select! {
                    biased;
                    _ = &mut *shutdown_rx => return Drained::Shutdown,
                    () = wait_resync(resync.map(|watch| (watch, sub.avail))) => StreamResult::ResyncRequested,
                    result = Self::process_stream(
                        tracked, runtime.as_deref(), sub.worker_url, Arc::as_ref(sink), id, snapshot, silence_timeout, on_batch, on_load,
                    ) => result,
                }
            }
            Role::Loads => {
                let on_batch = |_: &KvEventBatch| applied = true;
                tokio::select! {
                    biased;
                    _ = &mut *shutdown_rx => return Drained::Shutdown,
                    result = Self::process_records(
                        tracked, runtime.as_deref(), sub.worker_url, silence_timeout, on_batch, on_load,
                    ) => result,
                }
            }
        };
        Drained::Ended { result, applied }
    }

    async fn process_records(
        mut stream: TrackedStream<impl Stream<Item = Result<KvEventBatch, tonic::Status>> + Unpin>,
        runtime: Option<&WorkerRuntime>,
        worker_url: &str,
        silence_timeout: Option<Duration>,
        mut on_batch: impl FnMut(&KvEventBatch),
        mut on_load: impl FnMut(&KvEventBatch, &EngineLoad, Instant, Instant),
    ) -> StreamResult {
        let mut silence = std::pin::pin!(tokio::time::sleep(
            silence_timeout.unwrap_or(STREAM_SILENCE_TIMEOUT)
        ));
        let mut silence_limit = None;
        // Each read takes one unit of the task's coop budget, so a stream whose batches stand ready
        // gives its thread back.
        while let Some((result, received_at, sent_by)) =
            next_within(&mut stream, silence.as_mut(), silence_limit).await
        {
            let batch = match result {
                Ok(batch) => batch,
                Err(e) => return StreamResult::Error(e),
            };
            on_batch(&batch);
            if let Some(load) = &batch.load {
                silence_limit = silence_timeout;
                on_load(&batch, load, received_at, sent_by);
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
        mut stream: TrackedStream<impl Stream<Item = Result<KvEventBatch, tonic::Status>> + Unpin>,
        runtime: Option<&WorkerRuntime>,
        worker_url: &str,
        sink: &S,
        id: S::Id,
        snapshot: &mut Option<SnapshotProgress>,
        silence_timeout: Option<Duration>,
        mut on_batch: impl FnMut(u16, &KvEventBatch),
        mut on_load: impl FnMut(&KvEventBatch, &EngineLoad, Instant, Instant),
    ) -> StreamResult {
        let mut misfit_rank_said = false;
        let mut silence = std::pin::pin!(tokio::time::sleep(
            silence_timeout.unwrap_or(STREAM_SILENCE_TIMEOUT)
        ));
        let mut silence_limit = None;
        while let Some((result, received_at, sent_by)) =
            next_within(&mut stream, silence.as_mut(), silence_limit).await
        {
            let batch = match result {
                Ok(batch) => batch,
                Err(e) => return StreamResult::Error(e),
            };
            if let Some(load) = &batch.load {
                silence_limit = silence_timeout;
                on_load(&batch, load, received_at, sent_by);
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
            let mut opens_snapshot = false;
            if let Some(chunk) = &batch.snapshot {
                match count_snapshot_chunk(snapshot, chunk) {
                    Ok(true) => {
                        opens_snapshot = true;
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
            } else if let Some(expected) = *snapshot {
                *snapshot = None;
                return StreamResult::MalformedSnapshot(SnapshotMismatch::NonSnapshotBatch {
                    expected,
                    sequence: batch.sequence_number,
                });
            }
            match admit_batch(sink, id, rank, &batch, opens_snapshot) {
                BatchOutcome::Applied => {
                    on_batch(rank, &batch);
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
        publisher_incarnation: batch.publisher_incarnation,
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
/// section of the runtime: one per event, named block, and stored token id.
/// Past this count, queued tasks move to another thread while `admit` runs.
/// A clear is past any count: it does not name the blocks it drops.
const BLOCKING_ADMIT_STEPS: usize = 32_768;

fn takes_more_steps_than(batch: &KvEventBatch, limit: usize) -> bool {
    let mut steps = 0_usize;
    batch.events.iter().any(|event| {
        steps = steps.saturating_add(1);
        match &event.data {
            Some(kv_cache_event::Data::Stored(stored)) => {
                steps = steps.saturating_add(stored.blocks.len());
                if steps > limit {
                    return true;
                }
                stored.blocks.iter().any(|block| {
                    steps = steps.saturating_add(block.token_ids.len());
                    steps > limit
                })
            }
            Some(kv_cache_event::Data::Removed(removed)) => {
                steps = steps.saturating_add(removed.block_hashes.len());
                steps > limit
            }
            Some(kv_cache_event::Data::Cleared(_)) => true,
            None => steps > limit,
        }
    })
}

/// `block_in_place` is used only on a multi-thread runtime, where this loop runs as a spawned task;
/// a single-thread runtime runs `call` in place.
fn in_blocking_section<T>(call: impl FnOnce() -> T) -> T {
    use tokio::runtime::{Handle, RuntimeFlavor};

    let multi_thread = Handle::try_current()
        .is_ok_and(|runtime| runtime.runtime_flavor() == RuntimeFlavor::MultiThread);
    if multi_thread {
        tokio::task::block_in_place(call)
    } else {
        call()
    }
}

/// A batch that opens a snapshot resyncs the sink first: either call may drop the stream's blocks.
fn admit_batch<S: KvEventSink<Batch = KvEventBatch>>(
    sink: &S,
    id: S::Id,
    rank: u16,
    batch: &KvEventBatch,
    opens_snapshot: bool,
) -> BatchOutcome {
    let facts = batch_facts(batch);
    let admit = || {
        if opens_snapshot {
            sink.resync(id, None, ResyncReason::Snapshot);
        }
        sink.admit(id, rank, facts, batch)
    };
    if opens_snapshot || takes_more_steps_than(batch, BLOCKING_ADMIT_STEPS) {
        in_blocking_section(admit)
    } else {
        admit()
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
        expected => Err(SnapshotMismatch::Chunk {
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
    mod offload_tests;
    mod silence_tests;

    use std::sync::{mpsc as std_mpsc, Mutex};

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
        worker::{ProfileOptions, RuntimeType, WorkerLoadResponse, WorkerStatus, WorkerType},
    };

    const URL: &str = "grpc://w1:9000";

    async fn subscribe_with_deadline(
        backend_client: &dyn EngineConnection,
        cursor: (u64, u64),
        kind: SubscriptionKind,
        dp_rank: Option<usize>,
        wake: Option<&Arc<tokio::sync::Notify>>,
        shutdown_rx: &mut oneshot::Receiver<()>,
        deadline: Duration,
    ) -> Subscribed {
        subscribe_with_resync(
            backend_client,
            cursor,
            kind,
            dp_rank,
            wake,
            shutdown_rx,
            None,
            deadline,
        )
        .await
    }

    impl Rounds {
        async fn drain_stream<S: KvEventSink<Batch = KvEventBatch>>(
            sub: &WorkerSubscription<'_, S>,
            stream: impl Stream<Item = Result<KvEventBatch, Status>> + Unpin,
            opened_at: Instant,
            snapshot: &mut Option<SnapshotProgress>,
            shutdown_rx: &mut oneshot::Receiver<()>,
        ) -> Drained {
            Self::drain_stream_resync(sub, stream, opened_at, snapshot, shutdown_rx, None).await
        }
    }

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

    /// Backoff step doubles to the cap, draws each wait in `[step / 2, step]`,
    /// and returns to the initial step on reset.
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

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn the_subscribe_call_ends_at_its_deadline_a_contact_or_the_removal() {
        let (worker, client) = connected(Script::Hang);
        let wake = worker.runtime_state().map(|state| state.contact_wake());
        let (_keep, mut shutdown_rx) = oneshot::channel::<()>();

        let Subscribed::Refused(status) = subscribe_with_deadline(
            client.as_ref(),
            (0, 0),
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
                (0, 0),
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
                (0, 0),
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
            (0, 0),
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
            let sink = Arc::new(Said::default());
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
                incarnation: AtomicU64::new(0),
            };
            let mut snapshot = None;
            let (shutdown_tx, mut shutdown_rx) = oneshot::channel::<()>();
            let Subscribed::Stream(stream) = subscribe_with_deadline(
                client.as_ref(),
                (0, 0),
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
                Rounds::drain_stream(
                    &sub,
                    stream,
                    Instant::now(),
                    &mut snapshot,
                    &mut shutdown_rx,
                ),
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
            incarnation: AtomicU64::new(0),
        };
        let mut snapshot = None;
        let (_keep, mut shutdown_rx) = oneshot::channel::<()>();
        let Subscribed::Stream(stream) = subscribe_with_deadline(
            client.as_ref(),
            (0, 0),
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
            Rounds::drain_stream(
                &sub,
                stream,
                Instant::now(),
                &mut snapshot,
                &mut shutdown_rx,
            ),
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
            let sink = Arc::new(Said::default());
            let sub = WorkerSubscription {
                worker: &worker,
                worker_url: worker.url(),
                roster: EngineRoster::single_cell(&worker),
                role: Role::Index { sink: &sink, id: 7 },
                model_id: "m",
                load_sink: None,
                wake: None,
                avail: &parking_lot::Mutex::new(()),
                incarnation: AtomicU64::new(0),
            };
            let (_keep, mut shutdown_rx) = oneshot::channel();
            let Subscribed::Stream(stream) = subscribe_with_deadline(
                client.as_ref(),
                (0, 0),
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
                Rounds::drain_stream(
                    &sub,
                    stream,
                    Instant::now(),
                    &mut snapshot,
                    &mut shutdown_rx,
                ),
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

    /// A stream failing on its first message doubles its backoff step (each wait
    /// jittered in `[step / 2, step]`), ignores its own subscribe response as a
    /// wake, and counts the error; delays are read from retry logs, not gaps.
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
        // Each gap is at least its logged jittered delay (load only stretches gaps);
        // a resetting backoff stays <= 100 ms and fails by the third wait (>= 200 ms).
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

    /// A contact wake from worker state cuts backoff to the floor: without a
    /// wake no connect arrives before its step's jitter floor, regardless of
    /// host load, so an earlier connect proves the wake took effect.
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
        // Lower bound per round without a contact wake: no stream delivers a
        // batch, so step doubles each round and each wait is at least step / 2.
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

    fn said_subscription<'a, S: KvEventSink<Id = u8>>(
        worker: &'a Arc<dyn Worker>,
        sink: &'a Arc<S>,
        avail: &'a parking_lot::Mutex<()>,
    ) -> WorkerSubscription<'a, S> {
        WorkerSubscription {
            worker,
            worker_url: worker.url(),
            roster: EngineRoster::single_cell(worker),
            role: Role::Index { sink, id: 7 },
            model_id: "m",
            load_sink: None,
            wake: None,
            avail,
            incarnation: AtomicU64::new(0),
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_round_subscribes_from_the_sinks_cursor() {
        let (worker, engine) = connected(Script::Hang);
        let sink = Arc::new(Said {
            applied: 41,
            ..Said::default()
        });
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
        ) -> Result<Arc<dyn EngineConnection>, crate::worker::EngineConnectError> {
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
        let sink = Arc::new(Said::default());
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
            let sink = Arc::new(Said::default());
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
        let sink = Arc::new(Said::default());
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
        let sink = Arc::new(Said::default());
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

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_non_snapshot_batch_during_an_open_snapshot_abandons_and_reconnects_from_zero() {
        use super::super::stats::KV_RESYNC_REASONS;

        #[derive(Default)]
        struct CursorSink {
            calls: Mutex<Vec<String>>,
            applied: AtomicU64,
        }

        impl CursorSink {
            fn calls(&self) -> Vec<String> {
                self.calls.lock().unwrap().clone()
            }
        }

        impl KvEventSink for CursorSink {
            type Batch = KvEventBatch;
            type Id = u8;

            fn admit(
                &self,
                id: u8,
                rank: u16,
                facts: BatchFacts,
                _: &KvEventBatch,
            ) -> BatchOutcome {
                let chunk = if facts.snapshot.is_some() {
                    " chunk"
                } else {
                    ""
                };
                self.applied.store(facts.sequence, Ordering::Relaxed);
                self.calls.lock().unwrap().push(format!(
                    "admit {id} rank {rank} seq {}{chunk}",
                    facts.sequence
                ));
                BatchOutcome::Applied
            }

            fn reconnected(&self, id: u8) {
                self.calls.lock().unwrap().push(format!("reconnected {id}"));
            }

            fn resync(&self, id: u8, rank: Option<u16>, reason: ResyncReason) {
                self.applied.store(0, Ordering::Relaxed);
                self.calls
                    .lock()
                    .unwrap()
                    .push(format!("resync {id} {rank:?} {}", reason.as_str()));
            }

            fn cursor(&self, id: u8, rank: u16) -> Option<KvCursor> {
                self.calls
                    .lock()
                    .unwrap()
                    .push(format!("cursor {id} rank {rank}"));
                Some(KvCursor {
                    applied: self.applied.load(Ordering::Relaxed),
                    ..KvCursor::default()
                })
            }

            fn removed(&self, id: u8) {
                self.calls.lock().unwrap().push(format!("removed {id}"));
            }

            fn block_size(&self, _: &str) -> Option<u32> {
                None
            }

            fn set_block_size(&self, _: &str, _: u32) {}
        }

        let chunk = |sequence_number, index, count| KvEventBatch {
            sequence_number,
            snapshot: Some(KvSnapshotChunk {
                index,
                count,
                ..Default::default()
            }),
            ..Default::default()
        };
        let live = |sequence_number| KvEventBatch {
            sequence_number,
            ..stored_batch(&[(sequence_number as i64, 16)])
        };
        let script = Script::Sequence(vec![
            Script::Stream(vec![
                Ok(KvEventBatch {
                    publisher_incarnation: 77,
                    ..chunk(6, 0, 2)
                }),
                Ok(KvEventBatch {
                    publisher_incarnation: 88,
                    ..live(7)
                }),
                Ok(live(8)),
            ]),
            Script::Stream(vec![Ok(chunk(10, 0, 2)), Ok(chunk(11, 1, 2)), Ok(live(12))]),
        ]);
        let (worker, engine) = connected(script);
        let sink = Arc::new(CursorSink::default());
        let avail = parking_lot::Mutex::new(());
        let sub = WorkerSubscription {
            worker: &worker,
            worker_url: worker.url(),
            roster: EngineRoster::single_cell(&worker),
            role: Role::Index { sink: &sink, id: 7 },
            model_id: "m",
            load_sink: None,
            wake: None,
            avail: &avail,
            incarnation: AtomicU64::new(0),
        };
        let (_keep, mut shutdown_rx) = oneshot::channel::<()>();
        let mut backoff = Backoff::new();
        backoff.grow();
        let grown_step = backoff.step_ms();
        let grown_delay = backoff.delay_ms();

        let round1 = Rounds::subscription_round(&sub, &mut backoff, &mut shutdown_rx).await;
        let said1: Vec<String> = sink
            .calls()
            .into_iter()
            .filter(|call| !call.starts_with("cursor"))
            .collect();
        assert_eq!(
            said1,
            [
                "reconnected 7",
                "resync 7 None snapshot",
                "admit 7 rank 0 seq 6 chunk",
                "resync 7 None snapshot_abandoned",
            ]
        );
        assert!(matches!(round1, Round::Backoff));
        assert_eq!(backoff.step_ms(), grown_step);
        assert_eq!(backoff.delay_ms(), grown_delay);
        let abandoned_slot = KV_RESYNC_REASONS
            .iter()
            .position(|&r| r == ResyncReason::SnapshotAbandoned)
            .expect("snapshot_abandoned slot");
        assert_eq!(
            worker
                .runtime_state()
                .unwrap()
                .kv_event_totals()
                .unwrap()
                .resyncs[abandoned_slot],
            1
        );

        let round2 = Rounds::subscription_round(&sub, &mut backoff, &mut shutdown_rx).await;
        let calls = engine.calls();
        assert_eq!(calls.len(), 2);
        assert_eq!(
            (
                calls[1].0.start_sequence_number,
                calls[1].0.publisher_incarnation,
            ),
            (0, 77)
        );
        assert!(matches!(round2, Round::Backoff));
        assert_eq!(backoff.step_ms(), INITIAL_RECONNECT_DELAY_MS);
        assert!(
            (INITIAL_RECONNECT_DELAY_MS / 2..=INITIAL_RECONNECT_DELAY_MS)
                .contains(&backoff.delay_ms()),
            "reset wait {} out of initial bounds",
            backoff.delay_ms()
        );
        let said2: Vec<String> = sink
            .calls()
            .into_iter()
            .filter(|call| !call.starts_with("cursor"))
            .collect();
        assert_eq!(
            said2,
            [
                "reconnected 7",
                "resync 7 None snapshot",
                "admit 7 rank 0 seq 6 chunk",
                "resync 7 None snapshot_abandoned",
                "reconnected 7",
                "resync 7 None snapshot",
                "admit 7 rank 0 seq 10 chunk",
                "admit 7 rank 0 seq 11 chunk",
                "admit 7 rank 0 seq 12",
            ]
        );
        assert_eq!(
            worker
                .runtime_state()
                .unwrap()
                .kv_event_totals()
                .unwrap()
                .resyncs[abandoned_slot],
            1
        );

        let (open_worker, _open_engine) =
            connected(Script::StreamOpen(vec![Ok(chunk(6, 0, 2)), Ok(live(7))]));
        let open_sink = Arc::new(CursorSink::default());
        let open_avail = parking_lot::Mutex::new(());
        let open_sub = WorkerSubscription {
            worker: &open_worker,
            worker_url: open_worker.url(),
            roster: EngineRoster::single_cell(&open_worker),
            role: Role::Index {
                sink: &open_sink,
                id: 7,
            },
            model_id: "m",
            load_sink: None,
            wake: None,
            avail: &open_avail,
            incarnation: AtomicU64::new(0),
        };
        let mut open_backoff = Backoff::new();
        let open_round = tokio::time::timeout(
            Duration::from_secs(5),
            Rounds::subscription_round(&open_sub, &mut open_backoff, &mut shutdown_rx),
        )
        .await
        .expect("mid-snapshot live batch must end an open stream immediately");
        assert!(matches!(open_round, Round::Backoff));
        let open_said: Vec<String> = open_sink
            .calls()
            .into_iter()
            .filter(|call| !call.starts_with("cursor"))
            .collect();
        assert_eq!(
            open_said,
            [
                "reconnected 7",
                "resync 7 None snapshot",
                "admit 7 rank 0 seq 6 chunk",
                "resync 7 None snapshot_abandoned",
            ]
        );
        assert_eq!(
            open_worker
                .runtime_state()
                .unwrap()
                .kv_event_totals()
                .unwrap()
                .resyncs[abandoned_slot],
            1
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_load_only_heartbeat_during_an_open_snapshot_does_not_abandon_it() {
        use super::super::stats::KV_RESYNC_REASONS;

        #[derive(Default)]
        struct RecordedLoads(Mutex<Vec<(i32, u32)>>);

        impl PushedLoadSink for RecordedLoads {
            fn push_load(
                self: Arc<Self>,
                _: &Arc<dyn Worker>,
                dp_rank: i32,
                record: &EngineLoad,
                _: Instant,
            ) {
                self.0
                    .lock()
                    .unwrap()
                    .push((dp_rank, record.running_requests));
            }

            fn stream_connected(&self, _: &Arc<dyn Worker>) {}
        }

        let chunk = |sequence_number, index| KvEventBatch {
            sequence_number,
            snapshot: Some(KvSnapshotChunk {
                index,
                count: 2,
                ..Default::default()
            }),
            ..Default::default()
        };
        let heartbeat = KvEventBatch {
            sequence_number: 6,
            dp_rank: Some(0),
            load: Some(EngineLoad {
                running_requests: 4,
                load_only: true,
                ..Default::default()
            }),
            ..Default::default()
        };
        let live = KvEventBatch {
            sequence_number: 8,
            ..stored_batch(&[(1, 16)])
        };
        let script = vec![Ok(chunk(6, 0)), Ok(heartbeat), Ok(chunk(7, 1)), Ok(live)];
        let (worker, _engine) = connected(Script::Stream(script));
        let sink = Arc::new(Said::default());
        let loads = Arc::new(RecordedLoads::default());
        let weak_loads: Weak<dyn PushedLoadSink> =
            Arc::downgrade(&loads) as Weak<dyn PushedLoadSink>;
        let avail = parking_lot::Mutex::new(());
        let sub = WorkerSubscription {
            worker: &worker,
            worker_url: worker.url(),
            roster: EngineRoster::single_cell(&worker),
            role: Role::Index { sink: &sink, id: 7 },
            model_id: "m",
            load_sink: Some(&weak_loads),
            wake: None,
            avail: &avail,
            incarnation: AtomicU64::new(0),
        };
        let (_keep, mut shutdown_rx) = oneshot::channel::<()>();
        let mut backoff = Backoff::new();
        backoff.grow();

        let round = Rounds::subscription_round(&sub, &mut backoff, &mut shutdown_rx).await;
        assert!(matches!(round, Round::Backoff));
        assert_eq!(backoff.step_ms(), INITIAL_RECONNECT_DELAY_MS);
        assert!(
            (INITIAL_RECONNECT_DELAY_MS / 2..=INITIAL_RECONNECT_DELAY_MS)
                .contains(&backoff.delay_ms()),
            "reset wait {} out of initial bounds",
            backoff.delay_ms()
        );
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
                "admit 7 rank 0 seq 8",
            ]
        );
        assert_eq!(*loads.0.lock().unwrap(), vec![(0, 4)]);
        let totals = worker.runtime_state().unwrap().kv_event_totals().unwrap();
        assert_eq!(totals.batches[KvBatchDisposition::LoadOnly as usize], 1);
        let abandoned_slot = KV_RESYNC_REASONS
            .iter()
            .position(|&r| r == ResyncReason::SnapshotAbandoned)
            .expect("snapshot_abandoned slot");
        assert_eq!(totals.resyncs[abandoned_slot], 0);
    }

    /// A subscribe call the engine refuses as out of range is an expired
    /// replay cursor: the collector says so to the sink, starts the backoff
    /// over and subscribes again at once.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn an_expired_cursor_is_said_to_the_sink_and_retried_at_once() {
        let expired = Status::out_of_range("the replay cursor expired");
        let (worker, _engine) = connected(Script::Refuse(expired));
        let sink = Arc::new(Said::default());
        let avail = parking_lot::Mutex::new(());
        let sub = said_subscription(&worker, &sink, &avail);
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
        let sink = Arc::new(Said::default());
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
        let sink = Arc::new(Said::default());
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

    fn one_event_batch_with_tokens(
        blocks: usize,
        tokens_per_block: usize,
        snapshot: bool,
    ) -> KvEventBatch {
        let block = common::KvBlock {
            token_ids: vec![1; tokens_per_block],
            ..Default::default()
        };
        KvEventBatch {
            sequence_number: 1,
            events: vec![common::KvCacheEvent {
                event_id: 1,
                data: Some(kv_cache_event::Data::Stored(common::KvBlocksStored {
                    blocks: vec![block; blocks],
                    ..Default::default()
                })),
            }],
            snapshot: snapshot.then_some(KvSnapshotChunk {
                index: 1,
                count: 2,
                blocks: blocks as u64,
                unknown_before: 0,
            }),
            ..Default::default()
        }
    }

    /// One batch of one stored event that names `blocks` tokenless blocks.
    fn one_event_batch(blocks: usize) -> KvEventBatch {
        one_event_batch_with_tokens(blocks, 0, false)
    }

    /// The event stream `client` answers a subscription with.
    async fn event_stream(client: &ScriptedEngine) -> LoadRecordStream {
        let (_leave, mut leaving) = oneshot::channel::<()>();
        let Subscribed::Stream(stream) = subscribe_with_deadline(
            client,
            (0, 0),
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

    /// The snapshot a stream has open when `batch` arrives: one for a chunk past the first.
    fn open_before(batch: &KvEventBatch) -> Option<SnapshotProgress> {
        let chunk = batch.snapshot.as_ref().filter(|chunk| chunk.index > 0)?;
        Some(SnapshotProgress {
            count: chunk.count,
            next_index: chunk.index,
        })
    }

    /// Steps of a tokenless batch: its events and stored or removed blocks.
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

        let removed_only = KvEventBatch {
            sequence_number: 2,
            events: vec![common::KvCacheEvent {
                event_id: 1,
                data: Some(kv_cache_event::Data::Removed(common::KvBlocksRemoved {
                    block_hashes: vec![1, 2],
                    ..Default::default()
                })),
            }],
            ..Default::default()
        };
        assert!(takes_more_steps_than(&removed_only, 1));
        assert!(takes_more_steps_than(&removed_only, 2));
        assert!(!takes_more_steps_than(&removed_only, 3));
    }

    #[test]
    fn the_steps_of_a_batch_include_stored_token_ids() {
        let mut batch = KvEventBatch {
            sequence_number: 1,
            events: vec![
                common::KvCacheEvent {
                    event_id: 1,
                    data: Some(kv_cache_event::Data::Stored(common::KvBlocksStored {
                        blocks: vec![
                            common::KvBlock {
                                token_ids: vec![1, 2, 3],
                                ..Default::default()
                            },
                            common::KvBlock {
                                token_ids: vec![4, 5],
                                ..Default::default()
                            },
                            common::KvBlock::default(),
                        ],
                        ..Default::default()
                    })),
                },
                common::KvCacheEvent {
                    event_id: 2,
                    data: Some(kv_cache_event::Data::Removed(common::KvBlocksRemoved {
                        block_hashes: vec![6, 7],
                        ..Default::default()
                    })),
                },
                common::KvCacheEvent {
                    event_id: 3,
                    data: Some(kv_cache_event::Data::Stored(
                        common::KvBlocksStored::default(),
                    )),
                },
            ],
            ..Default::default()
        };
        // Three events, three stored blocks, five token ids, two removed blocks = 13 steps.
        assert!(takes_more_steps_than(&batch, 12));
        assert!(!takes_more_steps_than(&batch, 13));

        batch.events.push(common::KvCacheEvent {
            event_id: 4,
            data: Some(kv_cache_event::Data::Stored(
                common::KvBlocksStored::default(),
            )),
        });
        assert!(takes_more_steps_than(&batch, 13));
        assert!(!takes_more_steps_than(&batch, 14));

        let small_live = one_event_batch_with_tokens(8, 16, false);
        assert!(!takes_more_steps_than(&small_live, BLOCKING_ADMIT_STEPS));

        let wide_chunk = one_event_batch_with_tokens(32, 1_152, true);
        assert!(takes_more_steps_than(&wide_chunk, BLOCKING_ADMIT_STEPS));

        // Exact token boundary on one stored event with one block (1 + 1 + tokens).
        let at_limit = one_event_batch_with_tokens(1, BLOCKING_ADMIT_STEPS - 2, true);
        let past_limit = one_event_batch_with_tokens(1, BLOCKING_ADMIT_STEPS - 1, true);
        assert!(!takes_more_steps_than(&at_limit, BLOCKING_ADMIT_STEPS));
        assert!(takes_more_steps_than(&past_limit, BLOCKING_ADMIT_STEPS));
    }

    /// A batch past [`BLOCKING_ADMIT_STEPS`] is admitted in a blocking
    /// section: on a runtime of one worker thread a task runs while the sink
    /// holds the call. A batch at the count is admitted in place, and no
    /// task runs meanwhile.
    #[tokio::test(flavor = "multi_thread", worker_threads = 1)]
    async fn a_task_runs_while_a_batch_past_the_count_is_admitted() {
        // An event is one step and each of its blocks one more.
        for (blocks, wait, meanwhile) in [
            (BLOCKING_ADMIT_STEPS - 1, Duration::from_millis(100), false),
            (BLOCKING_ADMIT_STEPS, Duration::from_secs(10), true),
        ] {
            let calls = offload_tests::probed_calls(one_event_batch(blocks), wait).await;
            assert_eq!(calls, [("admit", meanwhile)], "{blocks} blocks");
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 1)]
    async fn batch_admission_path_for_live_block_heavy_and_token_heavy_batches() {
        let cases = [
            (
                "small live batch (8 blocks x 16 tokens)",
                one_event_batch_with_tokens(8, 16, false),
                Duration::from_millis(100),
                false,
            ),
            (
                "snapshot chunk heavy in blocks",
                one_event_batch_with_tokens(BLOCKING_ADMIT_STEPS, 0, true),
                Duration::from_secs(10),
                true,
            ),
            (
                "snapshot chunk at exact token limit (1 block x limit-2 tokens)",
                one_event_batch_with_tokens(1, BLOCKING_ADMIT_STEPS - 2, true),
                Duration::from_millis(100),
                false,
            ),
            (
                "snapshot chunk heavy in tokens (32 blocks x 1,152 tokens)",
                one_event_batch_with_tokens(32, 1_152, true),
                Duration::from_secs(10),
                true,
            ),
            (
                "snapshot chunk just past token limit (1 block x limit-1 tokens)",
                one_event_batch_with_tokens(1, BLOCKING_ADMIT_STEPS - 1, true),
                Duration::from_secs(10),
                true,
            ),
        ];

        for (label, batch, wait, expected_off_thread) in cases {
            let calls = offload_tests::probed_calls(batch, wait).await;
            assert_eq!(calls, [("admit", expected_off_thread)], "{label}");
        }
    }

    #[tokio::test]
    async fn a_runtime_of_one_thread_admits_a_batch_past_the_count_in_place() {
        let batch = one_event_batch(BLOCKING_ADMIT_STEPS);
        let (_worker, client) = connected(Script::Stream(vec![Ok(batch)]));
        let stream = event_stream(&client).await;
        let sink = Said::default();
        let ended = Rounds::process_stream(
            TrackedStream::new(stream, true, Instant::now()),
            None,
            URL,
            &sink,
            7,
            &mut None,
            Some(STREAM_SILENCE_TIMEOUT),
            |_, _| {},
            |_, _, _, _| {},
        )
        .await;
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
        let sink = Arc::new(Said::default());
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
        let mismatch = |expected, index, count| SnapshotMismatch::Chunk {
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
                    (0, 0),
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
                            TrackedStream::new(stream, true, Instant::now()),
                            None,
                            URL,
                            &sink,
                            7,
                            &mut snapshot,
                            Some(STREAM_SILENCE_TIMEOUT),
                            |_, _| taken.set(taken.get() + 1),
                            |_, _, _, _| {},
                        );
                        most_in_a_poll(drain, &taken).await
                    }
                    SubscriptionKind::Loads => {
                        let drain = Rounds::process_records(
                            TrackedStream::new(stream, true, Instant::now()),
                            None,
                            URL,
                            Some(STREAM_SILENCE_TIMEOUT),
                            |_| taken.set(taken.get() + 1),
                            |_, _, _, _| {},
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
            ) -> Result<Arc<dyn EngineConnection>, crate::worker::EngineConnectError> {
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
            incarnation: AtomicU64::new(0),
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
            incarnation: AtomicU64::new(0),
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
            incarnation: AtomicU64::new(0),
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
            incarnation: AtomicU64::new(0),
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
            incarnation: AtomicU64::new(0),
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
            let now = Instant::now();
            Rounds::forward_record(&sub, &batch, &load, now, now);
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
            incarnation: AtomicU64::new(0),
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
        let shared_at = Instant::now();
        Rounds::forward_record(&mixed_sub, &batch, &load, shared_at, shared_at);
        let negative = KvEventBatch {
            sequence_number: 3,
            dp_rank: Some(-1),
            load: Some(load.clone()),
            ..Default::default()
        };
        Rounds::forward_record(&mixed_sub, &negative, &load, shared_at, shared_at);
        let pushed = shared.0.lock().expect("timestamp lock");
        assert_eq!(pushed.len(), 2);
        assert_eq!(pushed[0].0, workers[1].url());
        assert_eq!(pushed[1].0, unpinned.url());
        assert_eq!(pushed[0].1, pushed[1].1);
    }

    #[tokio::test]
    async fn primary_load_record_reporting_continued_silence_keeps_wedged_with_deferred_token_progress(
    ) {
        let registry = Arc::new(WorkerRegistry::new());
        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::new(LoadReaders::Blind),
            1,
            false,
            false,
        ));
        let build = |url: &str| -> Arc<dyn Worker> {
            let w: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new(url)
                    .connection_mode(ConnectionMode::Grpc)
                    .health_config(no_health_check())
                    .build(),
            );
            w.set_status(WorkerStatus::Ready);
            registry.register(Arc::clone(&w)).expect("register worker");
            w
        };
        let sink: Weak<dyn PushedLoadSink> = Arc::downgrade(&monitor) as Weak<dyn PushedLoadSink>;

        let w = build("grpc://w-primary-load-silence:9000");
        let rt = w.runtime_state().unwrap();
        let (fail_resume_tx, fail_thread) =
            liveness::tests::defer_token_behind_queued_disconnect(&w);
        let avail = parking_lot::Mutex::new(());
        let sub = WorkerSubscription {
            worker: &w,
            worker_url: w.url(),
            roster: Arc::new(ArcSwap::from_pointee(EngineRoster::from_workers(&[
                Arc::clone(&w),
            ]))),
            role: Role::<Said>::Loads,
            model_id: "m",
            load_sink: Some(&sink),
            wake: None,
            avail: &avail,
            incarnation: AtomicU64::new(0),
        };
        let stalled_load = EngineLoad {
            running_requests: 1,
            engine_silence_ms: Some(5_000),
            engine_reports_steps: Some(true),
            prefill_pending_tokens: Some(156_752),
            load_only: true,
            ..Default::default()
        };
        let batch = KvEventBatch {
            sequence_number: 1,
            dp_rank: Some(0),
            load: Some(stalled_load.clone()),
            ..Default::default()
        };
        let now = Instant::now();
        Rounds::forward_record(&sub, &batch, &stalled_load, now, now);

        assert_eq!(
            w.stall_reason(),
            Some(StallReason::Wedged),
            "primary load record reporting continued silence must not clear Wedged via deferred progress"
        );
        assert!(rt.engine_stalled());
        assert!(!w.published_available());
        assert!(!w.is_available());

        fail_resume_tx.send(()).unwrap();
        fail_thread.join().unwrap();
        assert_eq!(w.stall_reason(), Some(StallReason::Wedged));
        assert!(rt.engine_stalled());
        assert!(!rt.transport_failure_pending());
        assert!(!w.published_available());
        assert!(!w.is_available());

        let healthy = build("grpc://w-primary-load-healthy:9000");
        let healthy_rt = healthy.runtime_state().unwrap();
        let (fail_resume_tx, fail_thread) =
            liveness::tests::defer_token_behind_queued_disconnect(&healthy);
        let sub_healthy = WorkerSubscription {
            worker: &healthy,
            worker_url: healthy.url(),
            roster: Arc::new(ArcSwap::from_pointee(EngineRoster::from_workers(&[
                Arc::clone(&healthy),
            ]))),
            role: Role::<Said>::Loads,
            model_id: "m",
            load_sink: Some(&sink),
            wake: None,
            avail: &avail,
            incarnation: AtomicU64::new(0),
        };
        let healthy_load = EngineLoad {
            running_requests: 1,
            engine_silence_ms: Some(0),
            engine_reports_steps: Some(true),
            prefill_pending_tokens: Some(156_752),
            load_only: true,
            ..Default::default()
        };
        let healthy_batch = KvEventBatch {
            sequence_number: 1,
            dp_rank: Some(0),
            load: Some(healthy_load.clone()),
            ..Default::default()
        };
        let now = Instant::now();
        Rounds::forward_record(&sub_healthy, &healthy_batch, &healthy_load, now, now);

        assert_eq!(healthy.stall_reason(), None);
        assert!(!healthy_rt.engine_stalled());
        assert!(healthy.published_available());
        assert!(healthy.is_available());

        fail_resume_tx.send(()).unwrap();
        fail_thread.join().unwrap();
        assert_eq!(healthy.stall_reason(), None);
        assert!(!healthy_rt.transport_failure_pending());
        assert!(healthy.published_available());
        assert!(healthy.is_available());
    }

    #[tokio::test]
    async fn stalled_sibling_load_record_preserves_wedged_and_no_runtime_unreachable() {
        use crate::test_support::without_runtime_state;

        let registry = Arc::new(WorkerRegistry::new());
        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::new(LoadReaders::Blind),
            1,
            false,
            false,
        ));
        let build = |url: &str| -> Arc<dyn Worker> {
            let w: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new(url)
                    .connection_mode(ConnectionMode::Grpc)
                    .health_config(no_health_check())
                    .build(),
            );
            w.set_status(WorkerStatus::Ready);
            registry.register(Arc::clone(&w)).expect("register worker");
            w
        };
        let sink: Weak<dyn PushedLoadSink> = Arc::downgrade(&monitor) as Weak<dyn PushedLoadSink>;
        let carrier = build("grpc://w-sib-carrier:9000");
        let avail = parking_lot::Mutex::new(());
        let stalled_load = EngineLoad {
            running_requests: 1,
            engine_silence_ms: Some(5_000),
            engine_reports_steps: Some(true),
            prefill_pending_tokens: Some(156_752),
            load_only: true,
            ..Default::default()
        };
        let batch = KvEventBatch {
            sequence_number: 1,
            dp_rank: Some(0),
            load: Some(stalled_load.clone()),
            ..Default::default()
        };
        let now = Instant::now();

        let no_rt_inner: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://w-sib-no-rt:9000")
                .connection_mode(ConnectionMode::Grpc)
                .health_config(no_health_check())
                .build(),
        );
        no_rt_inner.set_stall(Some(StallReason::Unreachable));
        let no_rt = without_runtime_state(no_rt_inner);
        let sub_no_rt = WorkerSubscription {
            worker: &carrier,
            worker_url: carrier.url(),
            roster: Arc::new(ArcSwap::from_pointee(EngineRoster::from_workers(&[
                Arc::clone(&no_rt),
            ]))),
            role: Role::<Said>::Loads,
            model_id: "m",
            load_sink: None,
            wake: None,
            avail: &avail,
            incarnation: AtomicU64::new(0),
        };
        Rounds::forward_record(&sub_no_rt, &batch, &stalled_load, now, now);
        assert_eq!(
            no_rt.stall_reason(),
            Some(StallReason::Unreachable),
            "stalled sibling record without runtime must not clear Unreachable"
        );

        let sub_no_rt_primary = WorkerSubscription {
            worker: &no_rt,
            worker_url: no_rt.url(),
            roster: Arc::new(ArcSwap::from_pointee(EngineRoster::from_workers(&[
                Arc::clone(&no_rt),
            ]))),
            role: Role::<Said>::Loads,
            model_id: "m",
            load_sink: None,
            wake: None,
            avail: &avail,
            incarnation: AtomicU64::new(0),
        };
        Rounds::forward_record(&sub_no_rt_primary, &batch, &stalled_load, now, now);
        assert_eq!(
            no_rt.stall_reason(),
            None,
            "stalled primary record without runtime must still clear Unreachable"
        );

        let member = build("grpc://w-sib-wedged-stale:9000");
        let member_rt = member.runtime_state().unwrap();
        let (fail_resume_tx, fail_thread) =
            liveness::tests::defer_token_behind_queued_disconnect(&member);
        let sub_sib = WorkerSubscription {
            worker: &carrier,
            worker_url: carrier.url(),
            roster: Arc::new(ArcSwap::from_pointee(EngineRoster::from_workers(&[
                Arc::clone(&member),
            ]))),
            role: Role::<Said>::Loads,
            model_id: "m",
            load_sink: Some(&sink),
            wake: None,
            avail: &avail,
            incarnation: AtomicU64::new(0),
        };
        Rounds::forward_record(&sub_sib, &batch, &stalled_load, now, now);
        assert_eq!(
            member.stall_reason(),
            Some(StallReason::Wedged),
            "stalled sibling record must keep Wedged with deferred token progress armed"
        );
        assert!(
            !member_rt.has_deferred_wedged_clear(),
            "stalled sibling record must clear deferred token progress"
        );
        assert!(member_rt.engine_stalled());
        assert!(!member.published_available());
        assert!(!member.is_available());
        liveness::on_contact(&member);
        assert_eq!(
            member.stall_reason(),
            Some(StallReason::Wedged),
            "later primary contact must not readmit after stalled sibling cleared deferred progress"
        );
        fail_resume_tx.send(()).unwrap();
        fail_thread.join().unwrap();
        assert_eq!(member.stall_reason(), Some(StallReason::Wedged));

        let member_fresh = build("grpc://w-sib-wedged-fresh:9000");
        let member_fresh_rt = member_fresh.runtime_state().unwrap();
        let (fail_resume_tx, fail_thread) =
            liveness::tests::defer_token_behind_queued_disconnect(&member_fresh);
        member_fresh_rt.set_last_contact_for_test(liveness::now_ms());
        let sub_sib_fresh = WorkerSubscription {
            worker: &carrier,
            worker_url: carrier.url(),
            roster: Arc::new(ArcSwap::from_pointee(EngineRoster::from_workers(&[
                Arc::clone(&member_fresh),
            ]))),
            role: Role::<Said>::Loads,
            model_id: "m",
            load_sink: Some(&sink),
            wake: None,
            avail: &avail,
            incarnation: AtomicU64::new(0),
        };
        Rounds::forward_record(&sub_sib_fresh, &batch, &stalled_load, now, now);
        assert_eq!(
            member_fresh.stall_reason(),
            Some(StallReason::Wedged),
            "stalled sibling record must not consume deferred progress even when primary contact is recent"
        );
        assert!(!member_fresh_rt.has_deferred_wedged_clear());
        assert!(!member_fresh.published_available());
        assert!(!member_fresh.is_available());
        fail_resume_tx.send(()).unwrap();
        fail_thread.join().unwrap();
        assert_eq!(member_fresh.stall_reason(), Some(StallReason::Wedged));
    }

    #[tokio::test]
    async fn stalled_primary_load_record_rolls_back_provisional_disconnect_without_publishing_availability(
    ) {
        use std::sync::{
            atomic::{AtomicUsize, Ordering},
            mpsc as std_mpsc,
        };

        use crate::{
            health::liveness::tests::{LivenessHook, LIVENESS_HOOK},
            runtime::{
                tests::{ProvisionalStallPoint, PROVISIONAL_STALL_HOOK},
                WorkerReadinessObserver,
            },
        };

        #[derive(Debug)]
        struct AvailObserver {
            worker: Arc<dyn Worker>,
            saw_available: AtomicUsize,
        }

        impl WorkerReadinessObserver for AvailObserver {
            fn on_readiness_changed(&self) {
                if self.worker.published_available() || self.worker.is_available() {
                    self.saw_available.fetch_add(1, Ordering::AcqRel);
                }
            }
        }

        let registry = Arc::new(WorkerRegistry::new());
        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::new(LoadReaders::Blind),
            1,
            false,
            false,
        ));
        let sink: Weak<dyn PushedLoadSink> = Arc::downgrade(&monitor) as Weak<dyn PushedLoadSink>;
        let w: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://w-provisional-wedged-load:9000")
                .connection_mode(ConnectionMode::Grpc)
                .health_config(no_health_check())
                .build(),
        );
        w.set_status(WorkerStatus::Ready);
        registry.register(Arc::clone(&w)).expect("register worker");
        let rt = w.runtime_state().unwrap();
        rt.set_last_contact_for_test(1);
        w.set_stall(Some(StallReason::Wedged));
        assert!(!w.published_available());
        assert!(!w.is_available());

        let observer = Arc::new(AvailObserver {
            worker: Arc::clone(&w),
            saw_available: AtomicUsize::new(0),
        });
        let _obs = rt
            .register_readiness_observer(Arc::clone(&observer) as Arc<dyn WorkerReadinessObserver>);

        let (paused_tx, paused_rx) = std_mpsc::channel();
        let (resume_tx, resume_rx) = std_mpsc::channel();
        let w_fail = Arc::clone(&w);
        let fail_thread = std::thread::spawn(move || {
            let mut paused_tx = Some(paused_tx);
            let mut resume_rx = Some(resume_rx);
            PROVISIONAL_STALL_HOOK.with(|slot| {
                *slot.borrow_mut() = Some(Box::new(move |point| {
                    if point == ProvisionalStallPoint::BeforeEpochCheck {
                        paused_tx.take().unwrap().send(()).unwrap();
                        resume_rx
                            .take()
                            .unwrap()
                            .recv_timeout(Duration::from_secs(5))
                            .expect("disconnect resumed");
                    }
                }));
            });
            liveness::on_contact_failed(&w_fail, "primary transport");
            PROVISIONAL_STALL_HOOK.with(|slot| *slot.borrow_mut() = None);
        });
        paused_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("disconnect paused at BeforeEpochCheck");

        let (contact_tx, contact_rx) = std_mpsc::channel();
        let w_load = Arc::clone(&w);
        let monitor_load = Arc::clone(&monitor);
        let handle = tokio::runtime::Handle::current();
        let load_thread = std::thread::spawn(move || {
            let _enter = handle.enter();
            let mut contact_tx = Some(contact_tx);
            LIVENESS_HOOK.with(|slot| {
                *slot.borrow_mut() = Some(Box::new(move |point| {
                    if point == LivenessHook::ContactBeforeLivenessLock {
                        if let Some(tx) = contact_tx.take() {
                            let _ = tx.send(());
                        }
                    }
                }));
            });
            let sink: Weak<dyn PushedLoadSink> =
                Arc::downgrade(&monitor_load) as Weak<dyn PushedLoadSink>;
            let avail = parking_lot::Mutex::new(());
            let sub = WorkerSubscription {
                worker: &w_load,
                worker_url: w_load.url(),
                roster: Arc::new(ArcSwap::from_pointee(EngineRoster::from_workers(&[
                    Arc::clone(&w_load),
                ]))),
                role: Role::<Said>::Loads,
                model_id: "m",
                load_sink: Some(&sink),
                wake: None,
                avail: &avail,
                incarnation: AtomicU64::new(0),
            };
            let stalled_load = EngineLoad {
                running_requests: 1,
                engine_silence_ms: Some(5_000),
                engine_reports_steps: Some(true),
                prefill_pending_tokens: Some(156_752),
                load_only: true,
                ..Default::default()
            };
            let batch = KvEventBatch {
                sequence_number: 1,
                dp_rank: Some(0),
                load: Some(stalled_load.clone()),
                ..Default::default()
            };
            let now = Instant::now();
            Rounds::forward_record(&sub, &batch, &stalled_load, now, now);
            LIVENESS_HOOK.with(|slot| *slot.borrow_mut() = None);
        });
        contact_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("load record advanced epoch before liveness lock");
        resume_tx.send(()).unwrap();
        fail_thread.join().unwrap();
        load_thread.join().unwrap();

        assert_eq!(
            w.stall_reason(),
            Some(StallReason::Wedged),
            "stalled primary load record must roll back provisional disconnect and preserve Wedged"
        );
        assert!(rt.engine_stalled());
        assert_eq!(
            observer.saw_available.load(Ordering::Acquire),
            0,
            "stalled primary load record must never publish intermediate availability"
        );
        assert!(!w.published_available());
        assert!(!w.is_available());

        // Same provisional-disconnect interleaving with deferred token progress armed:
        // disconnect rollback must not consume deferred progress before report evaluation.
        let w_def: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://w-provisional-wedged-deferred:9000")
                .connection_mode(ConnectionMode::Grpc)
                .health_config(no_health_check())
                .build(),
        );
        w_def.set_status(WorkerStatus::Ready);
        registry
            .register(Arc::clone(&w_def))
            .expect("register worker");
        let rt_def = w_def.runtime_state().unwrap();
        let obs_def = Arc::new(AvailObserver {
            worker: Arc::clone(&w_def),
            saw_available: AtomicUsize::new(0),
        });
        let (tok_fail_tx, tok_fail_thread) =
            liveness::tests::defer_token_behind_queued_disconnect(&w_def);
        let _obs_def = rt_def
            .register_readiness_observer(Arc::clone(&obs_def) as Arc<dyn WorkerReadinessObserver>);
        let (p2_tx, p2_rx) = std_mpsc::channel();
        let (r2_tx, r2_rx) = std_mpsc::channel();
        let w_def_fail = Arc::clone(&w_def);
        let fail2_thread = std::thread::spawn(move || {
            let mut p2_tx = Some(p2_tx);
            let mut r2_rx = Some(r2_rx);
            PROVISIONAL_STALL_HOOK.with(|slot| {
                *slot.borrow_mut() = Some(Box::new(move |point| {
                    if point == ProvisionalStallPoint::BeforeEpochCheck {
                        p2_tx.take().unwrap().send(()).unwrap();
                        r2_rx
                            .take()
                            .unwrap()
                            .recv_timeout(Duration::from_secs(5))
                            .expect("second disconnect resumed");
                    }
                }));
            });
            liveness::on_contact_failed(&w_def_fail, "primary transport");
            PROVISIONAL_STALL_HOOK.with(|slot| *slot.borrow_mut() = None);
        });
        p2_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("second disconnect paused at BeforeEpochCheck");

        let (c2_tx, c2_rx) = std_mpsc::channel();
        let w_def_load = Arc::clone(&w_def);
        let monitor_def = Arc::clone(&monitor);
        let handle2 = tokio::runtime::Handle::current();
        let load2_thread = std::thread::spawn(move || {
            let _enter = handle2.enter();
            let mut c2_tx = Some(c2_tx);
            LIVENESS_HOOK.with(|slot| {
                *slot.borrow_mut() = Some(Box::new(move |point| {
                    if point == LivenessHook::ContactBeforeLivenessLock {
                        if let Some(tx) = c2_tx.take() {
                            let _ = tx.send(());
                        }
                    }
                }));
            });
            let sink: Weak<dyn PushedLoadSink> =
                Arc::downgrade(&monitor_def) as Weak<dyn PushedLoadSink>;
            let avail = parking_lot::Mutex::new(());
            let sub = WorkerSubscription {
                worker: &w_def_load,
                worker_url: w_def_load.url(),
                roster: Arc::new(ArcSwap::from_pointee(EngineRoster::from_workers(&[
                    Arc::clone(&w_def_load),
                ]))),
                role: Role::<Said>::Loads,
                model_id: "m",
                load_sink: Some(&sink),
                wake: None,
                avail: &avail,
                incarnation: AtomicU64::new(0),
            };
            let stalled_load = EngineLoad {
                running_requests: 1,
                engine_silence_ms: Some(5_000),
                engine_reports_steps: Some(true),
                prefill_pending_tokens: Some(156_752),
                load_only: true,
                ..Default::default()
            };
            let batch = KvEventBatch {
                sequence_number: 1,
                dp_rank: Some(0),
                load: Some(stalled_load.clone()),
                ..Default::default()
            };
            let now = Instant::now();
            Rounds::forward_record(&sub, &batch, &stalled_load, now, now);
            LIVENESS_HOOK.with(|slot| *slot.borrow_mut() = None);
        });
        c2_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("second load record advanced epoch before liveness lock");
        r2_tx.send(()).unwrap();
        fail2_thread.join().unwrap();
        load2_thread.join().unwrap();
        tok_fail_tx.send(()).unwrap();
        tok_fail_thread.join().unwrap();

        assert_eq!(
            w_def.stall_reason(),
            Some(StallReason::Wedged),
            "deferred progress must not readmit during provisional rollback ahead of a stalled report"
        );
        assert!(!rt_def.has_deferred_wedged_clear());
        assert_eq!(obs_def.saw_available.load(Ordering::Acquire), 0);
        assert!(!w_def.published_available());
        assert!(!w_def.is_available());
        let _ = sink;
    }

    #[tokio::test]
    async fn single_stalled_load_record_does_not_invalidate_fresh_token_arriving_after_receipt() {
        use std::sync::mpsc as std_mpsc;

        use crate::health::liveness::tests::{LivenessHook, LIVENESS_HOOK};

        struct PausingSink {
            inner: Arc<dyn PushedLoadSink>,
            entered: Mutex<Option<std_mpsc::Sender<()>>>,
            resume: Mutex<Option<std_mpsc::Receiver<()>>>,
        }

        impl PushedLoadSink for PausingSink {
            fn push_load(
                self: Arc<Self>,
                worker: &Arc<dyn Worker>,
                dp_rank: i32,
                record: &EngineLoad,
                received_at: Instant,
            ) {
                self.push_load_sent_by(worker, dp_rank, record, received_at, received_at);
            }

            fn push_load_sent_by(
                self: Arc<Self>,
                worker: &Arc<dyn Worker>,
                dp_rank: i32,
                record: &EngineLoad,
                received_at: Instant,
                sent_by: Instant,
            ) {
                if let Some(tx) = self.entered.lock().unwrap().take() {
                    tx.send(()).unwrap();
                }
                if let Some(rx) = self.resume.lock().unwrap().take() {
                    rx.recv_timeout(Duration::from_secs(5))
                        .expect("pausing sink resumed");
                }
                Arc::clone(&self.inner).push_load_sent_by(
                    worker,
                    dp_rank,
                    record,
                    received_at,
                    sent_by,
                );
            }

            fn stream_connected(&self, worker: &Arc<dyn Worker>) {
                self.inner.stream_connected(worker);
            }
        }

        let registry = Arc::new(WorkerRegistry::new());
        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::new(LoadReaders::Blind),
            1,
            false,
            false,
        ));
        let w: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://w-single-stall-gen:9000")
                .connection_mode(ConnectionMode::Grpc)
                .health_config(no_health_check())
                .build(),
        );
        w.set_status(WorkerStatus::Ready);
        registry.register(Arc::clone(&w)).expect("register worker");
        let rt = w.runtime_state().unwrap();
        rt.note_engine_stall(true);
        w.set_stall(Some(StallReason::Wedged));

        let (sink_entered_tx, sink_entered_rx) = std_mpsc::channel();
        let (sink_resume_tx, sink_resume_rx) = std_mpsc::channel();
        let pausing: Arc<dyn PushedLoadSink> = Arc::new(PausingSink {
            inner: Arc::clone(&monitor) as Arc<dyn PushedLoadSink>,
            entered: Mutex::new(Some(sink_entered_tx)),
            resume: Mutex::new(Some(sink_resume_rx)),
        });

        let w_load = Arc::clone(&w);
        let pausing_load = Arc::clone(&pausing);
        let handle = tokio::runtime::Handle::current();
        let load_thread = std::thread::spawn(move || {
            let _enter = handle.enter();
            let sink: Weak<dyn PushedLoadSink> = Arc::downgrade(&pausing_load);
            let avail = parking_lot::Mutex::new(());
            let sub = WorkerSubscription {
                worker: &w_load,
                worker_url: w_load.url(),
                roster: Arc::new(ArcSwap::from_pointee(EngineRoster::from_workers(&[
                    Arc::clone(&w_load),
                ]))),
                role: Role::<Said>::Loads,
                model_id: "m",
                load_sink: Some(&sink),
                wake: None,
                avail: &avail,
                incarnation: AtomicU64::new(0),
            };
            let stalled_load = EngineLoad {
                running_requests: 1,
                engine_silence_ms: Some(5_000),
                engine_reports_steps: Some(true),
                prefill_pending_tokens: Some(156_752),
                load_only: true,
                ..Default::default()
            };
            let batch = KvEventBatch {
                sequence_number: 1,
                dp_rank: Some(0),
                load: Some(stalled_load.clone()),
                ..Default::default()
            };
            let now = Instant::now();
            Rounds::forward_record(&sub, &batch, &stalled_load, now, now);
        });
        sink_entered_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("forward_record paused after receipt");

        let (tok_paused_tx, tok_paused_rx) = std_mpsc::channel();
        let (tok_resume_tx, tok_resume_rx) = std_mpsc::channel();
        let (w_tok, rt_tok) = (Arc::clone(&w), Arc::clone(&rt));
        let token_thread = std::thread::spawn(move || {
            let mut tok_paused_tx = Some(tok_paused_tx);
            let mut tok_resume_rx = Some(tok_resume_rx);
            LIVENESS_HOOK.with(|slot| {
                *slot.borrow_mut() = Some(Box::new(move |point| {
                    if point == LivenessHook::TokenBeforeLivenessLock {
                        tok_paused_tx.take().unwrap().send(()).unwrap();
                        tok_resume_rx
                            .take()
                            .unwrap()
                            .recv_timeout(Duration::from_secs(5))
                            .expect("token resumed");
                    }
                }));
            });
            liveness::on_token_progress_on(&rt_tok, &w_tok, liveness::now_ms());
            LIVENESS_HOOK.with(|slot| *slot.borrow_mut() = None);
        });
        tok_paused_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("fresh token paused at TokenBeforeLivenessLock");

        sink_resume_tx.send(()).unwrap();
        load_thread.join().unwrap();

        tok_resume_tx.send(()).unwrap();
        token_thread.join().unwrap();

        assert_eq!(
            w.stall_reason(),
            None,
            "fresh token arriving after report receipt must not be invalidated by downstream report handling"
        );
        assert!(!rt.engine_stalled());
        assert!(w.published_available());
        assert!(w.is_available());

        // Converse: a token arriving before a stalled load record is still rejected by that report.
        let w_old: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://w-single-stall-gen-converse:9000")
                .connection_mode(ConnectionMode::Grpc)
                .health_config(no_health_check())
                .build(),
        );
        w_old.set_status(WorkerStatus::Ready);
        registry
            .register(Arc::clone(&w_old))
            .expect("register worker");
        let rt_old = w_old.runtime_state().unwrap();
        rt_old.note_engine_stall(true);
        w_old.set_stall(Some(StallReason::Wedged));

        let (old_tok_paused_tx, old_tok_paused_rx) = std_mpsc::channel();
        let (old_tok_resume_tx, old_tok_resume_rx) = std_mpsc::channel();
        let (w_tok2, rt_tok2) = (Arc::clone(&w_old), Arc::clone(&rt_old));
        let old_token_thread = std::thread::spawn(move || {
            let mut paused_tx = Some(old_tok_paused_tx);
            let mut resume_rx = Some(old_tok_resume_rx);
            LIVENESS_HOOK.with(|slot| {
                *slot.borrow_mut() = Some(Box::new(move |point| {
                    if point == LivenessHook::TokenBeforeLivenessLock {
                        paused_tx.take().unwrap().send(()).unwrap();
                        resume_rx
                            .take()
                            .unwrap()
                            .recv_timeout(Duration::from_secs(5))
                            .expect("delayed token resumed");
                    }
                }));
            });
            liveness::on_token_progress_on(&rt_tok2, &w_tok2, liveness::now_ms());
            LIVENESS_HOOK.with(|slot| *slot.borrow_mut() = None);
        });
        old_tok_paused_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("delayed token paused before report receipt");

        let sink_direct: Weak<dyn PushedLoadSink> =
            Arc::downgrade(&monitor) as Weak<dyn PushedLoadSink>;
        let avail = parking_lot::Mutex::new(());
        let sub_old = WorkerSubscription {
            worker: &w_old,
            worker_url: w_old.url(),
            roster: Arc::new(ArcSwap::from_pointee(EngineRoster::from_workers(&[
                Arc::clone(&w_old),
            ]))),
            role: Role::<Said>::Loads,
            model_id: "m",
            load_sink: Some(&sink_direct),
            wake: None,
            avail: &avail,
            incarnation: AtomicU64::new(0),
        };
        let stalled_load = EngineLoad {
            running_requests: 1,
            engine_silence_ms: Some(5_000),
            engine_reports_steps: Some(true),
            prefill_pending_tokens: Some(156_752),
            load_only: true,
            ..Default::default()
        };
        let batch = KvEventBatch {
            sequence_number: 1,
            dp_rank: Some(0),
            load: Some(stalled_load.clone()),
            ..Default::default()
        };
        let now = Instant::now();
        Rounds::forward_record(&sub_old, &batch, &stalled_load, now, now);

        old_tok_resume_tx.send(()).unwrap();
        old_token_thread.join().unwrap();
        assert_eq!(
            w_old.stall_reason(),
            Some(StallReason::Wedged),
            "delayed token arriving before report receipt must still be rejected by that report"
        );
        assert!(rt_old.engine_stalled());
        assert!(!w_old.published_available());
        assert!(!w_old.is_available());
    }

    #[tokio::test]
    async fn rejected_rank_load_record_does_not_set_engine_stalled_or_block_drained_recovery() {
        let registry = Arc::new(WorkerRegistry::new());
        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::new(LoadReaders::Blind),
            1,
            false,
            false,
        ));
        let sink: Weak<dyn PushedLoadSink> = Arc::downgrade(&monitor) as Weak<dyn PushedLoadSink>;
        let w: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://w-rejected-rank64:9000")
                .connection_mode(ConnectionMode::Grpc)
                .health_config(no_health_check())
                .build(),
        );
        w.set_status(WorkerStatus::Ready);
        registry.register(Arc::clone(&w)).expect("register worker");
        let rt = w.runtime_state().unwrap();
        w.set_stall(Some(StallReason::Wedged));
        assert!(!rt.engine_stalled());

        let avail = parking_lot::Mutex::new(());
        let sub = WorkerSubscription {
            worker: &w,
            worker_url: w.url(),
            roster: Arc::new(ArcSwap::from_pointee(EngineRoster::from_workers(&[
                Arc::clone(&w),
            ]))),
            role: Role::<Said>::Loads,
            model_id: "m",
            load_sink: Some(&sink),
            wake: None,
            avail: &avail,
            incarnation: AtomicU64::new(0),
        };
        let stalled_load = EngineLoad {
            running_requests: 1,
            engine_silence_ms: Some(5_000),
            engine_reports_steps: Some(true),
            load_only: true,
            ..Default::default()
        };
        let batch_stalled = KvEventBatch {
            sequence_number: 1,
            dp_rank: Some(64),
            load: Some(stalled_load.clone()),
            ..Default::default()
        };
        let now = Instant::now();
        Rounds::forward_record(&sub, &batch_stalled, &stalled_load, now, now);
        assert!(
            !rt.engine_stalled(),
            "rejected rank 64 load record must not set engine_stalled"
        );

        let healthy_load = EngineLoad {
            running_requests: 0,
            engine_silence_ms: Some(0),
            engine_reports_steps: Some(true),
            load_only: true,
            ..Default::default()
        };
        let batch_healthy = KvEventBatch {
            sequence_number: 2,
            dp_rank: Some(64),
            load: Some(healthy_load.clone()),
            ..Default::default()
        };
        Rounds::forward_record(&sub, &batch_healthy, &healthy_load, now, now);
        liveness::sweep(&w);

        assert_eq!(
            w.stall_reason(),
            None,
            "drained worker must recover on sweep after rejected rank 64 load records"
        );
        assert!(w.published_available());
        assert!(w.is_available());
    }

    struct PausingLoadSink {
        inner: Arc<dyn PushedLoadSink>,
        entered: Mutex<Option<std_mpsc::Sender<()>>>,
        resume: Mutex<Option<std_mpsc::Receiver<()>>>,
    }

    impl PushedLoadSink for PausingLoadSink {
        fn push_load(
            self: Arc<Self>,
            worker: &Arc<dyn Worker>,
            dp_rank: i32,
            record: &EngineLoad,
            received_at: Instant,
        ) {
            self.push_load_sent_by(worker, dp_rank, record, received_at, received_at);
        }

        fn push_load_sent_by(
            self: Arc<Self>,
            worker: &Arc<dyn Worker>,
            dp_rank: i32,
            record: &EngineLoad,
            received_at: Instant,
            sent_by: Instant,
        ) {
            if let Some(tx) = self.entered.lock().unwrap().take() {
                tx.send(()).unwrap();
            }
            if let Some(rx) = self.resume.lock().unwrap().take() {
                rx.recv_timeout(Duration::from_secs(5))
                    .expect("pausing sink resumed");
            }
            Arc::clone(&self.inner).push_load_sent_by(
                worker,
                dp_rank,
                record,
                received_at,
                sent_by,
            );
        }

        fn stream_connected(&self, worker: &Arc<dyn Worker>) {
            self.inner.stream_connected(worker);
        }
    }

    #[tokio::test]
    async fn retired_sibling_load_and_record_paused_at_guard_hook_do_not_refresh_replacement_contact_clock(
    ) {
        use crate::{identity::basic::tests::LIVENESS_GUARD_HOOK, worker::WorkerSpec};

        let build = |url: &str, key: &str, rank: usize| -> Arc<dyn Worker> {
            let mut spec = WorkerSpec::new(url);
            spec.connection_mode = ConnectionMode::Grpc;
            spec.runtime_type = RuntimeType::Sglang;
            spec.dp_base_url = Some("grpc://eng-sib-guard:9000".to_string());
            spec.dp_rank = Some(rank);
            spec.dp_size = Some(2);
            spec.api_key = Some(key.to_string());
            let w: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::from_spec(spec)
                    .health_config(no_health_check())
                    .build(),
            );
            w.set_status(WorkerStatus::Ready);
            w
        };

        let registry = Arc::new(WorkerRegistry::new());
        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::new(LoadReaders::Blind),
            1,
            false,
            false,
        ));
        let carrier = build("grpc://carrier-sib-guard:9000", "k1", 0);
        let stale = Duration::from_secs(5);
        let stall = Duration::from_secs(60);
        let wedge = Duration::from_secs(3);

        for case in ["load", "record", "contact"] {
            let url = format!("grpc://member-sib-guard-{case}:9000");
            let old = build(&url, "k1", 1);
            let new = build(&url, "k2", 1);
            let rt = old.runtime_state().unwrap();
            rt.note_load_record();
            rt.set_last_contact_for_test(1);

            let (paused_tx, paused_rx) = std_mpsc::channel();
            let (resume_tx, resume_rx) = std_mpsc::channel();
            let carrier_t = Arc::clone(&carrier);
            let old_t = Arc::clone(&old);
            let mon_t = Arc::clone(&monitor);
            let handle = tokio::runtime::Handle::current();
            let t = std::thread::spawn(move || {
                let _enter = handle.enter();
                LIVENESS_GUARD_HOOK.with(|slot| {
                    *slot.borrow_mut() = Some(Box::new(move || {
                        paused_tx.send(()).unwrap();
                        resume_rx
                            .recv_timeout(Duration::from_secs(5))
                            .expect("sibling callback resumed");
                    }));
                });
                match case {
                    "load" => {
                        let sink: Weak<dyn PushedLoadSink> =
                            Arc::downgrade(&mon_t) as Weak<dyn PushedLoadSink>;
                        let avail = parking_lot::Mutex::new(());
                        let sub = WorkerSubscription {
                            worker: &carrier_t,
                            worker_url: carrier_t.url(),
                            roster: Arc::new(ArcSwap::from_pointee(EngineRoster::from_workers(&[
                                Arc::clone(&carrier_t),
                                Arc::clone(&old_t),
                            ]))),
                            role: Role::<Said>::Loads,
                            model_id: "m",
                            load_sink: Some(&sink),
                            wake: None,
                            avail: &avail,
                            incarnation: AtomicU64::new(0),
                        };
                        let load = EngineLoad {
                            running_requests: 1,
                            engine_silence_ms: Some(5_000),
                            engine_reports_steps: Some(true),
                            load_only: true,
                            ..Default::default()
                        };
                        let batch = KvEventBatch {
                            sequence_number: 1,
                            dp_rank: Some(1),
                            load: Some(load.clone()),
                            ..Default::default()
                        };
                        let now = Instant::now();
                        Rounds::forward_record(&sub, &batch, &load, now, now);
                    }
                    "record" => liveness::on_sibling_record(&old_t),
                    _ => liveness::on_sibling_contact(&old_t),
                }
                LIVENESS_GUARD_HOOK.with(|slot| *slot.borrow_mut() = None);
            });
            paused_rx
                .recv_timeout(Duration::from_secs(5))
                .expect("sibling paused at LIVENESS_GUARD_HOOK");

            assert!(new.inherit_shared_state_from(old.as_ref()));
            old.abort_background_tasks();
            rt.set_last_contact_for_test(1);

            resume_tx.send(()).unwrap();
            t.join().unwrap();

            assert!(
                rt.latest_contact_age() >= stale,
                "{case}: retired sibling paused at LIVENESS_GUARD_HOOK must not refresh replacement contact clock"
            );
            liveness::sweep_with(&new, stall, wedge, stale);
            assert_eq!(
                new.stall_reason(),
                Some(StallReason::Unreachable),
                "{case}: silent replacement must still receive stale-record veto"
            );
        }
    }

    #[tokio::test]
    async fn sweep_respects_in_flight_load_guard_and_retries_drained_recovery_on_disposition() {
        let registry = Arc::new(WorkerRegistry::new());
        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::new(LoadReaders::Blind),
            1,
            false,
            false,
        ));

        let run_case = |url: &str, dp_rank: i32, stalled: bool| {
            let registry = Arc::clone(&registry);
            let monitor = Arc::clone(&monitor);
            let url = url.to_string();
            let handle = tokio::runtime::Handle::current();
            let w: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new(&url)
                    .connection_mode(ConnectionMode::Grpc)
                    .health_config(no_health_check())
                    .build(),
            );
            w.set_status(WorkerStatus::Ready);
            registry.register(Arc::clone(&w)).expect("register worker");
            let rt = w.runtime_state().unwrap();
            w.set_stall(Some(StallReason::Wedged));
            assert!(!rt.engine_stalled());

            let (entered_tx, entered_rx) = std_mpsc::channel();
            let (resume_tx, resume_rx) = std_mpsc::channel();
            let pausing: Arc<dyn PushedLoadSink> = Arc::new(PausingLoadSink {
                inner: monitor as Arc<dyn PushedLoadSink>,
                entered: Mutex::new(Some(entered_tx)),
                resume: Mutex::new(Some(resume_rx)),
            });
            let w_t = Arc::clone(&w);
            let p_t = Arc::clone(&pausing);
            let load_thread = std::thread::spawn(move || {
                let _enter = handle.enter();
                let sink: Weak<dyn PushedLoadSink> = Arc::downgrade(&p_t);
                let avail = parking_lot::Mutex::new(());
                let sub = WorkerSubscription {
                    worker: &w_t,
                    worker_url: w_t.url(),
                    roster: Arc::new(ArcSwap::from_pointee(EngineRoster::from_workers(&[
                        Arc::clone(&w_t),
                    ]))),
                    role: Role::<Said>::Loads,
                    model_id: "m",
                    load_sink: Some(&sink),
                    wake: None,
                    avail: &avail,
                    incarnation: AtomicU64::new(0),
                };
                let load = EngineLoad {
                    running_requests: 1,
                    engine_silence_ms: Some(5_000),
                    engine_reports_steps: Some(true),
                    prefill_pending_tokens: Some(156_752),
                    load_only: true,
                    ..Default::default()
                };
                let batch = KvEventBatch {
                    sequence_number: 1,
                    dp_rank: Some(dp_rank),
                    load: Some(load.clone()),
                    ..Default::default()
                };
                let now = Instant::now();
                Rounds::forward_record(&sub, &batch, &load, now, now);
            });
            entered_rx
                .recv_timeout(Duration::from_secs(5))
                .expect("report paused in sink");

            liveness::sweep(&w);
            assert_eq!(
                w.stall_reason(),
                Some(StallReason::Wedged),
                "sweep must not clear drained Wedged while load report is awaiting evaluation"
            );

            resume_tx.send(()).unwrap();
            load_thread.join().unwrap();

            if stalled {
                assert_eq!(
                    w.stall_reason(),
                    Some(StallReason::Wedged),
                    "stalled report evaluated against standing Wedged must retain veto"
                );
                assert!(rt.engine_stalled());
                assert!(!w.published_available());
                assert!(!w.is_available());
            } else {
                assert_eq!(
                    w.stall_reason(),
                    None,
                    "drained recovery must retry immediately after rejected report disposition"
                );
                assert!(!rt.engine_stalled());
                assert!(w.published_available());
                assert!(w.is_available());
            }
        };

        run_case("grpc://w-sweep-inflight-stalled:9000", 0, true);
        run_case("grpc://w-sweep-inflight-rejected:9000", 64, false);
    }

    #[tokio::test]
    async fn old_slot_load_guard_across_key_rotation_does_not_block_replacements_deferred_recovery()
    {
        use crate::{
            health::liveness::tests::defer_token_behind_queued_disconnect, worker::WorkerSpec,
        };

        let build = |url: &str, key: &str| -> Arc<dyn Worker> {
            let mut spec = WorkerSpec::new(url);
            spec.connection_mode = ConnectionMode::Grpc;
            spec.runtime_type = RuntimeType::Sglang;
            spec.dp_base_url = Some("grpc://eng-slot-guard:9000".to_string());
            spec.api_key = Some(key.to_string());
            let w: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::from_spec(spec)
                    .health_config(no_health_check())
                    .build(),
            );
            w.set_status(WorkerStatus::Ready);
            w
        };

        let registry = Arc::new(WorkerRegistry::new());
        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::new(LoadReaders::Blind),
            1,
            false,
            false,
        ));
        let url = "grpc://w-slot-guard-rotate:9000";
        let old = build(url, "k1");
        let new = build(url, "k2");
        registry.register(Arc::clone(&old)).expect("register old");
        let rt = old.runtime_state().unwrap();

        let (old_entered_tx, old_entered_rx) = std_mpsc::channel();
        let (old_resume_tx, old_resume_rx) = std_mpsc::channel();
        let pausing_old: Arc<dyn PushedLoadSink> = Arc::new(PausingLoadSink {
            inner: Arc::clone(&monitor) as Arc<dyn PushedLoadSink>,
            entered: Mutex::new(Some(old_entered_tx)),
            resume: Mutex::new(Some(old_resume_rx)),
        });
        let old_t = Arc::clone(&old);
        let p_old = Arc::clone(&pausing_old);
        let handle = tokio::runtime::Handle::current();
        let old_thread = std::thread::spawn(move || {
            let _enter = handle.enter();
            let sink: Weak<dyn PushedLoadSink> = Arc::downgrade(&p_old);
            let avail = parking_lot::Mutex::new(());
            let sub = WorkerSubscription {
                worker: &old_t,
                worker_url: old_t.url(),
                roster: Arc::new(ArcSwap::from_pointee(EngineRoster::from_workers(&[
                    Arc::clone(&old_t),
                ]))),
                role: Role::<Said>::Loads,
                model_id: "m",
                load_sink: Some(&sink),
                wake: None,
                avail: &avail,
                incarnation: AtomicU64::new(0),
            };
            let load = EngineLoad {
                running_requests: 1,
                engine_silence_ms: Some(0),
                engine_reports_steps: Some(true),
                load_only: true,
                ..Default::default()
            };
            let batch = KvEventBatch {
                sequence_number: 1,
                dp_rank: Some(64),
                load: Some(load.clone()),
                ..Default::default()
            };
            let now = Instant::now();
            Rounds::forward_record(&sub, &batch, &load, now, now);
        });
        old_entered_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("old guard held");

        assert!(new.inherit_shared_state_from(old.as_ref()));
        old.abort_background_tasks();

        let (fail_resume_tx, fail_thread) = defer_token_behind_queued_disconnect(&new);
        liveness::on_contact(&new);
        fail_resume_tx.send(()).unwrap();
        fail_thread.join().unwrap();

        assert_eq!(
            new.stall_reason(),
            None,
            "old slot load guard must not block replacement deferred recovery on reconnect"
        );
        assert!(!rt.engine_stalled());
        assert!(new.published_available());
        assert!(new.is_available());

        let (fail2_tx, fail2_thread) = defer_token_behind_queued_disconnect(&new);
        let (new_entered_tx, new_entered_rx) = std_mpsc::channel();
        let (new_resume_tx, new_resume_rx) = std_mpsc::channel();
        let pausing_new: Arc<dyn PushedLoadSink> = Arc::new(PausingLoadSink {
            inner: Arc::clone(&monitor) as Arc<dyn PushedLoadSink>,
            entered: Mutex::new(Some(new_entered_tx)),
            resume: Mutex::new(Some(new_resume_rx)),
        });
        let new_t = Arc::clone(&new);
        let p_new = Arc::clone(&pausing_new);
        let handle2 = tokio::runtime::Handle::current();
        let new_thread = std::thread::spawn(move || {
            let _enter = handle2.enter();
            let sink: Weak<dyn PushedLoadSink> = Arc::downgrade(&p_new);
            let avail = parking_lot::Mutex::new(());
            let sub = WorkerSubscription {
                worker: &new_t,
                worker_url: new_t.url(),
                roster: Arc::new(ArcSwap::from_pointee(EngineRoster::from_workers(&[
                    Arc::clone(&new_t),
                ]))),
                role: Role::<Said>::Loads,
                model_id: "m",
                load_sink: Some(&sink),
                wake: None,
                avail: &avail,
                incarnation: AtomicU64::new(0),
            };
            let load = EngineLoad {
                running_requests: 1,
                engine_silence_ms: Some(0),
                engine_reports_steps: Some(true),
                load_only: true,
                ..Default::default()
            };
            let batch = KvEventBatch {
                sequence_number: 2,
                dp_rank: Some(64),
                load: Some(load.clone()),
                ..Default::default()
            };
            let now = Instant::now();
            Rounds::forward_record(&sub, &batch, &load, now, now);
        });
        new_entered_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("new guard held");

        old_resume_tx.send(()).unwrap();
        old_thread.join().unwrap();

        fail2_tx.send(()).unwrap();
        fail2_thread.join().unwrap();
        assert_eq!(
            new.stall_reason(),
            Some(StallReason::Wedged),
            "dropping old slot guard must not release replacement hold count"
        );
        new_resume_tx.send(()).unwrap();
        new_thread.join().unwrap();

        assert_eq!(
            new.stall_reason(),
            None,
            "replacement deferred clear must still apply when replacement own guard drops"
        );
        assert!(new.published_available());
        assert!(new.is_available());
    }

    #[tokio::test]
    async fn last_load_guard_dropping_before_token_defers_does_not_strand_wedged_clear() {
        use crate::{
            identity::basic::tests::LIVENESS_GUARD_HOOK, runtime::tests::DEFER_WEDGED_HOOK,
        };

        let registry = Arc::new(WorkerRegistry::new());
        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::new(LoadReaders::Blind),
            1,
            false,
            false,
        ));
        let w: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://w-last-guard-race:9000")
                .connection_mode(ConnectionMode::Grpc)
                .health_config(no_health_check())
                .build(),
        );
        w.set_status(WorkerStatus::Ready);
        registry.register(Arc::clone(&w)).expect("register worker");
        let rt = w.runtime_state().unwrap();
        rt.note_load_record();
        rt.note_engine_stall(true);
        w.set_stall(Some(StallReason::Wedged));

        let observed = Arc::new(Mutex::new(Vec::new()));
        let (tok_guard_tx, tok_guard_rx) = std_mpsc::channel();
        let (tok_guard_go_tx, tok_guard_go_rx) = std_mpsc::channel();
        let (tok_defer_tx, tok_defer_rx) = std_mpsc::channel();
        let (tok_defer_go_tx, tok_defer_go_rx) = std_mpsc::channel();
        let (w_tok, rt_tok, obs_tok) = (Arc::clone(&w), Arc::clone(&rt), Arc::clone(&observed));
        let token_thread = std::thread::spawn(move || {
            let mut defer_tx = Some(tok_defer_tx);
            let mut defer_rx = Some(tok_defer_go_rx);
            LIVENESS_GUARD_HOOK.with(|slot| {
                *slot.borrow_mut() = Some(Box::new(move || {
                    tok_guard_tx.send(()).unwrap();
                    tok_guard_go_rx
                        .recv_timeout(Duration::from_secs(5))
                        .expect("token released from guard hook");
                }));
            });
            DEFER_WEDGED_HOOK.with(|slot| {
                *slot.borrow_mut() = Some(Box::new(move |held| {
                    obs_tok.lock().unwrap().push(held);
                    if held {
                        if let Some(tx) = defer_tx.take() {
                            tx.send(()).unwrap();
                            defer_rx
                                .take()
                                .unwrap()
                                .recv_timeout(Duration::from_secs(5))
                                .expect("token released inside defer CAS closure");
                        }
                    }
                }));
            });
            liveness::on_token_progress_on(&rt_tok, &w_tok, liveness::now_ms());
            DEFER_WEDGED_HOOK.with(|slot| *slot.borrow_mut() = None);
            LIVENESS_GUARD_HOOK.with(|slot| *slot.borrow_mut() = None);
        });
        tok_guard_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("token captured stall_gen before report");

        let (sink_entered_tx, sink_entered_rx) = std_mpsc::channel();
        let (sink_resume_tx, sink_resume_rx) = std_mpsc::channel();
        let pausing: Arc<dyn PushedLoadSink> = Arc::new(PausingLoadSink {
            inner: Arc::clone(&monitor) as Arc<dyn PushedLoadSink>,
            entered: Mutex::new(Some(sink_entered_tx)),
            resume: Mutex::new(Some(sink_resume_rx)),
        });
        let w_load = Arc::clone(&w);
        let p_load = Arc::clone(&pausing);
        let handle = tokio::runtime::Handle::current();
        let load_thread = std::thread::spawn(move || {
            let _enter = handle.enter();
            let sink: Weak<dyn PushedLoadSink> = Arc::downgrade(&p_load);
            let avail = parking_lot::Mutex::new(());
            let sub = WorkerSubscription {
                worker: &w_load,
                worker_url: w_load.url(),
                roster: Arc::new(ArcSwap::from_pointee(EngineRoster::from_workers(&[
                    Arc::clone(&w_load),
                ]))),
                role: Role::<Said>::Loads,
                model_id: "m",
                load_sink: Some(&sink),
                wake: None,
                avail: &avail,
                incarnation: AtomicU64::new(0),
            };
            let load = EngineLoad {
                running_requests: 1,
                engine_silence_ms: Some(0),
                engine_reports_steps: Some(true),
                load_only: true,
                ..Default::default()
            };
            let batch = KvEventBatch {
                sequence_number: 1,
                dp_rank: Some(64),
                load: Some(load.clone()),
                ..Default::default()
            };
            let now = Instant::now();
            Rounds::forward_record(&sub, &batch, &load, now, now);
        });
        sink_entered_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("rejected rank-64 report paused in sink");

        tok_guard_go_tx.send(()).unwrap();
        tok_defer_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("token paused inside defer_wedged CAS after observing nonzero hold");

        sink_resume_tx.send(()).unwrap();
        load_thread.join().unwrap();

        tok_defer_go_tx.send(()).unwrap();
        token_thread.join().unwrap();

        let mut obs = observed.lock().unwrap().clone();
        obs.dedup();
        assert_eq!(
            obs,
            vec![true, false],
            "defer_wedged must observe nonzero hold then retry CAS after last guard drops"
        );
        assert_eq!(
            w.stall_reason(),
            None,
            "token must immediately clear Wedged when the last load guard drops before CAS commits"
        );
        assert!(!rt.engine_stalled());
        assert!(w.published_available());
        assert!(w.is_available());
    }

    #[tokio::test]
    async fn fresh_token_arriving_after_stalled_report_receipt_not_rewedged_when_token_runs_first()
    {
        use crate::health::liveness::tests::{LivenessHook, LIVENESS_HOOK};

        let registry = Arc::new(WorkerRegistry::new());
        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::new(LoadReaders::Blind),
            1,
            false,
            false,
        ));
        let w: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://w-token-before-sink:9000")
                .connection_mode(ConnectionMode::Grpc)
                .health_config(no_health_check())
                .build(),
        );
        w.set_status(WorkerStatus::Ready);
        registry.register(Arc::clone(&w)).expect("register worker");
        let rt = w.runtime_state().unwrap();
        rt.note_engine_stall(true);
        w.set_stall(Some(StallReason::Wedged));

        let (sink_entered_tx, sink_entered_rx) = std_mpsc::channel();
        let (sink_resume_tx, sink_resume_rx) = std_mpsc::channel();
        let pausing: Arc<dyn PushedLoadSink> = Arc::new(PausingLoadSink {
            inner: Arc::clone(&monitor) as Arc<dyn PushedLoadSink>,
            entered: Mutex::new(Some(sink_entered_tx)),
            resume: Mutex::new(Some(sink_resume_rx)),
        });
        let w_load = Arc::clone(&w);
        let p_load = Arc::clone(&pausing);
        let handle = tokio::runtime::Handle::current();
        let load_thread = std::thread::spawn(move || {
            let _enter = handle.enter();
            let sink: Weak<dyn PushedLoadSink> = Arc::downgrade(&p_load);
            let avail = parking_lot::Mutex::new(());
            let sub = WorkerSubscription {
                worker: &w_load,
                worker_url: w_load.url(),
                roster: Arc::new(ArcSwap::from_pointee(EngineRoster::from_workers(&[
                    Arc::clone(&w_load),
                ]))),
                role: Role::<Said>::Loads,
                model_id: "m",
                load_sink: Some(&sink),
                wake: None,
                avail: &avail,
                incarnation: AtomicU64::new(0),
            };
            let stalled_load = EngineLoad {
                running_requests: 1,
                engine_silence_ms: Some(150_000),
                engine_reports_steps: Some(true),
                load_only: true,
                ..Default::default()
            };
            let batch = KvEventBatch {
                sequence_number: 1,
                dp_rank: Some(0),
                load: Some(stalled_load.clone()),
                ..Default::default()
            };
            let now = Instant::now();
            Rounds::forward_record(&sub, &batch, &stalled_load, now, now);
        });
        sink_entered_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("stalled report paused in sink after receipt");

        let (tok_paused_tx, tok_paused_rx) = std_mpsc::channel();
        let (tok_resume_tx, tok_resume_rx) = std_mpsc::channel();
        let (w_tok, rt_tok) = (Arc::clone(&w), Arc::clone(&rt));
        let token_thread = std::thread::spawn(move || {
            let mut paused_tx = Some(tok_paused_tx);
            let mut resume_rx = Some(tok_resume_rx);
            LIVENESS_HOOK.with(|slot| {
                *slot.borrow_mut() = Some(Box::new(move |point| {
                    if point == LivenessHook::TokenBeforeLivenessLock {
                        paused_tx.take().unwrap().send(()).unwrap();
                        resume_rx
                            .take()
                            .unwrap()
                            .recv_timeout(Duration::from_secs(5))
                            .expect("token resumed");
                    }
                }));
            });
            liveness::on_token_progress_on(&rt_tok, &w_tok, liveness::now_ms());
            LIVENESS_HOOK.with(|slot| *slot.borrow_mut() = None);
        });
        tok_paused_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("fresh token paused at TokenBeforeLivenessLock");

        tok_resume_tx.send(()).unwrap();
        token_thread.join().unwrap();

        sink_resume_tx.send(()).unwrap();
        load_thread.join().unwrap();

        assert_eq!(
            w.stall_reason(),
            None,
            "fresh token arriving after stalled report receipt must not be re-wedged when token runs before report commit"
        );
        assert!(!rt.engine_stalled());
        assert!(w.published_available());
        assert!(w.is_available());
    }

    struct PostPushPausingLoadSink {
        inner: Arc<dyn PushedLoadSink>,
        after_push: Mutex<Option<std_mpsc::Sender<()>>>,
        resume: Mutex<Option<std_mpsc::Receiver<()>>>,
    }

    impl PushedLoadSink for PostPushPausingLoadSink {
        fn push_load(
            self: Arc<Self>,
            worker: &Arc<dyn Worker>,
            dp_rank: i32,
            record: &EngineLoad,
            received_at: Instant,
        ) {
            self.push_load_sent_by(worker, dp_rank, record, received_at, received_at);
        }

        fn push_load_sent_by(
            self: Arc<Self>,
            worker: &Arc<dyn Worker>,
            dp_rank: i32,
            record: &EngineLoad,
            received_at: Instant,
            sent_by: Instant,
        ) {
            Arc::clone(&self.inner).push_load_sent_by(
                worker,
                dp_rank,
                record,
                received_at,
                sent_by,
            );
            if let Some(tx) = self.after_push.lock().unwrap().take() {
                tx.send(()).unwrap();
            }
            if let Some(rx) = self.resume.lock().unwrap().take() {
                rx.recv_timeout(Duration::from_secs(5))
                    .expect("post-push sink resumed");
            }
        }

        fn stream_connected(&self, worker: &Arc<dyn Worker>) {
            self.inner.stream_connected(worker);
        }
    }

    #[tokio::test]
    async fn retired_load_guard_drained_retry_does_not_clear_replacement_wedged_veto() {
        use crate::{identity::basic::tests::LIVENESS_GUARD_HOOK, worker::WorkerSpec};

        let build = |url: &str, engine: &str, key: &str| -> Arc<dyn Worker> {
            let mut spec = WorkerSpec::new(url);
            spec.connection_mode = ConnectionMode::Grpc;
            spec.runtime_type = RuntimeType::Sglang;
            spec.dp_base_url = Some(engine.to_string());
            spec.api_key = Some(key.to_string());
            let w: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::from_spec(spec)
                    .health_config(no_health_check())
                    .build(),
            );
            w.set_status(WorkerStatus::Ready);
            w
        };

        let registry = Arc::new(WorkerRegistry::new());
        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::new(LoadReaders::Blind),
            1,
            false,
            false,
        ));

        for (case, new_engine) in [
            ("different-engine", "grpc://eng-drain-b:9000"),
            ("same-engine-key-rotate", "grpc://eng-drain-a:9000"),
        ] {
            let url = format!("grpc://w-retired-drain-{case}:9000");
            let old = build(&url, "grpc://eng-drain-a:9000", "k1");
            let new = build(&url, new_engine, "k2");
            registry.register(Arc::clone(&old)).expect("register old");
            let rt = old.runtime_state().unwrap();
            old.set_stall(Some(StallReason::Wedged));
            assert!(!rt.engine_stalled());

            let (sink_entered_tx, sink_entered_rx) = std_mpsc::channel();
            let (sink_resume_tx, sink_resume_rx) = std_mpsc::channel();
            let (drop_paused_tx, drop_paused_rx) = std_mpsc::channel();
            let (drop_resume_tx, drop_resume_rx) = std_mpsc::channel();
            struct HookOnDropSink {
                inner: Arc<dyn PushedLoadSink>,
                entered: Mutex<Option<std_mpsc::Sender<()>>>,
                resume: Mutex<Option<std_mpsc::Receiver<()>>>,
                drop_paused: Mutex<Option<std_mpsc::Sender<()>>>,
                drop_resume: Mutex<Option<std_mpsc::Receiver<()>>>,
            }
            impl PushedLoadSink for HookOnDropSink {
                fn push_load(
                    self: Arc<Self>,
                    worker: &Arc<dyn Worker>,
                    dp_rank: i32,
                    record: &EngineLoad,
                    received_at: Instant,
                ) {
                    self.push_load_sent_by(worker, dp_rank, record, received_at, received_at);
                }
                fn push_load_sent_by(
                    self: Arc<Self>,
                    worker: &Arc<dyn Worker>,
                    dp_rank: i32,
                    record: &EngineLoad,
                    received_at: Instant,
                    sent_by: Instant,
                ) {
                    if let Some(tx) = self.entered.lock().unwrap().take() {
                        tx.send(()).unwrap();
                    }
                    if let Some(rx) = self.resume.lock().unwrap().take() {
                        rx.recv_timeout(Duration::from_secs(5))
                            .expect("sink resumed");
                    }
                    Arc::clone(&self.inner).push_load_sent_by(
                        worker,
                        dp_rank,
                        record,
                        received_at,
                        sent_by,
                    );
                    if let (Some(tx), Some(rx)) = (
                        self.drop_paused.lock().unwrap().take(),
                        self.drop_resume.lock().unwrap().take(),
                    ) {
                        LIVENESS_GUARD_HOOK.with(|slot| {
                            *slot.borrow_mut() = Some(Box::new(move || {
                                tx.send(()).unwrap();
                                rx.recv_timeout(Duration::from_secs(5))
                                    .expect("load guard drop resumed");
                            }));
                        });
                    }
                }
                fn stream_connected(&self, worker: &Arc<dyn Worker>) {
                    self.inner.stream_connected(worker);
                }
            }
            let pausing: Arc<dyn PushedLoadSink> = Arc::new(HookOnDropSink {
                inner: Arc::clone(&monitor) as Arc<dyn PushedLoadSink>,
                entered: Mutex::new(Some(sink_entered_tx)),
                resume: Mutex::new(Some(sink_resume_rx)),
                drop_paused: Mutex::new(Some(drop_paused_tx)),
                drop_resume: Mutex::new(Some(drop_resume_rx)),
            });
            let old_t = Arc::clone(&old);
            let p_t = Arc::clone(&pausing);
            let handle = tokio::runtime::Handle::current();
            let load_thread = std::thread::spawn(move || {
                let _enter = handle.enter();
                let sink: Weak<dyn PushedLoadSink> = Arc::downgrade(&p_t);
                let avail = parking_lot::Mutex::new(());
                let sub = WorkerSubscription {
                    worker: &old_t,
                    worker_url: old_t.url(),
                    roster: Arc::new(ArcSwap::from_pointee(EngineRoster::from_workers(&[
                        Arc::clone(&old_t),
                    ]))),
                    role: Role::<Said>::Loads,
                    model_id: "m",
                    load_sink: Some(&sink),
                    wake: None,
                    avail: &avail,
                    incarnation: AtomicU64::new(0),
                };
                let load = EngineLoad {
                    running_requests: 1,
                    engine_silence_ms: Some(0),
                    engine_reports_steps: Some(true),
                    load_only: true,
                    ..Default::default()
                };
                let batch = KvEventBatch {
                    sequence_number: 1,
                    dp_rank: Some(64),
                    load: Some(load.clone()),
                    ..Default::default()
                };
                let now = Instant::now();
                Rounds::forward_record(&sub, &batch, &load, now, now);
                LIVENESS_GUARD_HOOK.with(|slot| *slot.borrow_mut() = None);
            });
            sink_entered_rx
                .recv_timeout(Duration::from_secs(5))
                .expect("rejected report paused in sink");

            liveness::sweep(&old);
            assert_eq!(old.stall_reason(), Some(StallReason::Wedged));

            sink_resume_tx.send(()).unwrap();
            drop_paused_rx
                .recv_timeout(Duration::from_secs(5))
                .expect("load guard drop paused at LIVENESS_GUARD_HOOK");

            assert!(new.inherit_shared_state_from(old.as_ref()));
            old.abort_background_tasks();
            assert_eq!(new.stall_reason(), Some(StallReason::Wedged));

            drop_resume_tx.send(()).unwrap();
            load_thread.join().unwrap();

            assert_eq!(
                new.stall_reason(),
                Some(StallReason::Wedged),
                "{case}: retired load guard drained retry must not clear replacement Wedged veto"
            );
            assert!(!new.published_available());
            assert!(!new.is_available());
        }
    }

    #[tokio::test]
    async fn same_engine_key_rotation_preserves_confirmed_token_progress_while_load_guard_held() {
        use crate::worker::WorkerSpec;

        let build = |url: &str, engine: &str, key: &str| -> Arc<dyn Worker> {
            let mut spec = WorkerSpec::new(url);
            spec.connection_mode = ConnectionMode::Grpc;
            spec.runtime_type = RuntimeType::Sglang;
            spec.dp_base_url = Some(engine.to_string());
            spec.api_key = Some(key.to_string());
            let w: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::from_spec(spec)
                    .health_config(no_health_check())
                    .build(),
            );
            w.set_status(WorkerStatus::Ready);
            w
        };

        let registry = Arc::new(WorkerRegistry::new());
        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::new(LoadReaders::Blind),
            1,
            false,
            false,
        ));

        let url1 = "grpc://w-rot-after-commit:9000";
        let old1 = build(url1, "grpc://eng-rot-after:9000", "k1");
        let new1 = build(url1, "grpc://eng-rot-after:9000", "k2");
        registry.register(Arc::clone(&old1)).expect("register old1");
        let rt1 = old1.runtime_state().unwrap();

        let (after_tx, after_rx) = std_mpsc::channel();
        let (resume_tx, resume_rx) = std_mpsc::channel();
        let post_sink: Arc<dyn PushedLoadSink> = Arc::new(PostPushPausingLoadSink {
            inner: Arc::clone(&monitor) as Arc<dyn PushedLoadSink>,
            after_push: Mutex::new(Some(after_tx)),
            resume: Mutex::new(Some(resume_rx)),
        });
        let old1_t = Arc::clone(&old1);
        let p1 = Arc::clone(&post_sink);
        let handle = tokio::runtime::Handle::current();
        let t1 = std::thread::spawn(move || {
            let _enter = handle.enter();
            let sink: Weak<dyn PushedLoadSink> = Arc::downgrade(&p1);
            let avail = parking_lot::Mutex::new(());
            let sub = WorkerSubscription {
                worker: &old1_t,
                worker_url: old1_t.url(),
                roster: Arc::new(ArcSwap::from_pointee(EngineRoster::from_workers(&[
                    Arc::clone(&old1_t),
                ]))),
                role: Role::<Said>::Loads,
                model_id: "m",
                load_sink: Some(&sink),
                wake: None,
                avail: &avail,
                incarnation: AtomicU64::new(0),
            };
            let load = EngineLoad {
                running_requests: 1,
                engine_silence_ms: Some(150_000),
                engine_reports_steps: Some(true),
                load_only: true,
                ..Default::default()
            };
            let batch = KvEventBatch {
                sequence_number: 1,
                dp_rank: Some(0),
                load: Some(load.clone()),
                ..Default::default()
            };
            let now = Instant::now();
            Rounds::forward_record(&sub, &batch, &load, now, now);
        });
        after_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("silence report committed Wedged");
        assert_eq!(old1.stall_reason(), Some(StallReason::Wedged));
        assert!(rt1.engine_stalled());

        liveness::on_token_progress_on(&rt1, &old1, liveness::now_ms());
        assert!(new1.inherit_shared_state_from(old1.as_ref()));
        old1.abort_background_tasks();
        resume_tx.send(()).unwrap();
        t1.join().unwrap();

        liveness::sweep(&new1);
        assert_eq!(
            new1.stall_reason(),
            None,
            "same-engine key rotation must not discard confirmed token progress after report commit"
        );
        assert!(!rt1.engine_stalled());
        assert!(new1.published_available());
        assert!(new1.is_available());

        let url2 = "grpc://w-rot-before-commit:9000";
        let old2 = build(url2, "grpc://eng-rot-before:9000", "k1");
        let new2 = build(url2, "grpc://eng-rot-before:9000", "k2");
        registry.register(Arc::clone(&old2)).expect("register old2");
        let rt2 = old2.runtime_state().unwrap();
        rt2.note_engine_stall(true);
        old2.set_stall(Some(StallReason::Wedged));

        let (entered2_tx, entered2_rx) = std_mpsc::channel();
        let (resume2_tx, resume2_rx) = std_mpsc::channel();
        let pre_sink: Arc<dyn PushedLoadSink> = Arc::new(PausingLoadSink {
            inner: Arc::clone(&monitor) as Arc<dyn PushedLoadSink>,
            entered: Mutex::new(Some(entered2_tx)),
            resume: Mutex::new(Some(resume2_rx)),
        });
        let old2_t = Arc::clone(&old2);
        let p2 = Arc::clone(&pre_sink);
        let handle2 = tokio::runtime::Handle::current();
        let t2 = std::thread::spawn(move || {
            let _enter = handle2.enter();
            let sink: Weak<dyn PushedLoadSink> = Arc::downgrade(&p2);
            let avail = parking_lot::Mutex::new(());
            let sub = WorkerSubscription {
                worker: &old2_t,
                worker_url: old2_t.url(),
                roster: Arc::new(ArcSwap::from_pointee(EngineRoster::from_workers(&[
                    Arc::clone(&old2_t),
                ]))),
                role: Role::<Said>::Loads,
                model_id: "m",
                load_sink: Some(&sink),
                wake: None,
                avail: &avail,
                incarnation: AtomicU64::new(0),
            };
            let load = EngineLoad {
                running_requests: 1,
                engine_silence_ms: Some(150_000),
                engine_reports_steps: Some(true),
                load_only: true,
                ..Default::default()
            };
            let batch = KvEventBatch {
                sequence_number: 1,
                dp_rank: Some(0),
                load: Some(load.clone()),
                ..Default::default()
            };
            let now = Instant::now();
            Rounds::forward_record(&sub, &batch, &load, now, now);
        });
        entered2_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("silence report paused before monitor commit");

        liveness::on_token_progress_on(&rt2, &old2, liveness::now_ms());
        assert!(new2.inherit_shared_state_from(old2.as_ref()));
        resume2_tx.send(()).unwrap();
        t2.join().unwrap();
        old2.abort_background_tasks();

        assert_eq!(
            new2.stall_reason(),
            None,
            "same-engine key rotation must settle confirmed token progress and reject retired slot report"
        );
        assert!(!rt2.engine_stalled());
        assert!(new2.published_available());
        assert!(new2.is_available());
    }

    #[tokio::test]
    async fn drained_retry_and_sweep_keep_wedged_while_own_disconnect_behind_stale_contact_is_queued(
    ) {
        use crate::{
            health::liveness::tests::{LivenessHook, LIVENESS_HOOK},
            identity::basic::tests::LIVENESS_GUARD_HOOK,
            worker::WorkerSpec,
        };

        let build = |url: &str| -> Arc<dyn Worker> {
            let mut spec = WorkerSpec::new(url);
            spec.connection_mode = ConnectionMode::Grpc;
            spec.runtime_type = RuntimeType::Sglang;
            spec.dp_base_url = Some("grpc://eng-drain-queued:9000".to_string());
            let w: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::from_spec(spec)
                    .health_config(no_health_check())
                    .build(),
            );
            w.set_status(WorkerStatus::Ready);
            w
        };

        let registry = Arc::new(WorkerRegistry::new());
        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::new(LoadReaders::Blind),
            1,
            false,
            false,
        ));
        let carrier = build("grpc://carrier-drain-queued:9000");
        let w = build("grpc://w-drain-queued:9000");
        registry.register(Arc::clone(&w)).expect("register worker");
        let rt = w.runtime_state().unwrap();
        rt.set_last_contact_for_test(1);
        w.set_stall(Some(StallReason::Wedged));
        assert!(!rt.engine_stalled());

        let (sink_entered_tx, sink_entered_rx) = std_mpsc::channel();
        let (sink_resume_tx, sink_resume_rx) = std_mpsc::channel();
        let pausing: Arc<dyn PushedLoadSink> = Arc::new(PausingLoadSink {
            inner: Arc::clone(&monitor) as Arc<dyn PushedLoadSink>,
            entered: Mutex::new(Some(sink_entered_tx)),
            resume: Mutex::new(Some(sink_resume_rx)),
        });
        let carrier_t = Arc::clone(&carrier);
        let w_load = Arc::clone(&w);
        let p_load = Arc::clone(&pausing);
        let handle = tokio::runtime::Handle::current();
        let load_thread = std::thread::spawn(move || {
            let _enter = handle.enter();
            let sink: Weak<dyn PushedLoadSink> = Arc::downgrade(&p_load);
            let avail = parking_lot::Mutex::new(());
            let sub = WorkerSubscription {
                worker: &carrier_t,
                worker_url: carrier_t.url(),
                roster: Arc::new(ArcSwap::from_pointee(EngineRoster::from_workers(&[
                    Arc::clone(&w_load),
                ]))),
                role: Role::<Said>::Loads,
                model_id: "m",
                load_sink: Some(&sink),
                wake: None,
                avail: &avail,
                incarnation: AtomicU64::new(0),
            };
            let load = EngineLoad {
                running_requests: 1,
                engine_silence_ms: Some(0),
                engine_reports_steps: Some(true),
                load_only: true,
                ..Default::default()
            };
            let batch = KvEventBatch {
                sequence_number: 1,
                dp_rank: Some(64),
                load: Some(load.clone()),
                ..Default::default()
            };
            let now = Instant::now();
            Rounds::forward_record(&sub, &batch, &load, now, now);
        });
        sink_entered_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("sibling rejected report paused in sink");

        liveness::sweep(&w);
        assert_eq!(w.stall_reason(), Some(StallReason::Wedged));

        let (tok_paused_tx, tok_paused_rx) = std_mpsc::channel();
        let (tok_resume_tx, tok_resume_rx) = std_mpsc::channel();
        let (w_tok, rt_tok) = (Arc::clone(&w), Arc::clone(&rt));
        let token_thread = std::thread::spawn(move || {
            LIVENESS_GUARD_HOOK.with(|slot| {
                *slot.borrow_mut() = Some(Box::new(move || {
                    tok_paused_tx.send(()).unwrap();
                    tok_resume_rx
                        .recv_timeout(Duration::from_secs(5))
                        .expect("token resumed");
                }));
            });
            liveness::on_token_progress_on(&rt_tok, &w_tok, liveness::now_ms());
            LIVENESS_GUARD_HOOK.with(|slot| *slot.borrow_mut() = None);
        });
        tok_paused_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("token paused after sequence capture");

        let (fail_paused_tx, fail_paused_rx) = std_mpsc::channel();
        let (fail_resume_tx, fail_resume_rx) = std_mpsc::channel();
        let w_fail = Arc::clone(&w);
        let fail_thread = std::thread::spawn(move || {
            LIVENESS_HOOK.with(|slot| {
                *slot.borrow_mut() = Some(Box::new(move |at| {
                    if at == LivenessHook::FailureBeforeLivenessLock {
                        fail_paused_tx.send(()).unwrap();
                        fail_resume_rx
                            .recv_timeout(Duration::from_secs(5))
                            .expect("disconnect resumed");
                    }
                }));
            });
            liveness::on_contact_failed(&w_fail, "primary transport");
            LIVENESS_HOOK.with(|slot| *slot.borrow_mut() = None);
        });
        fail_paused_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("disconnect queued before liveness lock");

        tok_resume_tx.send(()).unwrap();
        token_thread.join().unwrap();

        sink_resume_tx.send(()).unwrap();
        load_thread.join().unwrap();

        assert_eq!(
            w.stall_reason(),
            Some(StallReason::Wedged),
            "drained retry must not readmit worker while own disconnect behind stale contact is queued"
        );
        assert!(!w.published_available());
        assert!(!w.is_available());

        liveness::sweep(&w);
        assert_eq!(
            w.stall_reason(),
            Some(StallReason::Wedged),
            "sweep must not readmit worker while own disconnect behind stale contact is queued"
        );
        assert!(!w.published_available());
        assert!(!w.is_available());

        fail_resume_tx.send(()).unwrap();
        fail_thread.join().unwrap();

        assert_eq!(w.stall_reason(), Some(StallReason::Unreachable));
        assert!(!w.published_available());
        assert!(!w.is_available());
        assert!(rt.transport_failure_pending());
    }

    #[tokio::test]
    async fn rejected_rank64_report_does_not_invalidate_token_progress_during_same_engine_key_rotation(
    ) {
        use crate::{identity::basic::tests::LIVENESS_GUARD_HOOK, worker::WorkerSpec};

        let build = |url: &str, engine: &str, key: &str| -> Arc<dyn Worker> {
            let mut spec = WorkerSpec::new(url);
            spec.connection_mode = ConnectionMode::Grpc;
            spec.runtime_type = RuntimeType::Sglang;
            spec.dp_base_url = Some(engine.to_string());
            spec.api_key = Some(key.to_string());
            let w: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::from_spec(spec)
                    .health_config(no_health_check())
                    .build(),
            );
            w.set_status(WorkerStatus::Ready);
            w
        };

        let registry = Arc::new(WorkerRegistry::new());
        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::new(LoadReaders::Blind),
            1,
            false,
            false,
        ));

        let url1 = "grpc://w-rot-rank64:9000";
        let old1 = build(url1, "grpc://eng-rot-rank64:9000", "k1");
        let new1 = build(url1, "grpc://eng-rot-rank64:9000", "k2");
        registry.register(Arc::clone(&old1)).expect("register old1");
        let rt1 = old1.runtime_state().unwrap();
        rt1.note_load_record();
        rt1.note_engine_stall(true);
        old1.set_stall(Some(StallReason::Wedged));

        let (tok_paused_tx, tok_paused_rx) = std_mpsc::channel();
        let (tok_resume_tx, tok_resume_rx) = std_mpsc::channel();
        let (old1_tok, rt1_tok) = (Arc::clone(&old1), Arc::clone(&rt1));
        let token_thread = std::thread::spawn(move || {
            LIVENESS_GUARD_HOOK.with(|slot| {
                *slot.borrow_mut() = Some(Box::new(move || {
                    tok_paused_tx.send(()).unwrap();
                    tok_resume_rx
                        .recv_timeout(Duration::from_secs(5))
                        .expect("token resumed");
                }));
            });
            liveness::on_token_progress_on(&rt1_tok, &old1_tok, liveness::now_ms());
            LIVENESS_GUARD_HOOK.with(|slot| *slot.borrow_mut() = None);
        });
        tok_paused_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("token paused after capturing generation");

        let (after_tx, after_rx) = std_mpsc::channel();
        let (resume_tx, resume_rx) = std_mpsc::channel();
        let post_sink: Arc<dyn PushedLoadSink> = Arc::new(PostPushPausingLoadSink {
            inner: Arc::clone(&monitor) as Arc<dyn PushedLoadSink>,
            after_push: Mutex::new(Some(after_tx)),
            resume: Mutex::new(Some(resume_rx)),
        });
        let old1_load = Arc::clone(&old1);
        let p1 = Arc::clone(&post_sink);
        let handle = tokio::runtime::Handle::current();
        let load_thread = std::thread::spawn(move || {
            let _enter = handle.enter();
            let sink: Weak<dyn PushedLoadSink> = Arc::downgrade(&p1);
            let avail = parking_lot::Mutex::new(());
            let sub = WorkerSubscription {
                worker: &old1_load,
                worker_url: old1_load.url(),
                roster: Arc::new(ArcSwap::from_pointee(EngineRoster::from_workers(&[
                    Arc::clone(&old1_load),
                ]))),
                role: Role::<Said>::Loads,
                model_id: "m",
                load_sink: Some(&sink),
                wake: None,
                avail: &avail,
                incarnation: AtomicU64::new(0),
            };
            let load = EngineLoad {
                running_requests: 1,
                engine_silence_ms: Some(150_000),
                engine_reports_steps: Some(true),
                load_only: true,
                ..Default::default()
            };
            let batch = KvEventBatch {
                sequence_number: 1,
                dp_rank: Some(64),
                load: Some(load.clone()),
                ..Default::default()
            };
            let now = Instant::now();
            Rounds::forward_record(&sub, &batch, &load, now, now);
        });
        after_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("rejected rank-64 report held after rejection");

        tok_resume_tx.send(()).unwrap();
        token_thread.join().unwrap();

        assert!(new1.inherit_shared_state_from(old1.as_ref()));
        assert_eq!(
            new1.stall_reason(),
            None,
            "rejected rank-64 report must not invalidate token progress during same-engine key rotation"
        );
        assert!(!rt1.engine_stalled());
        assert!(new1.published_available());
        assert!(new1.is_available());

        old1.abort_background_tasks();
        resume_tx.send(()).unwrap();
        load_thread.join().unwrap();

        liveness::sweep(&new1);
        assert_eq!(new1.stall_reason(), None);
        assert!(!rt1.engine_stalled());
        assert!(new1.published_available());
        assert!(new1.is_available());

        let url2 = "grpc://w-rot-committed-stall:9000";
        let old2 = build(url2, "grpc://eng-rot-committed-stall:9000", "k1");
        let new2 = build(url2, "grpc://eng-rot-committed-stall:9000", "k2");
        registry.register(Arc::clone(&old2)).expect("register old2");
        let rt2 = old2.runtime_state().unwrap();
        rt2.note_load_record();
        rt2.note_engine_stall(true);
        old2.set_stall(Some(StallReason::Wedged));

        let (tok2_paused_tx, tok2_paused_rx) = std_mpsc::channel();
        let (tok2_resume_tx, tok2_resume_rx) = std_mpsc::channel();
        let (old2_tok, rt2_tok) = (Arc::clone(&old2), Arc::clone(&rt2));
        let token_thread2 = std::thread::spawn(move || {
            LIVENESS_GUARD_HOOK.with(|slot| {
                *slot.borrow_mut() = Some(Box::new(move || {
                    tok2_paused_tx.send(()).unwrap();
                    tok2_resume_rx
                        .recv_timeout(Duration::from_secs(5))
                        .expect("second token resumed");
                }));
            });
            liveness::on_token_progress_on(&rt2_tok, &old2_tok, liveness::now_ms());
            LIVENESS_GUARD_HOOK.with(|slot| *slot.borrow_mut() = None);
        });
        tok2_paused_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("second token paused after capturing generation");

        let (after2_tx, after2_rx) = std_mpsc::channel();
        let (resume2_tx, resume2_rx) = std_mpsc::channel();
        let post_sink2: Arc<dyn PushedLoadSink> = Arc::new(PostPushPausingLoadSink {
            inner: Arc::clone(&monitor) as Arc<dyn PushedLoadSink>,
            after_push: Mutex::new(Some(after2_tx)),
            resume: Mutex::new(Some(resume2_rx)),
        });
        let old2_load = Arc::clone(&old2);
        let p2 = Arc::clone(&post_sink2);
        let handle2 = tokio::runtime::Handle::current();
        let load_thread2 = std::thread::spawn(move || {
            let _enter = handle2.enter();
            let sink: Weak<dyn PushedLoadSink> = Arc::downgrade(&p2);
            let avail = parking_lot::Mutex::new(());
            let sub = WorkerSubscription {
                worker: &old2_load,
                worker_url: old2_load.url(),
                roster: Arc::new(ArcSwap::from_pointee(EngineRoster::from_workers(&[
                    Arc::clone(&old2_load),
                ]))),
                role: Role::<Said>::Loads,
                model_id: "m",
                load_sink: Some(&sink),
                wake: None,
                avail: &avail,
                incarnation: AtomicU64::new(0),
            };
            let load = EngineLoad {
                running_requests: 1,
                engine_silence_ms: Some(150_000),
                engine_reports_steps: Some(true),
                load_only: true,
                ..Default::default()
            };
            let batch = KvEventBatch {
                sequence_number: 1,
                dp_rank: Some(0),
                load: Some(load.clone()),
                ..Default::default()
            };
            let now = Instant::now();
            Rounds::forward_record(&sub, &batch, &load, now, now);
        });
        after2_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("committed stall report held after commit");

        tok2_resume_tx.send(()).unwrap();
        token_thread2.join().unwrap();

        assert!(new2.inherit_shared_state_from(old2.as_ref()));
        old2.abort_background_tasks();
        resume2_tx.send(()).unwrap();
        load_thread2.join().unwrap();

        assert_eq!(
            new2.stall_reason(),
            Some(StallReason::Wedged),
            "committed newer stall report must still invalidate older token during key rotation"
        );
        assert!(rt2.engine_stalled());
        assert!(!new2.published_available());
        assert!(!new2.is_available());
    }

    #[tokio::test]
    async fn drained_sweep_cas_retry_keeps_wedged_when_primary_disconnect_queues_behind_stale_contact(
    ) {
        use crate::{
            health::liveness::tests::{LivenessHook, LIVENESS_HOOK},
            runtime::tests::DEFER_WEDGED_HOOK,
            worker::WorkerSpec,
        };

        let build = |url: &str| -> Arc<dyn Worker> {
            let mut spec = WorkerSpec::new(url);
            spec.connection_mode = ConnectionMode::Grpc;
            spec.runtime_type = RuntimeType::Sglang;
            spec.dp_base_url = Some("grpc://eng-sweep-cas-fail:9000".to_string());
            let w: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::from_spec(spec)
                    .health_config(no_health_check())
                    .build(),
            );
            w.set_status(WorkerStatus::Ready);
            w
        };

        let registry = Arc::new(WorkerRegistry::new());
        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::new(LoadReaders::Blind),
            1,
            false,
            false,
        ));
        let carrier = build("grpc://carrier-sweep-cas-fail:9000");
        let w = build("grpc://w-sweep-cas-fail:9000");
        registry.register(Arc::clone(&w)).expect("register worker");
        let rt = w.runtime_state().unwrap();
        rt.set_last_contact_for_test(1);
        assert!(rt.contact_age() >= Duration::from_secs(60));
        w.set_stall(Some(StallReason::Wedged));
        assert!(!rt.engine_stalled());

        let (sink_entered_tx, sink_entered_rx) = std_mpsc::channel();
        let (sink_resume_tx, sink_resume_rx) = std_mpsc::channel();
        let pausing: Arc<dyn PushedLoadSink> = Arc::new(PostPushPausingLoadSink {
            inner: Arc::clone(&monitor) as Arc<dyn PushedLoadSink>,
            after_push: Mutex::new(Some(sink_entered_tx)),
            resume: Mutex::new(Some(sink_resume_rx)),
        });
        let carrier_t = Arc::clone(&carrier);
        let w_load = Arc::clone(&w);
        let p_load = Arc::clone(&pausing);
        let handle = tokio::runtime::Handle::current();
        let load_thread = std::thread::spawn(move || {
            let _enter = handle.enter();
            let sink: Weak<dyn PushedLoadSink> = Arc::downgrade(&p_load);
            let avail = parking_lot::Mutex::new(());
            let sub = WorkerSubscription {
                worker: &carrier_t,
                worker_url: carrier_t.url(),
                roster: Arc::new(ArcSwap::from_pointee(EngineRoster::from_workers(&[
                    Arc::clone(&w_load),
                ]))),
                role: Role::<Said>::Loads,
                model_id: "m",
                load_sink: Some(&sink),
                wake: None,
                avail: &avail,
                incarnation: AtomicU64::new(0),
            };
            let load = EngineLoad {
                running_requests: 1,
                engine_silence_ms: Some(0),
                engine_reports_steps: Some(true),
                load_only: true,
                ..Default::default()
            };
            let batch = KvEventBatch {
                sequence_number: 1,
                dp_rank: Some(64),
                load: Some(load.clone()),
                ..Default::default()
            };
            let now = Instant::now();
            Rounds::forward_record(&sub, &batch, &load, now, now);
        });
        sink_entered_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("sibling rejected report paused in sink");

        let observed = Arc::new(Mutex::new(Vec::new()));
        let (sweep_paused_tx, sweep_paused_rx) = std_mpsc::channel();
        let (sweep_resume_tx, sweep_resume_rx) = std_mpsc::channel();
        let (w_sweep, obs_sweep) = (Arc::clone(&w), Arc::clone(&observed));
        let sweep_thread = std::thread::spawn(move || {
            let mut paused_tx = Some(sweep_paused_tx);
            let mut resume_rx = Some(sweep_resume_rx);
            DEFER_WEDGED_HOOK.with(|slot| {
                *slot.borrow_mut() = Some(Box::new(move |held| {
                    obs_sweep.lock().unwrap().push(held);
                    if held {
                        if let Some(tx) = paused_tx.take() {
                            tx.send(()).unwrap();
                            resume_rx
                                .take()
                                .unwrap()
                                .recv_timeout(Duration::from_secs(5))
                                .expect("sweep resumed inside defer_wedged");
                        }
                    }
                }));
            });
            liveness::sweep(&w_sweep);
            DEFER_WEDGED_HOOK.with(|slot| *slot.borrow_mut() = None);
        });
        sweep_paused_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("sweep paused at DEFER_WEDGED_HOOK(true)");

        let (fail_paused_tx, fail_paused_rx) = std_mpsc::channel();
        let (fail_resume_tx, fail_resume_rx) = std_mpsc::channel();
        let w_fail = Arc::clone(&w);
        let fail_thread = std::thread::spawn(move || {
            LIVENESS_HOOK.with(|slot| {
                *slot.borrow_mut() = Some(Box::new(move |at| {
                    if at == LivenessHook::FailureBeforeLivenessLock {
                        fail_paused_tx.send(()).unwrap();
                        fail_resume_rx
                            .recv_timeout(Duration::from_secs(5))
                            .expect("disconnect resumed");
                    }
                }));
            });
            liveness::on_contact_failed(&w_fail, "primary transport");
            LIVENESS_HOOK.with(|slot| *slot.borrow_mut() = None);
        });
        fail_paused_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("disconnect queued before liveness lock");

        sink_resume_tx.send(()).unwrap();
        load_thread.join().unwrap();

        sweep_resume_tx.send(()).unwrap();
        sweep_thread.join().unwrap();

        let mut obs = observed.lock().unwrap().clone();
        obs.dedup();
        assert_eq!(
            obs,
            vec![true, false],
            "drained sweep must observe nonzero hold then retry CAS after guard drops"
        );
        assert_eq!(
            w.stall_reason(),
            Some(StallReason::Wedged),
            "drained sweep CAS retry must keep Wedged while primary disconnect behind stale contact is queued"
        );
        assert!(!w.published_available());
        assert!(!w.is_available());

        fail_resume_tx.send(()).unwrap();
        fail_thread.join().unwrap();

        assert_eq!(w.stall_reason(), Some(StallReason::Unreachable));
        assert!(!w.published_available());
        assert!(!w.is_available());
        assert!(rt.transport_failure_pending());
    }

    #[tokio::test]
    async fn queue_based_wedged_veto_invalidates_older_token_across_key_rotation_and_guard_drop() {
        use crate::{identity::basic::tests::LIVENESS_GUARD_HOOK, worker::WorkerSpec};

        let build = |url: &str, engine: &str, key: &str| -> Arc<dyn Worker> {
            let mut spec = WorkerSpec::new(url);
            spec.connection_mode = ConnectionMode::Grpc;
            spec.runtime_type = RuntimeType::Sglang;
            spec.dp_base_url = Some(engine.to_string());
            spec.api_key = Some(key.to_string());
            let w: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::from_spec(spec)
                    .health_config(no_health_check())
                    .build(),
            );
            w.set_status(WorkerStatus::Ready);
            w
        };

        let registry = Arc::new(WorkerRegistry::new());
        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::new(LoadReaders::Blind),
            1,
            false,
            false,
        ));

        let url1 = "grpc://w-queue-wedge-rot:9000";
        let old1 = build(url1, "grpc://eng-queue-wedge-rot:9000", "k1");
        let new1 = build(url1, "grpc://eng-queue-wedge-rot:9000", "k2");
        registry.register(Arc::clone(&old1)).expect("register old1");
        let rt1 = old1.runtime_state().unwrap();
        rt1.note_load_record();

        let (tok_paused_tx, tok_paused_rx) = std_mpsc::channel();
        let (tok_resume_tx, tok_resume_rx) = std_mpsc::channel();
        let (old1_tok, rt1_tok) = (Arc::clone(&old1), Arc::clone(&rt1));
        let token_thread = std::thread::spawn(move || {
            LIVENESS_GUARD_HOOK.with(|slot| {
                *slot.borrow_mut() = Some(Box::new(move || {
                    tok_paused_tx.send(()).unwrap();
                    tok_resume_rx
                        .recv_timeout(Duration::from_secs(5))
                        .expect("token resumed");
                }));
            });
            liveness::on_token_progress_on(&rt1_tok, &old1_tok, liveness::now_ms());
            LIVENESS_GUARD_HOOK.with(|slot| *slot.borrow_mut() = None);
        });
        tok_paused_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("token paused after capturing generation 0");

        rt1.note_tracked_started_at(1);
        rt1.set_progress_stamps_for_test(1);

        let (after_tx, after_rx) = std_mpsc::channel();
        let (resume_tx, resume_rx) = std_mpsc::channel();
        let post_sink: Arc<dyn PushedLoadSink> = Arc::new(PostPushPausingLoadSink {
            inner: Arc::clone(&monitor) as Arc<dyn PushedLoadSink>,
            after_push: Mutex::new(Some(after_tx)),
            resume: Mutex::new(Some(resume_rx)),
        });
        let old1_load = Arc::clone(&old1);
        let p1 = Arc::clone(&post_sink);
        let handle = tokio::runtime::Handle::current();
        let load_thread = std::thread::spawn(move || {
            let _enter = handle.enter();
            let sink: Weak<dyn PushedLoadSink> = Arc::downgrade(&p1);
            let avail = parking_lot::Mutex::new(());
            let sub = WorkerSubscription {
                worker: &old1_load,
                worker_url: old1_load.url(),
                roster: Arc::new(ArcSwap::from_pointee(EngineRoster::from_workers(&[
                    Arc::clone(&old1_load),
                ]))),
                role: Role::<Said>::Loads,
                model_id: "m",
                load_sink: Some(&sink),
                wake: None,
                avail: &avail,
                incarnation: AtomicU64::new(0),
            };
            let load = EngineLoad {
                running_requests: 1,
                waiting_requests: 1,
                engine_silence_ms: None,
                load_only: true,
                ..Default::default()
            };
            let batch = KvEventBatch {
                sequence_number: 1,
                dp_rank: Some(0),
                load: Some(load.clone()),
                ..Default::default()
            };
            let now = Instant::now();
            Rounds::forward_record(&sub, &batch, &load, now, now);
        });
        after_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("queue-based Wedged report committed and holding guard");

        assert_eq!(old1.stall_reason(), Some(StallReason::Wedged));
        assert!(
            !rt1.engine_stalled(),
            "queue-based Wedged veto must not set engine_stalled"
        );

        tok_resume_tx.send(()).unwrap();
        token_thread.join().unwrap();

        assert!(new1.inherit_shared_state_from(old1.as_ref()));
        assert_eq!(
            new1.stall_reason(),
            Some(StallReason::Wedged),
            "same-engine key rotation must not clear newer queue-based Wedged veto with older token"
        );
        assert!(
            !rt1.engine_stalled(),
            "recording queue veto generation must keep engine_stalled false"
        );
        assert!(!new1.published_available());
        assert!(!new1.is_available());

        old1.abort_background_tasks();
        resume_tx.send(()).unwrap();
        load_thread.join().unwrap();

        assert_eq!(new1.stall_reason(), Some(StallReason::Wedged));
        assert!(!rt1.engine_stalled());

        rt1.note_tracked_ended();
        liveness::sweep(&new1);
        assert_eq!(
            new1.stall_reason(),
            None,
            "drained sweep must still clear queue-based Wedged once tracked load drains"
        );
        assert!(new1.published_available());
        assert!(new1.is_available());

        let url2 = "grpc://w-queue-wedge-drop:9000";
        let w2 = build(url2, "grpc://eng-queue-wedge-drop:9000", "k1");
        registry.register(Arc::clone(&w2)).expect("register w2");
        let rt2 = w2.runtime_state().unwrap();
        rt2.note_load_record();

        let (tok2_paused_tx, tok2_paused_rx) = std_mpsc::channel();
        let (tok2_resume_tx, tok2_resume_rx) = std_mpsc::channel();
        let (w2_tok, rt2_tok) = (Arc::clone(&w2), Arc::clone(&rt2));
        let token_thread2 = std::thread::spawn(move || {
            LIVENESS_GUARD_HOOK.with(|slot| {
                *slot.borrow_mut() = Some(Box::new(move || {
                    tok2_paused_tx.send(()).unwrap();
                    tok2_resume_rx
                        .recv_timeout(Duration::from_secs(5))
                        .expect("second token resumed");
                }));
            });
            liveness::on_token_progress_on(&rt2_tok, &w2_tok, liveness::now_ms());
            LIVENESS_GUARD_HOOK.with(|slot| *slot.borrow_mut() = None);
        });
        tok2_paused_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("second token paused after capturing generation 0");

        rt2.note_tracked_started_at(1);
        rt2.set_progress_stamps_for_test(1);

        let (after2_tx, after2_rx) = std_mpsc::channel();
        let (resume2_tx, resume2_rx) = std_mpsc::channel();
        let post_sink2: Arc<dyn PushedLoadSink> = Arc::new(PostPushPausingLoadSink {
            inner: Arc::clone(&monitor) as Arc<dyn PushedLoadSink>,
            after_push: Mutex::new(Some(after2_tx)),
            resume: Mutex::new(Some(resume2_rx)),
        });
        let w2_load = Arc::clone(&w2);
        let p2 = Arc::clone(&post_sink2);
        let handle2 = tokio::runtime::Handle::current();
        let load_thread2 = std::thread::spawn(move || {
            let _enter = handle2.enter();
            let sink: Weak<dyn PushedLoadSink> = Arc::downgrade(&p2);
            let avail = parking_lot::Mutex::new(());
            let sub = WorkerSubscription {
                worker: &w2_load,
                worker_url: w2_load.url(),
                roster: Arc::new(ArcSwap::from_pointee(EngineRoster::from_workers(&[
                    Arc::clone(&w2_load),
                ]))),
                role: Role::<Said>::Loads,
                model_id: "m",
                load_sink: Some(&sink),
                wake: None,
                avail: &avail,
                incarnation: AtomicU64::new(0),
            };
            let load = EngineLoad {
                running_requests: 1,
                waiting_requests: 1,
                engine_silence_ms: None,
                load_only: true,
                ..Default::default()
            };
            let batch = KvEventBatch {
                sequence_number: 1,
                dp_rank: Some(0),
                load: Some(load.clone()),
                ..Default::default()
            };
            let now = Instant::now();
            Rounds::forward_record(&sub, &batch, &load, now, now);
        });
        after2_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("second queue-based Wedged report committed and holding guard");

        tok2_resume_tx.send(()).unwrap();
        token_thread2.join().unwrap();

        resume2_tx.send(()).unwrap();
        load_thread2.join().unwrap();

        assert_eq!(
            w2.stall_reason(),
            Some(StallReason::Wedged),
            "LoadGuard drop must not clear newer queue-based Wedged veto with older token"
        );
        assert!(!rt2.engine_stalled());
        assert!(!w2.published_available());
        assert!(!w2.is_available());

        liveness::on_token_progress_on(&rt2, &w2, liveness::now_ms());
        assert_eq!(
            w2.stall_reason(),
            None,
            "fresh token arriving after queue-based Wedged veto must still clear it"
        );
        assert!(w2.published_available());
        assert!(w2.is_available());
    }

    #[tokio::test]
    async fn poll_and_sweep_confirming_existing_wedged_invalidate_older_deferred_token_across_key_rotation(
    ) {
        use crate::{
            health::liveness::tests::{LivenessHook, LIVENESS_HOOK},
            worker::WorkerSpec,
        };

        let build = |url: &str, engine: &str, key: &str| -> Arc<dyn Worker> {
            let mut spec = WorkerSpec::new(url);
            spec.connection_mode = ConnectionMode::Grpc;
            spec.runtime_type = RuntimeType::Sglang;
            spec.dp_base_url = Some(engine.to_string());
            spec.api_key = Some(key.to_string());
            let w: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::from_spec(spec)
                    .health_config(no_health_check())
                    .build(),
            );
            w.set_status(WorkerStatus::Ready);
            w
        };

        let registry = Arc::new(WorkerRegistry::new());
        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::new(LoadReaders::Blind),
            1,
            false,
            false,
        ));

        let run_case = |url: &str,
                        engine: &str,
                        initial_engine_stalled: bool,
                        tracked_count: usize,
                        confirm: fn(&Arc<dyn Worker>, &Arc<WorkerRuntime>)| {
            let old = build(url, engine, "k1");
            let new = build(url, engine, "k2");
            let rt = old.runtime_state().unwrap();
            rt.note_load_record();
            if initial_engine_stalled {
                rt.note_engine_stall(true);
            }
            old.set_stall(Some(StallReason::Wedged));

            let (tok_paused_tx, tok_paused_rx) = std_mpsc::channel();
            let (tok_resume_tx, tok_resume_rx) = std_mpsc::channel();
            let (old_tok, rt_tok) = (Arc::clone(&old), Arc::clone(&rt));
            let token_thread = std::thread::spawn(move || {
                LIVENESS_HOOK.with(|slot| {
                    *slot.borrow_mut() = Some(Box::new(move |at| {
                        if at == LivenessHook::TokenBeforeLivenessLock {
                            tok_paused_tx.send(()).unwrap();
                            tok_resume_rx
                                .recv_timeout(Duration::from_secs(5))
                                .expect("token resumed");
                        }
                    }));
                });
                liveness::on_token_progress_on(&rt_tok, &old_tok, liveness::now_ms());
                LIVENESS_HOOK.with(|slot| *slot.borrow_mut() = None);
            });
            tok_paused_rx
                .recv_timeout(Duration::from_secs(5))
                .expect("token paused before liveness lock");

            rt.set_last_contact_for_test(1);

            let (fail_paused_tx, fail_paused_rx) = std_mpsc::channel();
            let (fail_resume_tx, fail_resume_rx) = std_mpsc::channel();
            let old_fail = Arc::clone(&old);
            let fail_thread = std::thread::spawn(move || {
                LIVENESS_HOOK.with(|slot| {
                    *slot.borrow_mut() = Some(Box::new(move |at| {
                        if at == LivenessHook::FailureBeforeLivenessLock {
                            fail_paused_tx.send(()).unwrap();
                            fail_resume_rx
                                .recv_timeout(Duration::from_secs(5))
                                .expect("disconnect resumed");
                        }
                    }));
                });
                liveness::on_contact_failed(&old_fail, "primary transport");
                LIVENESS_HOOK.with(|slot| *slot.borrow_mut() = None);
            });
            fail_paused_rx
                .recv_timeout(Duration::from_secs(5))
                .expect("disconnect queued before liveness lock");

            tok_resume_tx.send(()).unwrap();
            token_thread.join().unwrap();
            assert_eq!(old.stall_reason(), Some(StallReason::Wedged));

            assert!(new.inherit_shared_state_from(old.as_ref()));
            old.abort_background_tasks();
            registry.register(Arc::clone(&new)).expect("register new");
            assert_eq!(new.stall_reason(), Some(StallReason::Wedged));

            let (after_tx, after_rx) = std_mpsc::channel();
            let (resume_tx, resume_rx) = std_mpsc::channel();
            let post_sink: Arc<dyn PushedLoadSink> = Arc::new(PostPushPausingLoadSink {
                inner: Arc::clone(&monitor) as Arc<dyn PushedLoadSink>,
                after_push: Mutex::new(Some(after_tx)),
                resume: Mutex::new(Some(resume_rx)),
            });
            let new_load = Arc::clone(&new);
            let p = Arc::clone(&post_sink);
            let handle = tokio::runtime::Handle::current();
            let load_thread = std::thread::spawn(move || {
                let _enter = handle.enter();
                let sink: Weak<dyn PushedLoadSink> = Arc::downgrade(&p);
                let avail = parking_lot::Mutex::new(());
                let sub = WorkerSubscription {
                    worker: &new_load,
                    worker_url: new_load.url(),
                    roster: Arc::new(ArcSwap::from_pointee(EngineRoster::from_workers(&[
                        Arc::clone(&new_load),
                    ]))),
                    role: Role::<Said>::Loads,
                    model_id: "m",
                    load_sink: Some(&sink),
                    wake: None,
                    avail: &avail,
                    incarnation: AtomicU64::new(0),
                };
                let load = EngineLoad {
                    running_requests: 0,
                    waiting_requests: 0,
                    engine_silence_ms: None,
                    load_only: true,
                    ..Default::default()
                };
                let batch = KvEventBatch {
                    sequence_number: 1,
                    dp_rank: Some(64),
                    load: Some(load.clone()),
                    ..Default::default()
                };
                let now = Instant::now();
                Rounds::forward_record(&sub, &batch, &load, now, now);
            });
            after_rx
                .recv_timeout(Duration::from_secs(5))
                .expect("rejected rank-64 report holding LoadGuard");

            fail_resume_tx.send(()).unwrap();
            fail_thread.join().unwrap();
            assert_eq!(new.stall_reason(), Some(StallReason::Wedged));

            for _ in 0..tracked_count {
                rt.note_tracked_started_at(1);
            }
            rt.set_progress_stamps_for_test(1);
            confirm(&new, &rt);
            assert_eq!(new.stall_reason(), Some(StallReason::Wedged));
            assert_eq!(rt.engine_stalled(), initial_engine_stalled);

            resume_tx.send(()).unwrap();
            load_thread.join().unwrap();

            assert_eq!(
                new.stall_reason(),
                Some(StallReason::Wedged),
                "{url}: confirming existing Wedged veto must invalidate older deferred token before LoadGuard drop"
            );
            assert_eq!(rt.engine_stalled(), initial_engine_stalled);
            assert!(!new.published_available());
            assert!(!new.is_available());

            liveness::on_token_progress_on(&rt, &new, liveness::now_ms());
            assert_eq!(new.stall_reason(), None);
            assert!(!rt.engine_stalled());
            assert!(new.published_available());
            assert!(new.is_available());
        };

        run_case(
            "grpc://w-poll-confirm-stalled:9000",
            "grpc://eng-poll-confirm-stalled:9000",
            true,
            1,
            |w, rt| liveness::on_load_poll(w, Some(rt), 1),
        );
        run_case(
            "grpc://w-poll-confirm-queue:9000",
            "grpc://eng-poll-confirm-queue:9000",
            false,
            1,
            |w, rt| liveness::on_load_poll(w, Some(rt), 1),
        );
        run_case(
            "grpc://w-sweep-confirm-pile:9000",
            "grpc://eng-sweep-confirm-pile:9000",
            false,
            4,
            |w, _| liveness::sweep(w),
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn old_token_deferred_behind_pushed_load_guard_does_not_clear_local_queue_veto() {
        let w: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://w-old-tok-defer-queue:9000")
                .connection_mode(ConnectionMode::Grpc)
                .health_config(no_health_check())
                .build(),
        );
        w.set_status(WorkerStatus::Ready);
        let registry = Arc::new(WorkerRegistry::new());
        registry.register(Arc::clone(&w)).expect("register worker");
        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::new(LoadReaders::Blind),
            1,
            false,
            false,
        ));
        let rt = w.runtime_state().unwrap();
        rt.note_load_record();
        rt.note_engine_stall(true);
        w.set_stall(Some(StallReason::Wedged));

        let old_ms = liveness::now_ms().saturating_sub(10_000).max(1);
        rt.note_tracked_started_at(old_ms);
        rt.set_progress_stamps_for_test(old_ms);
        w.engine_activity().unwrap().note_engine_progress_at(old_ms);

        let (entered_tx, entered_rx) = std_mpsc::channel();
        let (resume_tx, resume_rx) = std_mpsc::channel();
        let pausing: Arc<dyn PushedLoadSink> = Arc::new(PausingLoadSink {
            inner: Arc::clone(&monitor) as Arc<dyn PushedLoadSink>,
            entered: Mutex::new(Some(entered_tx)),
            resume: Mutex::new(Some(resume_rx)),
        });
        let w_load = Arc::clone(&w);
        let sink_arc = Arc::clone(&pausing);
        let handle = tokio::runtime::Handle::current();
        let load_thread = std::thread::spawn(move || {
            let _enter = handle.enter();
            let sink: Weak<dyn PushedLoadSink> = Arc::downgrade(&sink_arc);
            let avail = parking_lot::Mutex::new(());
            let sub = WorkerSubscription {
                worker: &w_load,
                worker_url: w_load.url(),
                roster: Arc::new(ArcSwap::from_pointee(EngineRoster::from_workers(&[
                    Arc::clone(&w_load),
                ]))),
                role: Role::<Said>::Loads,
                model_id: "m",
                load_sink: Some(&sink),
                wake: None,
                avail: &avail,
                incarnation: AtomicU64::new(0),
            };
            let load = EngineLoad {
                running_requests: 1,
                waiting_requests: 1,
                engine_silence_ms: None,
                load_only: true,
                ..Default::default()
            };
            let batch = KvEventBatch {
                sequence_number: 1,
                dp_rank: Some(0),
                load: Some(load.clone()),
                ..Default::default()
            };
            let now = Instant::now();
            Rounds::forward_record(&sub, &batch, &load, now, now);
        });
        entered_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("pushed load report holding LoadGuard before on_load_report_on");

        // Delayed old token resumes after on_load_contact bumped load_report_seq and defers.
        liveness::on_token_contact_on(&rt, &w, old_ms);
        assert_eq!(w.stall_reason(), Some(StallReason::Wedged));

        // Pushed report evaluates waiting=1 (local queue veto on old_ms) and drops LoadGuard.
        resume_tx.send(()).unwrap();
        load_thread.join().unwrap();

        assert_eq!(
            w.stall_reason(),
            Some(StallReason::Wedged),
            "old token deferred behind pushed LoadGuard must not clear local queue veto when guard drops"
        );
        assert!(!w.published_available());
        assert!(!w.is_available());

        // A genuinely fresh token still recovers.
        liveness::on_token_progress_on(&rt, &w, liveness::now_ms());
        assert_eq!(w.stall_reason(), None);
        assert!(w.published_available());
        assert!(w.is_available());
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn mixed_queue_and_engine_silence_push_after_token_keeps_local_wedge_and_allows_drained_recovery(
    ) {
        let run_case = |url: &str, pre_engine_stalled: bool, deliver_token: bool| {
            let w: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new(url)
                    .connection_mode(ConnectionMode::Grpc)
                    .health_config(no_health_check())
                    .build(),
            );
            w.set_status(WorkerStatus::Ready);
            let registry = Arc::new(WorkerRegistry::new());
            registry.register(Arc::clone(&w)).expect("register worker");
            let monitor = Arc::new(WorkerMonitor::new(
                Arc::clone(&registry),
                Arc::new(LoadReaders::Blind),
                1,
                false,
                false,
            ));
            let rt = w.runtime_state().unwrap();
            rt.note_load_record();
            if pre_engine_stalled {
                rt.note_engine_stall(true);
            }
            w.set_stall(Some(StallReason::Wedged));

            let old_ms = liveness::now_ms().saturating_sub(10_000).max(1);
            rt.note_tracked_started_at(old_ms);
            rt.set_progress_stamps_for_test(old_ms);

            let (entered_tx, entered_rx) = std_mpsc::channel();
            let (resume_tx, resume_rx) = std_mpsc::channel();
            let pausing: Arc<dyn PushedLoadSink> = Arc::new(PausingLoadSink {
                inner: Arc::clone(&monitor) as Arc<dyn PushedLoadSink>,
                entered: Mutex::new(Some(entered_tx)),
                resume: Mutex::new(Some(resume_rx)),
            });
            let w_load = Arc::clone(&w);
            let sink_arc = Arc::clone(&pausing);
            let handle = tokio::runtime::Handle::current();
            let load_thread = std::thread::spawn(move || {
                let _enter = handle.enter();
                let sink: Weak<dyn PushedLoadSink> = Arc::downgrade(&sink_arc);
                let avail = parking_lot::Mutex::new(());
                let sub = WorkerSubscription {
                    worker: &w_load,
                    worker_url: w_load.url(),
                    roster: Arc::new(ArcSwap::from_pointee(EngineRoster::from_workers(&[
                        Arc::clone(&w_load),
                    ]))),
                    role: Role::<Said>::Loads,
                    model_id: "m",
                    load_sink: Some(&sink),
                    wake: None,
                    avail: &avail,
                    incarnation: AtomicU64::new(0),
                };
                let load = EngineLoad {
                    running_requests: 1,
                    waiting_requests: 1,
                    engine_silence_ms: Some(5_000),
                    engine_reports_steps: Some(true),
                    load_only: true,
                    ..Default::default()
                };
                let batch = KvEventBatch {
                    sequence_number: 1,
                    dp_rank: Some(0),
                    load: Some(load.clone()),
                    ..Default::default()
                };
                let now = Instant::now();
                Rounds::forward_record(&sub, &batch, &load, now, now);
            });
            entered_rx
                .recv_timeout(Duration::from_secs(5))
                .expect("mixed push holding LoadGuard before on_load_report_on");

            if deliver_token {
                liveness::on_token_progress_on(&rt, &w, liveness::now_ms());
                assert_eq!(w.stall_reason(), Some(StallReason::Wedged));
                // Simulate advancing past the wedge bound after the token while stream stays active.
                rt.set_progress_stamps_for_test(old_ms);
            }

            resume_tx.send(()).unwrap();
            load_thread.join().unwrap();

            assert_eq!(
                w.stall_reason(),
                Some(StallReason::Wedged),
                "{url}: local queue veto must remain standing while stream is active"
            );
            assert_eq!(
                rt.engine_stalled(),
                !deliver_token,
                "{url}: engine_stalled must be ordered by report receipt against post-receipt token"
            );

            rt.note_tracked_ended();
            liveness::sweep(&w);
            if deliver_token {
                assert_eq!(
                    w.stall_reason(),
                    None,
                    "{url}: drained worker must recover when pre-token engine_silence was obsolete"
                );
                assert!(w.published_available());
                assert!(w.is_available());
            } else {
                assert_eq!(
                    w.stall_reason(),
                    Some(StallReason::Wedged),
                    "{url}: genuine engine_silence without post-receipt token must keep drained worker Wedged"
                );
            }
        };

        run_case("grpc://w-mixed-local:9000", false, true);
        run_case("grpc://w-mixed-pre-stalled:9000", true, true);
        run_case("grpc://w-mixed-no-token:9000", false, false);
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

        let sink = Arc::new(Said::default());
        let sub = WorkerSubscription {
            worker: &workers[0],
            worker_url: workers[0].url(),
            roster: Arc::new(ArcSwap::from_pointee(EngineRoster::from_workers(&workers))),
            role: Role::Index { sink: &sink, id: 7 },
            model_id: "m",
            load_sink: None,
            wake: None,
            avail: &parking_lot::Mutex::new(()),
            incarnation: AtomicU64::new(0),
        };

        let drain_one = |batch: KvEventBatch| async {
            let (_transport, client) = connected(Script::Stream(vec![Ok(batch)]));
            let (_keep, mut shutdown_rx) = oneshot::channel();
            let Subscribed::Stream(stream) = subscribe_with_deadline(
                client.as_ref(),
                (0, 0),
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
                Rounds::drain_stream(
                    &sub,
                    stream,
                    Instant::now(),
                    &mut snapshot,
                    &mut shutdown_rx,
                ),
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

    #[tokio::test(start_paused = true)]
    async fn take_resync_reconnects_open_stream_and_ignores_closed_watch() {
        use std::sync::atomic::{AtomicU64, Ordering};

        use tokio::sync::watch;

        let runtime_thread = std::thread::current().id();

        struct ResyncSink {
            cursor: AtomicU64,
            requested: AtomicU64,
            applied: AtomicU64,
            tx: Mutex<Option<watch::Sender<u64>>>,
            resync_threads: Mutex<Vec<std::thread::ThreadId>>,
        }

        impl ResyncSink {
            fn trigger(&self) {
                let next = self.requested.fetch_add(1, Ordering::SeqCst) + 1;
                if let Some(tx) = self.tx.lock().unwrap().as_ref() {
                    tx.send_replace(next);
                }
            }
        }

        impl KvEventSink for ResyncSink {
            type Batch = KvEventBatch;
            type Id = u8;

            fn admit(&self, _: u8, _: u16, facts: BatchFacts, _: &KvEventBatch) -> BatchOutcome {
                self.cursor.store(facts.sequence, Ordering::SeqCst);
                BatchOutcome::Applied
            }

            fn reconnected(&self, _: u8) {}

            fn resync(&self, _: u8, _: Option<u16>, _: ResyncReason) {}

            fn take_resync(&self, _: u8) -> Option<ResyncWatch> {
                self.resync_threads
                    .lock()
                    .unwrap()
                    .push(std::thread::current().id());
                let req = self.requested.load(Ordering::SeqCst);
                let prev = self.applied.swap(req, Ordering::SeqCst);
                let resynced = prev != req;
                if resynced {
                    self.cursor.store(0, Ordering::SeqCst);
                }
                let changes = self.tx.lock().unwrap().as_ref()?.subscribe();
                Some(ResyncWatch {
                    changes,
                    applied: req,
                    resynced,
                })
            }

            fn cursor(&self, _: u8, _: u16) -> Option<KvCursor> {
                Some(KvCursor {
                    applied: self.cursor.load(Ordering::SeqCst),
                    ..KvCursor::default()
                })
            }

            fn removed(&self, _: u8) {}

            fn block_size(&self, _: &str) -> Option<u32> {
                None
            }

            fn set_block_size(&self, _: &str, _: u32) {}
        }

        let (tx, _) = watch::channel(0_u64);
        let sink = Arc::new(ResyncSink {
            cursor: AtomicU64::new(0),
            requested: AtomicU64::new(0),
            applied: AtomicU64::new(0),
            tx: Mutex::new(Some(tx)),
            resync_threads: Mutex::new(Vec::new()),
        });
        let (worker, engine) = connected(Script::Sequence(vec![
            Script::StreamOpen(vec![Ok(KvEventBatch {
                publisher_incarnation: 77,
                ..stored_batch(&[(1, 16)])
            })]),
            Script::Open,
        ]));
        let (shutdown_tx, mut shutdown_rx) = oneshot::channel();
        let task = {
            let worker = Arc::clone(&worker);
            let sink = Arc::clone(&sink);
            #[expect(
                clippy::disallowed_methods,
                reason = "the case stops the loop and awaits its task"
            )]
            tokio::spawn(async move {
                let mut backoff = Backoff::new();
                let url = worker.url().to_string();
                let roster = EngineRoster::single_cell(&worker);
                Rounds::subscription_loop(
                    worker,
                    url,
                    roster,
                    Some((sink, 1)),
                    "m".to_string(),
                    &mut shutdown_rx,
                    None,
                    &mut backoff,
                    |_| {},
                    &parking_lot::Mutex::new(()),
                )
                .await;
            })
        };

        tokio::time::timeout(Duration::from_secs(5), engine.wait_calls(1))
            .await
            .expect("first stream subscribes");
        tokio::time::timeout(Duration::from_secs(5), async {
            while sink.cursor.load(Ordering::SeqCst) != 1 {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .expect("first batch applied");

        sink.trigger();
        let calls = tokio::time::timeout(Duration::from_secs(5), engine.wait_calls(2))
            .await
            .expect("in-place resync reconnects immediately");
        assert_eq!(
            (
                calls[1].start_sequence_number,
                calls[1].publisher_incarnation
            ),
            (0, 0)
        );
        {
            let threads = sink.resync_threads.lock().unwrap();
            assert!(threads.len() >= 2);
            for &tid in threads.iter() {
                assert_ne!(
                    tid, runtime_thread,
                    "take_resync must run on the blocking pool, not the Tokio worker thread"
                );
            }
        }

        // Dropping the sender without advancing the revision must not trigger a spurious reconnect.
        sink.tx.lock().unwrap().take();
        tokio::time::sleep(Duration::from_secs(2)).await;
        assert_eq!(engine.calls().len(), 2);

        let _ = shutdown_tx.send(());
        task.await.expect("task joins cleanly");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn stalled_kv_event_reader_bounds_buffered_load_sampled_at_and_preserves_dispatch_credit()
    {
        use std::sync::atomic::{AtomicBool, Ordering};

        use tokio::sync::mpsc;

        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://stalled-events:9000")
                .connection_mode(ConnectionMode::Grpc)
                .health_config(no_health_check())
                .build(),
        );
        let registry = Arc::new(WorkerRegistry::new());
        registry.register(Arc::clone(&worker)).expect("register");
        worker.enable_load_timeline();
        // Give the timeline a baseline earlier than PUSHED_ONE_WAY_MARGIN so load_at_window finds it.
        tokio::time::sleep(Duration::from_millis(35)).await;

        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::new(LoadReaders::Blind),
            1,
            false,
            false,
        ));
        let (tx, rx) = mpsc::unbounded_channel::<Result<KvEventBatch, Status>>();
        let stream = Box::pin(futures::stream::unfold(rx, |mut rx| async move {
            rx.recv().await.map(|item| (item, rx))
        }));

        let sample_time = Arc::new(Mutex::new(None::<Instant>));
        let dispatch_time = Arc::new(Mutex::new(None::<Instant>));
        let sink = Arc::new(Said {
            in_admit: Some(Box::new({
                let tx = Mutex::new(Some(tx.clone()));
                let worker = Arc::clone(&worker);
                let sample_time = Arc::clone(&sample_time);
                let dispatch_time = Arc::clone(&dispatch_time);
                let stalled = Arc::new(AtomicBool::new(false));
                move || {
                    if stalled.swap(true, Ordering::Relaxed) {
                        return;
                    }
                    // Enqueue a load record right as the 200ms stall begins, before dispatch.
                    *sample_time.lock().expect("sample lock") = Some(Instant::now());
                    let sender = tx.lock().expect("tx lock").take().expect("buffered sender");
                    sender
                        .send(Ok(KvEventBatch {
                            sequence_number: 1,
                            dp_rank: Some(0),
                            load: Some(EngineLoad {
                                running_requests: 0,
                                age_ms: 0,
                                load_only: true,
                                ..Default::default()
                            }),
                            ..Default::default()
                        }))
                        .expect("send buffered load");
                    drop(sender);
                    std::thread::sleep(Duration::from_millis(50));
                    worker.increment_load();
                    *dispatch_time.lock().expect("dispatch lock") = Some(Instant::now());
                    std::thread::sleep(Duration::from_millis(150));
                }
            })),
            ..Said::default()
        });

        let sink_weak: Weak<dyn PushedLoadSink> =
            Arc::downgrade(&monitor) as Weak<dyn PushedLoadSink>;
        let sub = WorkerSubscription {
            worker: &worker,
            worker_url: worker.url(),
            roster: EngineRoster::single_cell(&worker),
            role: Role::Index { sink: &sink, id: 7 },
            model_id: "m",
            load_sink: Some(&sink_weak),
            wake: None,
            avail: &parking_lot::Mutex::new(()),
            incarnation: AtomicU64::new(0),
        };

        let feeder = {
            let tx = tx.clone();
            #[expect(
                clippy::disallowed_methods,
                reason = "the test awaits this feeder task before returning"
            )]
            tokio::spawn(async move {
                // Wait briefly so drain_stream observes Poll::Pending before batch 1 arrives.
                tokio::time::sleep(Duration::from_millis(20)).await;
                let mut event = stored_batch(&[(7, 16)]);
                event.dp_rank = Some(0);
                tx.send(Ok(event)).expect("send event batch");
                // Drop feeder's sender; the sink closure drops the last sender once admit runs.
            })
        };
        drop(tx);

        let mut snapshot = None;
        let (_keep, mut shutdown_rx) = oneshot::channel();
        let drained = tokio::time::timeout(
            Duration::from_secs(5),
            Rounds::drain_stream(
                &sub,
                stream,
                Instant::now(),
                &mut snapshot,
                &mut shutdown_rx,
            ),
        )
        .await
        .expect("drain finishes");
        feeder.await.expect("feeder");
        assert!(matches!(
            drained,
            Drained::Ended {
                result: StreamResult::Ended,
                applied: true,
            }
        ));

        monitor.flush_pushed_for_test();
        let snap = monitor.load_snapshot();
        let (report, sampled_at, local_at_sample) = snap
            .report_for_worker(&worker)
            .expect("published pushed report");
        let produced_at = sample_time
            .lock()
            .expect("sample lock")
            .expect("sample recorded");
        let dispatched_at = dispatch_time
            .lock()
            .expect("dispatch lock")
            .expect("dispatch recorded");
        assert_eq!(report.loads[0].num_running_reqs, 0);
        assert!(
            sampled_at <= produced_at,
            "buffered load sampled_at jumped ahead of production under 200ms reader stall: \
             sampled_at={sampled_at:?}, produced_at={produced_at:?}"
        );
        assert!(
            sampled_at < dispatched_at,
            "buffered load sampled_at must stay before the post-sample dispatch"
        );
        assert_eq!(
            local_at_sample,
            Some(0),
            "dispatch credit for the post-sample request must not be prematurely cleared"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn stalled_loads_only_reader_bounds_buffered_lag_and_preserves_unbuffered_steady_state() {
        use std::pin::Pin;

        use tokio::sync::{mpsc, Notify};

        use crate::load::monitor::PUSHED_ONE_WAY_MARGIN;

        struct NotifyingRx {
            rx: mpsc::UnboundedReceiver<Result<KvEventBatch, Status>>,
            on_pending: Arc<Notify>,
        }

        impl Stream for NotifyingRx {
            type Item = Result<KvEventBatch, Status>;

            fn poll_next(
                mut self: Pin<&mut Self>,
                cx: &mut Context<'_>,
            ) -> Poll<Option<Self::Item>> {
                match self.rx.poll_recv(cx) {
                    Poll::Pending => {
                        self.on_pending.notify_one();
                        Poll::Pending
                    }
                    Poll::Ready(item) => Poll::Ready(item),
                }
            }
        }

        struct SlowFirstSink {
            inner: Arc<WorkerMonitor>,
            stalled: Mutex<bool>,
            on_stall: Box<dyn Fn() + Send + Sync>,
            delivered: mpsc::UnboundedSender<u64>,
        }

        impl PushedLoadSink for SlowFirstSink {
            fn push_load(
                self: Arc<Self>,
                worker: &Arc<dyn Worker>,
                dp_rank: i32,
                record: &EngineLoad,
                received_at: Instant,
            ) {
                self.push_load_sent_by(worker, dp_rank, record, received_at, received_at);
            }

            fn push_load_sent_by(
                self: Arc<Self>,
                worker: &Arc<dyn Worker>,
                dp_rank: i32,
                record: &EngineLoad,
                received_at: Instant,
                sent_by: Instant,
            ) {
                Arc::clone(&self.inner).push_load_sent_by(
                    worker,
                    dp_rank,
                    record,
                    received_at,
                    sent_by,
                );
                if record.sample == 2 {
                    let mut done = self.stalled.lock().expect("stall lock");
                    if !*done {
                        *done = true;
                        (self.on_stall)();
                    }
                }
                let _ = self.delivered.send(record.sample);
            }

            fn stream_connected(&self, worker: &Arc<dyn Worker>) {
                self.inner.stream_connected(worker);
            }
        }

        async fn wait_pending(notify: &Notify) {
            tokio::time::timeout(Duration::from_secs(5), notify.notified())
                .await
                .expect("drain task reaches Poll::Pending");
        }

        async fn expect_delivered(rx: &mut mpsc::UnboundedReceiver<u64>, expected: u64) {
            let got = tokio::time::timeout(Duration::from_secs(5), rx.recv())
                .await
                .expect("drain task delivers sample before timeout");
            assert_eq!(got, Some(expected));
        }

        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://stalled-loads:9000")
                .connection_mode(ConnectionMode::Grpc)
                .health_config(no_health_check())
                .build(),
        );
        let registry = Arc::new(WorkerRegistry::new());
        registry.register(Arc::clone(&worker)).expect("register");
        worker.enable_load_timeline();
        tokio::time::sleep(Duration::from_millis(35)).await;

        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::new(LoadReaders::Blind),
            1,
            false,
            false,
        ));
        let (tx, rx) = mpsc::unbounded_channel::<Result<KvEventBatch, Status>>();
        let on_pending = Arc::new(Notify::new());
        let stream = NotifyingRx {
            rx,
            on_pending: Arc::clone(&on_pending),
        };

        let sample3_at = Arc::new(Mutex::new(None::<Instant>));
        let (delivered_tx, mut delivered_rx) = mpsc::unbounded_channel();
        let load_batch = |sample: u64, running: u32, age_ms: u32| KvEventBatch {
            dp_rank: Some(0),
            load: Some(EngineLoad {
                running_requests: running,
                age_ms,
                sample,
                load_only: true,
                ..Default::default()
            }),
            ..Default::default()
        };

        let sink = Arc::new(SlowFirstSink {
            inner: Arc::clone(&monitor),
            stalled: Mutex::new(false),
            on_stall: Box::new({
                let tx = Mutex::new(Some(tx.clone()));
                let worker = Arc::clone(&worker);
                let sample3_at = Arc::clone(&sample3_at);
                move || {
                    *sample3_at.lock().expect("sample3 lock") = Some(Instant::now());
                    let sender = tx.lock().expect("tx lock").take().expect("sample 3 sender");
                    sender.send(Ok(load_batch(3, 3, 0))).expect("send sample 3");
                    drop(sender);
                    std::thread::sleep(Duration::from_millis(50));
                    worker.increment_load();
                    std::thread::sleep(Duration::from_millis(150));
                }
            }),
            delivered: delivered_tx,
        });
        let sink_weak: Weak<dyn PushedLoadSink> = Arc::downgrade(&sink) as Weak<dyn PushedLoadSink>;
        let (_keep, mut shutdown_rx) = oneshot::channel();
        let drain_task = {
            let worker = Arc::clone(&worker);
            #[expect(
                clippy::disallowed_methods,
                reason = "the test closes the stream and awaits this drain task"
            )]
            tokio::spawn(async move {
                let sub = WorkerSubscription {
                    worker: &worker,
                    worker_url: worker.url(),
                    roster: EngineRoster::single_cell(&worker),
                    role: Role::<Said>::Loads,
                    model_id: "m",
                    load_sink: Some(&sink_weak),
                    wake: None,
                    avail: &parking_lot::Mutex::new(()),
                    incarnation: AtomicU64::new(0),
                };
                let mut snapshot = None;
                Rounds::drain_stream(
                    &sub,
                    stream,
                    Instant::now(),
                    &mut snapshot,
                    &mut shutdown_rx,
                )
                .await
            })
        };

        // Phase 1: normal unbuffered steady state with a tolerance-free send bracket.
        wait_pending(&on_pending).await;
        let before1 = Instant::now();
        tx.send(Ok(load_batch(1, 2, 10))).expect("send sample 1");
        let after1 = Instant::now();
        expect_delivered(&mut delivered_rx, 1).await;
        monitor.flush_pushed_for_test();
        let (_, sampled1, _) = monitor
            .load_snapshot()
            .report_for_worker(&worker)
            .expect("sample 1 published");
        let reconstructed1 = sampled1 + Duration::from_millis(10) + PUSHED_ONE_WAY_MARGIN;
        assert!(
            (before1..=after1).contains(&reconstructed1),
            "unbuffered steady-state sample anchor must land inside send bracket: \
             reconstructed={reconstructed1:?}, send=[{before1:?}, {after1:?}]"
        );

        // Phase 2: reader stalls 200ms after sample 2 while sample 3 (distinct running count) sits buffered.
        wait_pending(&on_pending).await;
        tx.send(Ok(load_batch(2, 0, 0))).expect("send sample 2");
        expect_delivered(&mut delivered_rx, 2).await;
        expect_delivered(&mut delivered_rx, 3).await;
        monitor.flush_pushed_for_test();
        let snap3 = monitor.load_snapshot();
        let (report3, sampled3, local3) = snap3
            .report_for_worker(&worker)
            .expect("sample 3 published");
        assert_eq!(
            report3.loads[0].num_running_reqs, 3,
            "buffered sample 3 must be published rather than dropped"
        );
        let produced3 = sample3_at
            .lock()
            .expect("sample3 lock")
            .expect("sample 3 sent");
        assert!(
            sampled3 <= produced3,
            "buffered sample 3 jumped ahead under 200ms stall: sampled3={sampled3:?}, produced3={produced3:?}"
        );
        assert_eq!(
            local3,
            Some(0),
            "post-sample dispatch credit must remain intact under loads-only stall"
        );

        // Phase 3: after draining to Poll::Pending, unbuffered streaming recovers immediately.
        wait_pending(&on_pending).await;
        let before4 = Instant::now();
        tx.send(Ok(load_batch(4, 1, 10))).expect("send sample 4");
        let after4 = Instant::now();
        expect_delivered(&mut delivered_rx, 4).await;
        monitor.flush_pushed_for_test();
        let (_, sampled4, local4) = monitor
            .load_snapshot()
            .report_for_worker(&worker)
            .expect("sample 4 published");
        let reconstructed4 = sampled4 + Duration::from_millis(10) + PUSHED_ONE_WAY_MARGIN;
        assert!(
            (before4..=after4).contains(&reconstructed4),
            "post-stall unbuffered sample anchor must recover inside send bracket: \
             reconstructed={reconstructed4:?}, send=[{before4:?}, {after4:?}]"
        );
        assert_eq!(local4, Some(1), "fresh post-stall sample sees the dispatch");

        drop(tx);
        let drained = tokio::time::timeout(Duration::from_secs(5), drain_task)
            .await
            .expect("drain task finishes")
            .expect("drain task ok");
        assert!(matches!(
            drained,
            Drained::Ended {
                result: StreamResult::Ended,
                applied: true,
            }
        ));
    }

    #[test]
    fn receipt_clock_bounds_buffered_bursts_and_wake_delays_without_shifting_unbuffered_or_zmq() {
        let origin = Instant::now();
        let at = |ms: u64| origin + Duration::from_millis(ms);

        let mut grpc = ReceiptClock::new(true, at(0));
        // Normal unbuffered arrival after Poll::Pending uses the wake instant directly.
        assert_eq!(
            grpc.receipt(true, Some(at(100)), at(100), at(100), 64),
            at(100)
        );
        // Reader stalls 200ms while a burst of already-buffered frames accumulates (waited=false).
        assert_eq!(grpc.receipt(false, None, at(300), at(300), 64), at(100));
        assert_eq!(grpc.receipt(false, None, at(301), at(301), 64), at(100));
        // Low-byte burst keeps the burst anchor so dispatch credit is never released early.
        assert_eq!(grpc.receipt(false, None, at(700), at(700), 64), at(100));
        assert_eq!(grpc.receipt(false, None, at(7_000), at(7_000), 64), at(100));
        // Draining to Poll::Pending resets; run-queue delay after wake stays bounded at woken_at.
        assert_eq!(
            grpc.receipt(true, Some(at(7_100)), at(7_300), at(7_300), 64),
            at(7_100)
        );
        // A second frame already queued behind the wake-delayed frame inherits woken_at, not ready_at.
        assert_eq!(
            grpc.receipt(false, None, at(7_301), at(7_301), 64),
            at(7_100)
        );
        // Next unbuffered frame recovers cleanly and stays monotonic even if a wake clock lags.
        assert_eq!(
            grpc.receipt(true, Some(at(7_050)), at(7_400), at(7_400), 64),
            at(7_100)
        );
        assert_eq!(
            grpc.receipt(true, Some(at(7_450)), at(7_450), at(7_450), 64),
            at(7_450)
        );

        // Direct ZMQ streams compute age_ms lazily on poll and must never be backdated again.
        let mut zmq = ReceiptClock::new(false, at(0));
        assert_eq!(zmq.receipt(false, None, at(300), at(300), 64), at(300));
        assert_eq!(
            zmq.receipt(true, Some(at(400)), at(600), at(600), 64),
            at(600)
        );
    }

    #[test]
    fn fragmented_grpc_batch_retains_earliest_wake_across_pending_polls() {
        use std::{
            future::Future as _,
            pin::Pin,
            sync::atomic::{AtomicU8, Ordering},
        };

        struct FragmentedStream {
            stage: Arc<AtomicU8>,
            saved_waker: Arc<Mutex<Option<Waker>>>,
        }

        impl Stream for FragmentedStream {
            type Item = Result<KvEventBatch, Status>;

            fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
                match self.stage.load(Ordering::Acquire) {
                    0 | 1 => {
                        *self.saved_waker.lock().expect("waker lock") = Some(cx.waker().clone());
                        Poll::Pending
                    }
                    _ => Poll::Ready(Some(Ok(KvEventBatch {
                        sequence_number: 1,
                        dp_rank: Some(0),
                        load: Some(EngineLoad {
                            running_requests: 2,
                            age_ms: 0,
                            load_only: true,
                            ..Default::default()
                        }),
                        ..Default::default()
                    }))),
                }
            }
        }

        let stage = Arc::new(AtomicU8::new(0));
        let saved_waker = Arc::new(Mutex::new(None::<Waker>));
        let mut tracked = TrackedStream::new(
            FragmentedStream {
                stage: Arc::clone(&stage),
                saved_waker: Arc::clone(&saved_waker),
            },
            true,
            Instant::now(),
        );
        let mut fut = std::pin::pin!(tracked.next_batch());
        let mut cx = Context::from_waker(Waker::noop());

        assert!(fut.as_mut().poll(&mut cx).is_pending());

        let waker1 = saved_waker
            .lock()
            .expect("waker lock")
            .take()
            .expect("poll 1 registered waker");
        stage.store(1, Ordering::Release);
        let before_wake1 = Instant::now();
        waker1.wake();
        let after_wake1 = Instant::now();
        std::thread::sleep(Duration::from_millis(40));

        assert!(fut.as_mut().poll(&mut cx).is_pending());

        let waker2 = saved_waker
            .lock()
            .expect("waker lock")
            .take()
            .expect("poll 2 registered waker");
        stage.store(2, Ordering::Release);
        waker2.wake();
        let after_wake2 = Instant::now();
        std::thread::sleep(Duration::from_millis(40));

        let Poll::Ready(Some((Ok(_), received_at, sent_by))) = fut.as_mut().poll(&mut cx) else {
            panic!("fragmented batch should complete on poll 3");
        };
        assert!(
            (before_wake1..=after_wake1).contains(&sent_by),
            "fragmented gRPC batch lost earliest wake across Pending polls: \
             sent_by={sent_by:?}, wake1=[{before_wake1:?}, {after_wake1:?}]"
        );
        assert!(
            received_at >= after_wake2,
            "actual receipt instant must reflect completion poll time"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn continuously_ready_burst_preserves_receipt_freshness_and_poll_ordering() {
        use tokio::sync::mpsc;

        use crate::{
            load::port::PollMode,
            worker::{SchedulerLoadSnapshot, WorkerLoadResponse},
        };

        struct BurstSink {
            inner: Arc<WorkerMonitor>,
            on_first: Mutex<Option<Box<dyn FnOnce() + Send>>>,
        }

        impl PushedLoadSink for BurstSink {
            fn push_load(
                self: Arc<Self>,
                worker: &Arc<dyn Worker>,
                dp_rank: i32,
                record: &EngineLoad,
                received_at: Instant,
            ) {
                self.push_load_sent_by(worker, dp_rank, record, received_at, received_at);
            }

            fn push_load_sent_by(
                self: Arc<Self>,
                worker: &Arc<dyn Worker>,
                dp_rank: i32,
                record: &EngineLoad,
                received_at: Instant,
                sent_by: Instant,
            ) {
                Arc::clone(&self.inner).push_load_sent_by(
                    worker,
                    dp_rank,
                    record,
                    received_at,
                    sent_by,
                );
                if record.sample == 1 {
                    if let Some(f) = self.on_first.lock().expect("first lock").take() {
                        f();
                    }
                }
            }

            fn stream_connected(&self, worker: &Arc<dyn Worker>) {
                self.inner.stream_connected(worker);
            }
        }

        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://burst-freshness:9000")
                .connection_mode(ConnectionMode::Grpc)
                .health_config(no_health_check())
                .build(),
        );
        let registry = Arc::new(WorkerRegistry::new());
        registry.register(Arc::clone(&worker)).expect("register");
        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::new(LoadReaders::Blind),
            1,
            false,
            false,
        ));
        let (tx, rx) = mpsc::unbounded_channel::<Result<KvEventBatch, Status>>();
        let stream = Box::pin(futures::stream::unfold(rx, |mut rx| async move {
            rx.recv().await.map(|item| (item, rx))
        }));

        let masked_batch = |sample: u64, running: u32| KvEventBatch {
            dp_rank: Some(0),
            load: Some(EngineLoad {
                running_requests: running,
                age_ms: 0,
                sample,
                load_only: true,
                dp_rank_count: Some(1),
                dp_rank_mask: Some(1),
                ..Default::default()
            }),
            ..Default::default()
        };

        let burst_start = Arc::new(Mutex::new(None::<Instant>));
        let sink = Arc::new(BurstSink {
            inner: Arc::clone(&monitor),
            on_first: Mutex::new(Some(Box::new({
                let tx = tx.clone();
                let monitor = Arc::clone(&monitor);
                let url = worker.url().to_owned();
                let burst_start = Arc::clone(&burst_start);
                move || {
                    *burst_start.lock().expect("start lock") = Some(Instant::now());
                    tx.send(Ok(masked_batch(2, 7))).expect("send sample 2");
                    drop(tx);
                    std::thread::sleep(Duration::from_millis(70));
                    let polled = WorkerLoadResponse {
                        dp_rank_count: 1,
                        loads: vec![SchedulerLoadSnapshot {
                            dp_rank: 0,
                            num_running_reqs: 2,
                            max_total_num_tokens: 1024,
                            ..Default::default()
                        }],
                        ..Default::default()
                    };
                    monitor.apply_polled_load(&url, &polled, Instant::now());
                    std::thread::sleep(Duration::from_millis(70));
                }
            }))),
        });
        tx.send(Ok(masked_batch(1, 1))).expect("send sample 1");
        drop(tx);

        let sink_weak: Weak<dyn PushedLoadSink> = Arc::downgrade(&sink) as Weak<dyn PushedLoadSink>;
        let sub = WorkerSubscription {
            worker: &worker,
            worker_url: worker.url(),
            roster: EngineRoster::single_cell(&worker),
            role: Role::<Said>::Loads,
            model_id: "m",
            load_sink: Some(&sink_weak),
            wake: None,
            avail: &parking_lot::Mutex::new(()),
            incarnation: AtomicU64::new(0),
        };
        let mut snapshot = None;
        let (_keep, mut shutdown_rx) = oneshot::channel();
        tokio::time::timeout(
            Duration::from_secs(5),
            Rounds::drain_stream(
                &sub,
                stream,
                Instant::now(),
                &mut snapshot,
                &mut shutdown_rx,
            ),
        )
        .await
        .expect("drain finishes");

        assert_eq!(
            monitor.poll_mode(worker.url(), Instant::now(), Duration::from_millis(100)),
            PollMode::Suppressed,
            "continuously ready burst must not trigger fallback polling"
        );
        monitor.flush_pushed_for_test();
        let snap = monitor.load_snapshot();
        let (report, sampled_at, _) = snap.report_for_worker(&worker).expect("published");
        assert_eq!(
            report.loads[0].num_running_reqs, 7,
            "post-poll push in a buffered burst must not be rejected by masked older_push"
        );
        let t0 = burst_start.lock().expect("start lock").expect("recorded");
        assert!(
            sampled_at <= t0,
            "buffered burst sampled_at must remain conservatively anchored to burst start"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn reconnect_callback_stall_does_not_advance_initial_receipt_anchor() {
        struct StallingConnectSink {
            inner: Arc<WorkerMonitor>,
            worker: Arc<dyn Worker>,
            produced_at: Arc<Mutex<Option<Instant>>>,
            dispatched_at: Arc<Mutex<Option<Instant>>>,
        }

        impl PushedLoadSink for StallingConnectSink {
            fn push_load(
                self: Arc<Self>,
                worker: &Arc<dyn Worker>,
                dp_rank: i32,
                record: &EngineLoad,
                received_at: Instant,
            ) {
                Arc::clone(&self.inner).push_load(worker, dp_rank, record, received_at);
            }

            fn push_load_sent_by(
                self: Arc<Self>,
                worker: &Arc<dyn Worker>,
                dp_rank: i32,
                record: &EngineLoad,
                received_at: Instant,
                sent_by: Instant,
            ) {
                Arc::clone(&self.inner).push_load_sent_by(
                    worker,
                    dp_rank,
                    record,
                    received_at,
                    sent_by,
                );
            }

            fn stream_connected(&self, worker: &Arc<dyn Worker>) {
                *self.produced_at.lock().expect("produced lock") = Some(Instant::now());
                std::thread::sleep(Duration::from_millis(40));
                self.worker.increment_load();
                *self.dispatched_at.lock().expect("dispatched lock") = Some(Instant::now());
                std::thread::sleep(Duration::from_millis(120));
                self.inner.stream_connected(worker);
            }
        }

        let ready_batch = KvEventBatch {
            sequence_number: 1,
            dp_rank: Some(0),
            load: Some(EngineLoad {
                running_requests: 0,
                age_ms: 0,
                load_only: true,
                ..Default::default()
            }),
            ..Default::default()
        };
        let engine: Arc<dyn EngineConnector> =
            Arc::new(ScriptedEngine::new(Script::Stream(vec![Ok(ready_batch)])));
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://setup-stall:9000")
                .connection_mode(ConnectionMode::Grpc)
                .health_config(no_health_check())
                .engine_connector(engine)
                .build(),
        );
        let registry = Arc::new(WorkerRegistry::new());
        registry.register(Arc::clone(&worker)).expect("register");
        worker.enable_load_timeline();
        tokio::time::sleep(Duration::from_millis(35)).await;

        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::new(LoadReaders::Blind),
            1,
            false,
            false,
        ));
        let produced_at = Arc::new(Mutex::new(None::<Instant>));
        let dispatched_at = Arc::new(Mutex::new(None::<Instant>));
        let sink = Arc::new(StallingConnectSink {
            inner: Arc::clone(&monitor),
            worker: Arc::clone(&worker),
            produced_at: Arc::clone(&produced_at),
            dispatched_at: Arc::clone(&dispatched_at),
        });
        let sink_weak: Weak<dyn PushedLoadSink> = Arc::downgrade(&sink) as Weak<dyn PushedLoadSink>;
        let sub = WorkerSubscription {
            worker: &worker,
            worker_url: worker.url(),
            roster: EngineRoster::single_cell(&worker),
            role: Role::<Said>::Loads,
            model_id: "m",
            load_sink: Some(&sink_weak),
            wake: None,
            avail: &parking_lot::Mutex::new(()),
            incarnation: AtomicU64::new(0),
        };
        let (_leave, mut shutdown_rx) = oneshot::channel();
        assert!(matches!(
            Rounds::subscription_round(&sub, &mut Backoff::new(), &mut shutdown_rx).await,
            Round::Backoff
        ));

        monitor.flush_pushed_for_test();
        let (_, sampled_at, local_at_sample) = monitor
            .load_snapshot()
            .report_for_worker(&worker)
            .expect("published");
        let produced = produced_at
            .lock()
            .expect("produced lock")
            .expect("recorded");
        let dispatched = dispatched_at
            .lock()
            .expect("dispatched lock")
            .expect("recorded");
        assert!(
            sampled_at <= produced,
            "first load buffered during setup stall jumped ahead: sampled_at={sampled_at:?}, produced={produced:?}"
        );
        assert!(sampled_at < dispatched);
        assert_eq!(
            local_at_sample,
            Some(0),
            "dispatch credit must not be cleared by a setup callback stall"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn long_stall_preserves_uncapped_dispatch_credit_for_intervening_dispatch() {
        use tokio::sync::mpsc;

        struct LongBurstSink {
            inner: Arc<WorkerMonitor>,
            on_first: Mutex<Option<Box<dyn FnOnce() + Send>>>,
        }

        impl PushedLoadSink for LongBurstSink {
            fn push_load(
                self: Arc<Self>,
                worker: &Arc<dyn Worker>,
                dp_rank: i32,
                record: &EngineLoad,
                received_at: Instant,
            ) {
                self.push_load_sent_by(worker, dp_rank, record, received_at, received_at);
            }

            fn push_load_sent_by(
                self: Arc<Self>,
                worker: &Arc<dyn Worker>,
                dp_rank: i32,
                record: &EngineLoad,
                received_at: Instant,
                sent_by: Instant,
            ) {
                Arc::clone(&self.inner).push_load_sent_by(
                    worker,
                    dp_rank,
                    record,
                    received_at,
                    sent_by,
                );
                if record.sample == 1 {
                    if let Some(f) = self.on_first.lock().expect("first lock").take() {
                        f();
                    }
                }
            }

            fn stream_connected(&self, worker: &Arc<dyn Worker>) {
                self.inner.stream_connected(worker);
            }
        }

        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://long-burst:9000")
                .connection_mode(ConnectionMode::Grpc)
                .health_config(no_health_check())
                .build(),
        );
        let registry = Arc::new(WorkerRegistry::new());
        registry.register(Arc::clone(&worker)).expect("register");
        worker.enable_load_timeline();
        tokio::time::sleep(Duration::from_millis(35)).await;

        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::new(LoadReaders::Blind),
            1,
            false,
            false,
        ));
        let (tx, rx) = mpsc::unbounded_channel::<Result<KvEventBatch, Status>>();
        let stream = Box::pin(futures::stream::unfold(rx, |mut rx| async move {
            rx.recv().await.map(|item| (item, rx))
        }));
        let batch = |sample: u64, running: u32| KvEventBatch {
            dp_rank: Some(0),
            load: Some(EngineLoad {
                running_requests: running,
                age_ms: 0,
                sample,
                load_only: true,
                ..Default::default()
            }),
            ..Default::default()
        };
        let produced_at = Arc::new(Mutex::new(None::<Instant>));
        let dispatched_at = Arc::new(Mutex::new(None::<Instant>));
        let sink = Arc::new(LongBurstSink {
            inner: Arc::clone(&monitor),
            on_first: Mutex::new(Some(Box::new({
                let tx = tx.clone();
                let worker = Arc::clone(&worker);
                let produced_at = Arc::clone(&produced_at);
                let dispatched_at = Arc::clone(&dispatched_at);
                move || {
                    *produced_at.lock().expect("produced lock") = Some(Instant::now());
                    tx.send(Ok(batch(2, 2))).expect("send sample 2");
                    drop(tx);
                    std::thread::sleep(Duration::from_millis(50));
                    *dispatched_at.lock().expect("dispatched lock") = Some(Instant::now());
                    worker.increment_load();
                    std::thread::sleep(Duration::from_millis(570));
                }
            }))),
        });
        tx.send(Ok(batch(1, 1))).expect("send sample 1");
        drop(tx);

        let sink_weak: Weak<dyn PushedLoadSink> = Arc::downgrade(&sink) as Weak<dyn PushedLoadSink>;
        let sub = WorkerSubscription {
            worker: &worker,
            worker_url: worker.url(),
            roster: EngineRoster::single_cell(&worker),
            role: Role::<Said>::Loads,
            model_id: "m",
            load_sink: Some(&sink_weak),
            wake: None,
            avail: &parking_lot::Mutex::new(()),
            incarnation: AtomicU64::new(0),
        };
        let mut snapshot = None;
        let (_keep, mut shutdown_rx) = oneshot::channel();
        tokio::time::timeout(
            Duration::from_secs(5),
            Rounds::drain_stream(
                &sub,
                stream,
                Instant::now(),
                &mut snapshot,
                &mut shutdown_rx,
            ),
        )
        .await
        .expect("drain finishes");

        monitor.flush_pushed_for_test();
        let published = monitor.load_snapshot();
        let (report, sampled_at, local_at_sample) =
            published.report_for_worker(&worker).expect("published");
        assert_eq!(
            report.loads[0].num_running_reqs, 2,
            "second buffered report must be published rather than sample 1"
        );
        let produced = produced_at
            .lock()
            .expect("produced lock")
            .expect("recorded");
        let dispatched = dispatched_at
            .lock()
            .expect("dispatched lock")
            .expect("recorded");
        assert!(
            sampled_at <= produced,
            "long stall must not advance sampled_at past buffered report: \
             sampled_at={sampled_at:?}, produced={produced:?}"
        );
        assert!(
            sampled_at < dispatched,
            "long stall must not cover intervening dispatch at +50ms: \
             sampled_at={sampled_at:?}, dispatched={dispatched:?}"
        );
        assert_eq!(
            local_at_sample,
            Some(0),
            "intervening dispatch during 620ms stall must keep its dispatch credit"
        );
    }

    #[test]
    fn pushed_load_sink_default_preserves_received_at_without_merging_sent_by() {
        struct LegacySink {
            seen: Mutex<Option<Instant>>,
        }

        impl PushedLoadSink for LegacySink {
            fn push_load(
                self: Arc<Self>,
                _worker: &Arc<dyn Worker>,
                _dp_rank: i32,
                _record: &EngineLoad,
                received_at: Instant,
            ) {
                *self.seen.lock().expect("seen lock") = Some(received_at);
            }

            fn stream_connected(&self, _worker: &Arc<dyn Worker>) {}
        }

        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://legacy-sink:9000")
                .connection_mode(ConnectionMode::Grpc)
                .health_config(no_health_check())
                .build(),
        );
        let sink = Arc::new(LegacySink {
            seen: Mutex::new(None),
        });
        let sent_by = Instant::now();
        let received_at = sent_by + Duration::from_millis(400);
        let record = EngineLoad::default();
        Arc::clone(&sink).push_load_sent_by(&worker, 0, &record, received_at, sent_by);
        assert_eq!(
            *sink.seen.lock().expect("seen lock"),
            Some(received_at),
            "default push_load_sent_by must forward real received_at rather than burst anchor sent_by"
        );
    }

    #[test]
    fn half_buffered_fragmented_batch_uses_tail_wake_anchor() {
        use std::{
            future::Future as _,
            pin::Pin,
            sync::atomic::{AtomicU8, Ordering},
        };

        // Pins the documented TrackedStream boundary: a prefix buffered before `next_batch`
        // starts is consumed on poll 1 (`Pending`), so `sent_by` anchors on the tail's wake.
        struct HalfBufferedStream {
            stage: Arc<AtomicU8>,
            saved_waker: Arc<Mutex<Option<Waker>>>,
        }

        impl Stream for HalfBufferedStream {
            type Item = Result<KvEventBatch, Status>;

            fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
                match self.stage.load(Ordering::Acquire) {
                    // Stage 0: buffered prefix consumed during first poll; waiting on tail DATA.
                    0 => {
                        *self.saved_waker.lock().expect("waker lock") = Some(cx.waker().clone());
                        Poll::Pending
                    }
                    _ => Poll::Ready(Some(Ok(KvEventBatch {
                        sequence_number: 2,
                        dp_rank: Some(0),
                        load: Some(EngineLoad {
                            running_requests: 1,
                            age_ms: 0,
                            load_only: true,
                            ..Default::default()
                        }),
                        ..Default::default()
                    }))),
                }
            }
        }

        let opened_at = Instant::now();
        std::thread::sleep(Duration::from_millis(40));
        let stage = Arc::new(AtomicU8::new(0));
        let saved_waker = Arc::new(Mutex::new(None::<Waker>));
        let mut tracked = TrackedStream::new(
            HalfBufferedStream {
                stage: Arc::clone(&stage),
                saved_waker: Arc::clone(&saved_waker),
            },
            true,
            opened_at,
        );
        let mut fut = std::pin::pin!(tracked.next_batch());
        let mut cx = Context::from_waker(Waker::noop());

        assert!(fut.as_mut().poll(&mut cx).is_pending());
        let waker = saved_waker
            .lock()
            .expect("waker lock")
            .take()
            .expect("first poll registered waker");
        stage.store(1, Ordering::Release);
        let before_tail = Instant::now();
        waker.wake();
        let after_tail = Instant::now();

        let Poll::Ready(Some((Ok(_), _received_at, sent_by))) = fut.as_mut().poll(&mut cx) else {
            panic!("half-buffered batch should finish once tail arrives");
        };
        assert!(
            (before_tail..=after_tail).contains(&sent_by) && sent_by > opened_at,
            "half-buffered batch without RecvBody frame timestamps anchors on tail wake: \
             sent_by={sent_by:?}, tail=[{before_tail:?}, {after_tail:?}], opened_at={opened_at:?}"
        );
    }

    #[tokio::test]
    async fn sustained_burst_past_flow_control_window_advances_anchor_without_releasing_stalls_early(
    ) {
        use tokio::sync::mpsc;

        let (tx, rx) = mpsc::unbounded_channel::<Result<KvEventBatch, Status>>();
        let stream = Box::pin(futures::stream::unfold(rx, |mut rx| async move {
            rx.recv().await.map(|item| (item, rx))
        }));
        let opened_at = Instant::now();
        let mut tracked = TrackedStream::new(stream, true, opened_at);

        let small = one_event_batch_with_tokens(1, 32, false);
        let big = one_event_batch_with_tokens(1, 300_000, true);
        let chunk_10k = one_event_batch_with_tokens(1, 10_240, false);

        tx.send(Ok(small.clone())).expect("send initial");
        let (Ok(_), _, anchor0) = tracked.next_batch().await.expect("initial batch") else {
            panic!("expected Ok batch");
        };
        assert_eq!(anchor0, opened_at);

        tokio::time::sleep(Duration::from_millis(25)).await;
        tx.send(Ok(small.clone())).expect("send stalled small");
        tx.send(Ok(big)).expect("send stalled big");
        tx.send(Ok(small.clone())).expect("send post-big");

        let (Ok(_), _, sent_small) = tracked.next_batch().await.expect("stalled small") else {
            panic!("expected Ok batch");
        };
        assert_eq!(
            sent_small, opened_at,
            "stalled small batch below flow-control window must keep burst anchor"
        );

        tokio::time::sleep(Duration::from_millis(25)).await;
        let before_big = Instant::now();
        let (Ok(_), _, sent_big) = tracked.next_batch().await.expect("stalled big") else {
            panic!("expected Ok batch");
        };
        assert_eq!(
            sent_big, opened_at,
            "chunk whose start offset precedes the flow-control window must not release credit early"
        );

        let (Ok(_), _, sent_after_big) = tracked.next_batch().await.expect("post-big") else {
            panic!("expected Ok batch");
        };
        assert!(
            sent_after_big >= before_big,
            "batch starting past STREAM_WINDOW + 16 KiB must advance flow-control anchor: \
             sent_after_big={sent_after_big:?}, before_big={before_big:?}"
        );

        for _ in 0..32 {
            tx.send(Ok(chunk_10k.clone())).expect("send 10k chunk");
        }
        drop(tx);
        let before_small_burst = Instant::now();
        let mut last_anchor = sent_after_big;
        for i in 0..32 {
            if i == 1 {
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
            let (Ok(_), _, anchor) = tracked.next_batch().await.expect("10k chunk") else {
                panic!("expected Ok batch");
            };
            assert!(
                anchor >= last_anchor,
                "flow-control anchor must stay monotonic"
            );
            last_anchor = anchor;
        }
        assert!(
            last_anchor >= before_small_burst,
            "sustained multi-batch burst past 272 KiB must keep advancing anchor: \
             last_anchor={last_anchor:?}, before_small_burst={before_small_burst:?}"
        );
    }

    /// Records each subscribe call's Tokio instant for paused-clock backoff tests.
    #[derive(Clone, Debug)]
    struct TimedEngine(Arc<TimedEngineInner>);

    #[derive(Debug)]
    struct TimedEngineInner {
        inner: ScriptedEngine,
        times: Mutex<Vec<tokio::time::Instant>>,
        called: tokio::sync::Notify,
        now: fn() -> tokio::time::Instant,
    }

    impl TimedEngine {
        fn new(script: Script, now: fn() -> tokio::time::Instant) -> Self {
            Self(Arc::new(TimedEngineInner {
                inner: ScriptedEngine::new(script),
                times: Mutex::new(Vec::new()),
                called: tokio::sync::Notify::new(),
                now,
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
            self.0.times.lock().unwrap().push((self.0.now)());
            self.0.called.notify_waiters();
            self.0.inner.subscribe_kv_events(start_seq).await
        }
        async fn subscribe_load_records(&self) -> Result<LoadRecordStream, Status> {
            self.0.times.lock().unwrap().push((self.0.now)());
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
        ) -> Result<Arc<dyn EngineConnection>, crate::worker::EngineConnectError> {
            Ok(Arc::new(self.clone()))
        }
        async fn connect_zmq(&self, _link: ZmqLink) -> Result<Arc<dyn EngineConnection>, String> {
            Err("unused".into())
        }
        async fn dial_grpc(&self, _base_url: &str, _timeout: Duration) -> Result<(), String> {
            Ok(())
        }
    }

    /// Runs one subscriber loop until `calls` subscribe attempts and returns virtual-clock gaps.
    async fn collect_reconnect_gaps(
        script: Script,
        backoff: &mut Backoff,
        calls: usize,
        now: fn() -> tokio::time::Instant,
    ) -> Vec<Duration> {
        let engine = TimedEngine::new(script, now);
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(URL)
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Grpc)
                .health_config(no_health_check())
                .engine_connector(Arc::new(engine.clone()))
                .build(),
        );
        let (leave, mut leaving) = oneshot::channel();
        let avail = parking_lot::Mutex::new(());
        let loop_fut = Rounds::subscription_loop(
            Arc::clone(&worker),
            worker.url().to_string(),
            EngineRoster::single_cell(&worker),
            Some((Arc::new(Said::default()), 7)),
            "m".to_string(),
            &mut leaving,
            None,
            backoff,
            |_| {},
            &avail,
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

    #[tokio::test(start_paused = true)]
    async fn two_subscribers_do_not_reconnect_in_lockstep() {
        let mut backoff_a = Backoff::with_seed(1);
        let mut backoff_b = Backoff::with_seed(2);
        let refusal = Script::Refuse(Status::unavailable("relay restarting"));
        let (gaps_a, gaps_b) = tokio::join!(
            collect_reconnect_gaps(
                refusal.clone(),
                &mut backoff_a,
                9,
                tokio::time::Instant::now
            ),
            collect_reconnect_gaps(refusal, &mut backoff_b, 9, tokio::time::Instant::now),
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
        let gaps = collect_reconnect_gaps(script, &mut backoff, 5, tokio::time::Instant::now).await;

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

    #[test]
    fn next_u64_matches_splitmix64_reference_vectors() {
        let mut state = 0_u64;
        assert_eq!(
            [
                next_u64(&mut state),
                next_u64(&mut state),
                next_u64(&mut state),
            ],
            [
                0xe220_a839_7b1d_cdaf,
                0x6e78_9e6a_a1b9_65f4,
                0x06c4_5d18_8009_454f,
            ]
        );
        let mut nonzero = 1_u64;
        assert_eq!(
            [
                next_u64(&mut nonzero),
                next_u64(&mut nonzero),
                next_u64(&mut nonzero),
            ],
            [
                0x910a_2dec_8902_5cc1,
                0xbeeb_8da1_658e_ec67,
                0xf893_a2ee_fb32_555e,
            ]
        );
    }

    #[tokio::test(start_paused = true)]
    async fn pushed_load_stream_stamps_advance_with_paused_tokio_clock() {
        use std::future::Future as _;

        use tokio::sync::mpsc;

        #[derive(Default)]
        struct TimestampSink(Mutex<Vec<(Instant, Instant)>>);

        impl PushedLoadSink for TimestampSink {
            fn push_load(
                self: Arc<Self>,
                _: &Arc<dyn Worker>,
                _: i32,
                _: &EngineLoad,
                received_at: Instant,
            ) {
                self.0
                    .lock()
                    .expect("timestamp lock")
                    .push((received_at, received_at));
            }

            fn push_load_sent_by(
                self: Arc<Self>,
                _: &Arc<dyn Worker>,
                _: i32,
                _: &EngineLoad,
                received_at: Instant,
                sent_by: Instant,
            ) {
                self.0
                    .lock()
                    .expect("timestamp lock")
                    .push((received_at, sent_by));
            }

            fn stream_connected(&self, _: &Arc<dyn Worker>) {}
        }

        let load = EngineLoad {
            running_requests: 2,
            load_only: true,
            ..Default::default()
        };
        let batch = KvEventBatch {
            sequence_number: 1,
            dp_rank: Some(0),
            load: Some(load),
            ..Default::default()
        };
        let (worker, _engine) = connected(Script::Sequence(vec![
            Script::Stream(vec![Ok(batch.clone())]),
            Script::Stream(vec![Ok(batch.clone())]),
        ]));
        let sink = Arc::new(TimestampSink::default());
        let weak: Weak<dyn PushedLoadSink> = Arc::downgrade(&sink) as Weak<dyn PushedLoadSink>;
        let avail = parking_lot::Mutex::new(());
        let sub = WorkerSubscription {
            worker: &worker,
            worker_url: worker.url(),
            roster: EngineRoster::single_cell(&worker),
            role: Role::<Said>::Loads,
            model_id: "m",
            load_sink: Some(&weak),
            wake: None,
            avail: &avail,
            incarnation: AtomicU64::new(0),
        };
        let (_leave, mut shutdown_rx) = oneshot::channel();

        tokio::time::advance(Duration::from_secs(5)).await;
        let expected_t0 = tokio::time::Instant::now().into_std();
        assert!(matches!(
            Rounds::subscription_round(&sub, &mut Backoff::new(), &mut shutdown_rx).await,
            Round::Backoff
        ));
        tokio::time::advance(Duration::from_secs(7)).await;
        let expected_t1 = tokio::time::Instant::now().into_std();
        assert!(matches!(
            Rounds::subscription_round(&sub, &mut Backoff::new(), &mut shutdown_rx).await,
            Round::Backoff
        ));

        let pushed = sink.0.lock().expect("timestamp lock").clone();
        assert_eq!(
            pushed.as_slice(),
            &[(expected_t0, expected_t0), (expected_t1, expected_t1)]
        );
        assert_eq!(
            pushed[1].0.saturating_duration_since(pushed[0].0),
            Duration::from_secs(7)
        );

        let (tx, rx) = mpsc::unbounded_channel::<Result<KvEventBatch, Status>>();
        let stream = Box::pin(futures::stream::unfold(rx, |mut rx| async move {
            rx.recv().await.map(|item| (item, rx))
        }));
        let mut tracked = TrackedStream::new(stream, true, expected_t1);
        let wake_at = {
            let mut fut = std::pin::pin!(tracked.next_batch());
            let mut cx = Context::from_waker(Waker::noop());
            assert!(fut.as_mut().poll(&mut cx).is_pending());
            tokio::time::advance(Duration::from_secs(3)).await;
            let wake_at = tokio::time::Instant::now().into_std();
            tx.send(Ok(batch.clone())).expect("send waited batch");
            tokio::time::advance(Duration::from_secs(2)).await;
            let ready_at = tokio::time::Instant::now().into_std();
            let Poll::Ready(Some((Ok(_), received_at, sent_by))) = fut.as_mut().poll(&mut cx)
            else {
                panic!("waited batch must resolve after wake");
            };
            assert_eq!(sent_by, wake_at);
            assert_eq!(received_at, ready_at);
            wake_at
        };

        tx.send(Ok(one_event_batch_with_tokens(1, 300_000, true)))
            .expect("send burst big");
        tx.send(Ok(batch.clone())).expect("send post-big");
        tokio::time::advance(Duration::from_secs(1)).await;
        let big_at = tokio::time::Instant::now().into_std();
        let (Ok(_), _, sent_big) = tracked.next_batch().await.expect("burst big") else {
            panic!("expected Ok big batch");
        };
        assert_eq!(sent_big, wake_at);
        tokio::time::advance(Duration::from_secs(1)).await;
        let after_big_at = tokio::time::Instant::now().into_std();
        let (Ok(_), received_after_big, sent_after_big) =
            tracked.next_batch().await.expect("post-big")
        else {
            panic!("expected Ok post-big batch");
        };
        assert_eq!(sent_after_big, big_at);
        assert_eq!(received_after_big, after_big_at);

        let mut untracked =
            TrackedStream::new(futures::stream::iter([Ok(batch)]), false, expected_t1);
        tokio::time::advance(Duration::from_secs(4)).await;
        let untracked_at = tokio::time::Instant::now().into_std();
        let (Ok(_), received_at, sent_by) = untracked.next_batch().await.expect("untracked batch")
        else {
            panic!("expected Ok batch");
        };
        assert_eq!((received_at, sent_by), (untracked_at, untracked_at));
    }

    #[tokio::test]
    async fn subscription_echoes_cursor_incarnation_and_resets_it_on_out_of_range() {
        #[derive(Default)]
        struct CursorSink {
            cursor: Mutex<Option<KvCursor>>,
            resyncs: Mutex<Vec<ResyncReason>>,
            facts: Mutex<Vec<BatchFacts>>,
        }

        impl KvEventSink for CursorSink {
            type Batch = KvEventBatch;
            type Id = u8;

            fn admit(&self, _: u8, _: u16, facts: BatchFacts, _: &KvEventBatch) -> BatchOutcome {
                self.facts.lock().unwrap().push(facts);
                *self.cursor.lock().unwrap() = Some(KvCursor {
                    applied: facts.sequence,
                    publisher_incarnation: facts.publisher_incarnation,
                    replay_pending: false,
                    degraded: false,
                });
                BatchOutcome::Applied
            }

            fn reconnected(&self, _: u8) {}

            fn resync(&self, _: u8, _: Option<u16>, reason: ResyncReason) {
                self.resyncs.lock().unwrap().push(reason);
                *self.cursor.lock().unwrap() = None;
            }

            fn cursor(&self, _: u8, _: u16) -> Option<KvCursor> {
                *self.cursor.lock().unwrap()
            }

            fn removed(&self, _: u8) {}
            fn block_size(&self, _: &str) -> Option<u32> {
                None
            }
            fn set_block_size(&self, _: &str, _: u32) {}
        }

        let b1 = KvEventBatch {
            sequence_number: 3,
            publisher_incarnation: 77,
            ..stored_batch(&[(1, 16)])
        };
        let b2 = KvEventBatch {
            sequence_number: 5,
            publisher_incarnation: 99,
            ..stored_batch(&[(2, 16)])
        };
        let script = Script::Sequence(vec![
            Script::Stream(vec![Ok(b1)]),
            Script::Refuse(Status::out_of_range("incarnation mismatch")),
            Script::Stream(vec![Ok(b2)]),
        ]);
        let (worker, engine) = connected(script);
        let sink = Arc::new(CursorSink::default());
        let sub = WorkerSubscription {
            worker: &worker,
            worker_url: worker.url(),
            roster: EngineRoster::single_cell(&worker),
            role: Role::Index { sink: &sink, id: 1 },
            model_id: "m",
            load_sink: None,
            wake: None,
            avail: &parking_lot::Mutex::new(()),
            incarnation: AtomicU64::new(0),
        };
        let mut backoff = Backoff::with_seed(1);
        let (_keep, mut shutdown_rx) = oneshot::channel::<()>();

        assert!(matches!(
            Rounds::subscription_round(&sub, &mut backoff, &mut shutdown_rx).await,
            Round::Backoff
        ));
        assert!(matches!(
            Rounds::subscription_round(&sub, &mut backoff, &mut shutdown_rx).await,
            Round::Again
        ));
        assert!(matches!(
            Rounds::subscription_round(&sub, &mut backoff, &mut shutdown_rx).await,
            Round::Backoff
        ));

        let calls: Vec<(u64, u64)> = engine
            .calls()
            .into_iter()
            .map(|(req, _)| (req.start_sequence_number, req.publisher_incarnation))
            .collect();
        assert_eq!(calls, vec![(0, 0), (3, 77), (0, 0)]);
        assert_eq!(
            *sink.resyncs.lock().unwrap(),
            vec![ResyncReason::OutOfRange]
        );
        let seen_incarnations: Vec<u64> = sink
            .facts
            .lock()
            .unwrap()
            .iter()
            .map(|f| f.publisher_incarnation)
            .collect();
        assert_eq!(seen_incarnations, vec![77, 99]);
    }

    #[tokio::test]
    async fn shared_dp_stream_retains_incarnation_when_rank_zero_is_silent() {
        use std::collections::HashMap;

        #[derive(Default)]
        struct RankCursorSink {
            ranks: Mutex<HashMap<u16, KvCursor>>,
            resyncs: Mutex<Vec<ResyncReason>>,
        }

        impl KvEventSink for RankCursorSink {
            type Batch = KvEventBatch;
            type Id = u8;

            fn admit(&self, _: u8, rank: u16, facts: BatchFacts, _: &KvEventBatch) -> BatchOutcome {
                self.ranks.lock().unwrap().insert(
                    rank,
                    KvCursor {
                        applied: facts.sequence,
                        publisher_incarnation: facts.publisher_incarnation,
                        replay_pending: false,
                        degraded: false,
                    },
                );
                BatchOutcome::Applied
            }

            fn reconnected(&self, _: u8) {}

            fn resync(&self, _: u8, _: Option<u16>, reason: ResyncReason) {
                self.resyncs.lock().unwrap().push(reason);
                let mut ranks = self.ranks.lock().unwrap();
                if reason == ResyncReason::SnapshotAbandoned {
                    for cursor in ranks.values_mut() {
                        cursor.applied = 0;
                    }
                } else {
                    ranks.clear();
                }
            }

            fn cursor(&self, _: u8, rank: u16) -> Option<KvCursor> {
                self.ranks.lock().unwrap().get(&rank).copied()
            }

            fn removed(&self, _: u8) {}
            fn block_size(&self, _: &str) -> Option<u32> {
                None
            }
            fn set_block_size(&self, _: &str, _: u32) {}
        }

        let rank1_live = KvEventBatch {
            sequence_number: 1,
            dp_rank: Some(1),
            publisher_incarnation: 77,
            ..stored_batch(&[(1, 16)])
        };
        let rank1_partial_snapshot = KvEventBatch {
            sequence_number: 9,
            dp_rank: Some(1),
            publisher_incarnation: 88,
            snapshot: Some(KvSnapshotChunk {
                index: 0,
                count: 2,
                ..Default::default()
            }),
            ..stored_batch(&[(2, 16)])
        };
        let rank1_new_life = KvEventBatch {
            sequence_number: 1,
            dp_rank: Some(1),
            publisher_incarnation: 99,
            ..stored_batch(&[(3, 16)])
        };
        let script = Script::Sequence(vec![
            Script::Stream(vec![Ok(rank1_live)]),
            Script::Refuse(Status::out_of_range("restarted after rank-1 batch")),
            Script::Stream(vec![Ok(rank1_partial_snapshot)]),
            Script::Refuse(Status::out_of_range("restarted after abandoned snapshot")),
            Script::Stream(vec![Ok(rank1_new_life)]),
        ]);
        let (worker, engine) = connected(script);
        let sink = Arc::new(RankCursorSink::default());
        let sub = WorkerSubscription {
            worker: &worker,
            worker_url: worker.url(),
            roster: EngineRoster::single_cell(&worker),
            role: Role::Index { sink: &sink, id: 1 },
            model_id: "m",
            load_sink: None,
            wake: None,
            avail: &parking_lot::Mutex::new(()),
            incarnation: AtomicU64::new(0),
        };
        let mut backoff = Backoff::with_seed(1);
        let (_keep, mut shutdown_rx) = oneshot::channel::<()>();

        for expected in [
            Round::Backoff,
            Round::Again,
            Round::Backoff,
            Round::Again,
            Round::Backoff,
        ] {
            let got = Rounds::subscription_round(&sub, &mut backoff, &mut shutdown_rx).await;
            assert_eq!(
                std::mem::discriminant(&got),
                std::mem::discriminant(&expected)
            );
        }

        let calls: Vec<(u64, u64)> = engine
            .calls()
            .into_iter()
            .map(|(req, _)| (req.start_sequence_number, req.publisher_incarnation))
            .collect();
        assert_eq!(calls, vec![(0, 0), (0, 77), (0, 0), (0, 88), (0, 0)]);
        assert_eq!(
            *sink.resyncs.lock().unwrap(),
            vec![
                ResyncReason::OutOfRange,
                ResyncReason::Snapshot,
                ResyncReason::SnapshotAbandoned,
                ResyncReason::OutOfRange,
            ]
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn sink_removals_scale_with_host_parallelism_up_to_cap() {
        use std::sync::{
            atomic::{AtomicUsize, Ordering},
            Condvar, PoisonError,
        };

        assert_eq!(sink_removal_concurrency(0), MIN_CONCURRENT_SINK_REMOVALS);
        assert_eq!(sink_removal_concurrency(1), MIN_CONCURRENT_SINK_REMOVALS);
        assert_eq!(sink_removal_concurrency(2), MIN_CONCURRENT_SINK_REMOVALS);
        assert_eq!(sink_removal_concurrency(4), 4);
        assert_eq!(sink_removal_concurrency(16), 16);
        assert_eq!(sink_removal_concurrency(64), MAX_CONCURRENT_SINK_REMOVALS);

        struct CountingSink {
            target: usize,
            wait: Duration,
            hold: Duration,
            in_flight: AtomicUsize,
            peak: AtomicUsize,
            done: Mutex<bool>,
            ready: Condvar,
        }
        impl CountingSink {
            fn new(target: usize, wait: Duration, hold: Duration) -> Self {
                Self {
                    target,
                    wait,
                    hold,
                    in_flight: AtomicUsize::new(0),
                    peak: AtomicUsize::new(0),
                    done: Mutex::new(false),
                    ready: Condvar::new(),
                }
            }
            fn peak(&self) -> usize {
                self.peak.load(Ordering::Acquire)
            }
        }
        impl KvEventSink for CountingSink {
            type Id = usize;
            type Batch = KvEventBatch;
            fn admit(&self, _: Self::Id, _: u16, _: BatchFacts, _: &Self::Batch) -> BatchOutcome {
                BatchOutcome::Applied
            }
            fn reconnected(&self, _: Self::Id) {}
            fn resync(&self, _: Self::Id, _: Option<u16>, _: ResyncReason) {}
            fn cursor(&self, _: Self::Id, _: u16) -> Option<KvCursor> {
                None
            }
            fn removed(&self, _: Self::Id) {
                let now = self.in_flight.fetch_add(1, Ordering::AcqRel) + 1;
                self.peak.fetch_max(now, Ordering::AcqRel);
                {
                    let mut done = self.done.lock().unwrap_or_else(PoisonError::into_inner);
                    if now >= self.target {
                        *done = true;
                        self.ready.notify_all();
                    } else if !*done {
                        let _ = self
                            .ready
                            .wait_timeout_while(done, self.wait, |reached| !*reached);
                    }
                }
                if !self.hold.is_zero() {
                    let hold = Mutex::new(());
                    let guard = hold.lock().unwrap_or_else(PoisonError::into_inner);
                    let _ = Condvar::new().wait_timeout_while(guard, self.hold, |()| true);
                }
                self.in_flight.fetch_sub(1, Ordering::AcqRel);
            }
            fn block_size(&self, _: &str) -> Option<u32> {
                None
            }
            fn set_block_size(&self, _: &str, _: u32) {}
        }

        let smoke = Arc::new(CountingSink::new(1, Duration::ZERO, Duration::ZERO));
        let smoke_bg = Arc::clone(&smoke);
        assert_eq!(
            Rounds::run_sink_removal("grpc://127.0.0.1:8000", move || smoke_bg.removed_count(0))
                .await,
            1
        );
        assert_eq!(smoke.peak(), 1);

        const PARALLEL: usize = 8;
        static TEST_HOST: Semaphore = Semaphore::const_new(MAX_CONCURRENT_SINK_REMOVALS);
        static TEST_GLOBAL: Semaphore = Semaphore::const_new(MAX_CONCURRENT_SINK_REMOVALS);
        let wide = Arc::new(CountingSink::new(
            PARALLEL,
            Duration::from_secs(2),
            Duration::ZERO,
        ));
        let mut tasks = tokio::task::JoinSet::new();
        for id in 0..PARALLEL {
            let sink = Arc::clone(&wide);
            tasks.spawn(async move {
                Rounds::run_sink_removal_with(
                    &TEST_HOST,
                    &TEST_GLOBAL,
                    "grpc://127.0.0.1:8000",
                    move || sink.removed_count(id),
                )
                .await
            });
        }
        let mut total = 0;
        while let Some(res) = tasks.join_next().await {
            total += res.expect("removal task joins");
        }
        assert_eq!(total, PARALLEL);
        assert_eq!(wide.peak(), PARALLEL);

        static SMALL_HOST: Semaphore = Semaphore::const_new(3);
        static WIDE_GLOBAL: Semaphore = Semaphore::const_new(MAX_CONCURRENT_SINK_REMOVALS);
        let capped = Arc::new(CountingSink::new(
            3,
            Duration::from_secs(2),
            Duration::from_millis(40),
        ));
        let mut tasks = tokio::task::JoinSet::new();
        for id in 0..6 {
            let sink = Arc::clone(&capped);
            tasks.spawn(async move {
                Rounds::run_sink_removal_with(
                    &SMALL_HOST,
                    &WIDE_GLOBAL,
                    "grpc://127.0.0.1:8000",
                    move || sink.removed_count(id),
                )
                .await
            });
        }
        let mut total = 0;
        while let Some(res) = tasks.join_next().await {
            total += res.expect("capped removal task joins");
        }
        assert_eq!(total, 6);
        assert_eq!(capped.peak(), 3);
    }

    #[tokio::test(start_paused = true)]
    async fn sparse_stamps_and_trailing_refreshes_preserve_incarnation_reconciliation_and_poll_suppression(
    ) {
        use tokio::sync::Notify;

        use super::super::collector::{KvEventCollector, KvEventHost};
        use crate::{
            load::monitor::{poll_group_once_for_test, WorkerMonitor},
            test_support::WorkerRegistry,
            worker::{WorkerGroupKey, WorkerStatus, WorkerType},
        };

        #[derive(Default)]
        struct TrackingSink {
            admitted: Mutex<Vec<(u64, u64, bool)>>,
            resyncs: Mutex<Vec<ResyncReason>>,
            cursor: Mutex<Option<KvCursor>>,
            reached_new_life: Notify,
        }
        impl KvEventSink for TrackingSink {
            type Id = usize;
            type Batch = KvEventBatch;
            fn admit(&self, _: usize, _: u16, facts: BatchFacts, _: &KvEventBatch) -> BatchOutcome {
                self.admitted
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .push((
                        facts.sequence,
                        facts.publisher_incarnation,
                        facts.snapshot.is_some(),
                    ));
                *self
                    .cursor
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(KvCursor {
                    applied: facts.sequence,
                    publisher_incarnation: facts.publisher_incarnation,
                    replay_pending: false,
                    degraded: false,
                });
                if facts.sequence == 1 && facts.publisher_incarnation == 99 {
                    self.reached_new_life.notify_one();
                }
                BatchOutcome::Applied
            }
            fn reconnected(&self, _: usize) {}
            fn resync(&self, _: usize, _: Option<u16>, reason: ResyncReason) {
                self.resyncs
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .push(reason);
                if reason != ResyncReason::SnapshotAbandoned {
                    *self
                        .cursor
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
                }
            }
            fn cursor(&self, _: usize, _: u16) -> Option<KvCursor> {
                *self
                    .cursor
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
            }
            fn removed(&self, _: usize) {}
            fn block_size(&self, _: &str) -> Option<u32> {
                None
            }
            fn set_block_size(&self, _: &str, _: u32) {}
        }

        struct SinkHost(Arc<TrackingSink>);
        impl KvEventHost for SinkHost {
            type Sink = TrackingSink;
            type Ticket = ();
            fn enroll(&self, _: &Arc<dyn Worker>, _: &str) {}
            fn open(
                &self,
                (): (),
                _: &Arc<dyn Worker>,
                _: &str,
            ) -> Option<KvEventFeed<TrackingSink>> {
                Some((Arc::clone(&self.0), 1))
            }
        }

        let live = |seq: u64, inc: u64, load: Option<EngineLoad>| KvEventBatch {
            sequence_number: seq,
            dp_rank: Some(0),
            publisher_incarnation: inc,
            load,
            ..stored_batch(&[(i64::try_from(seq).expect("seq fits i64"), 16)])
        };
        let load_only =
            |seq: u64, inc: u64, running: u32, max_tokens: Option<i32>, sample: u64| KvEventBatch {
                sequence_number: seq,
                dp_rank: Some(0),
                publisher_incarnation: inc,
                load: Some(EngineLoad {
                    running_requests: running,
                    max_total_num_tokens: max_tokens,
                    dp_rank_count: Some(1),
                    sample,
                    load_only: true,
                    ..Default::default()
                }),
                ..Default::default()
            };

        let chunk0_stamped = KvEventBatch {
            sequence_number: 9,
            dp_rank: Some(0),
            publisher_incarnation: 77,
            snapshot: Some(KvSnapshotChunk {
                index: 0,
                count: 2,
                blocks: 2,
                unknown_before: 0,
            }),
            load: Some(EngineLoad {
                running_requests: 4,
                waiting_requests: 1,
                max_total_num_tokens: Some(8_192),
                dp_rank_count: Some(1),
                sample: 2,
                load_only: false,
                ..Default::default()
            }),
            ..Default::default()
        };
        let chunk1_suppressed = KvEventBatch {
            sequence_number: 10,
            dp_rank: Some(0),
            publisher_incarnation: 77,
            snapshot: Some(KvSnapshotChunk {
                index: 1,
                count: 2,
                blocks: 2,
                unknown_before: 0,
            }),
            load: None,
            ..Default::default()
        };

        let round1 = vec![
            Ok(load_only(0, 77, 2, Some(8_192), 1)),
            Ok(chunk0_stamped),
            Ok(load_only(9, 77, 5, None, 3)),
            Ok(chunk1_suppressed),
            Ok(live(11, 77, None)),
            Ok(live(12, 77, None)),
            Ok(live(13, 77, None)),
            Ok(live(
                14,
                77,
                Some(EngineLoad {
                    running_requests: 8,
                    dp_rank_count: Some(1),
                    sample: 4,
                    load_only: false,
                    ..Default::default()
                }),
            )),
            Ok(live(15, 77, None)),
            Ok(load_only(15, 77, 9, None, 5)),
        ];
        let engine = Arc::new(ScriptedEngine::new(Script::Sequence(vec![
            Script::Stream(round1),
            Script::Refuse(Status::out_of_range("incarnation mismatch")),
            Script::StreamOpen(vec![Ok(live(1, 99, None))]),
        ])));
        let connector: Arc<dyn EngineConnector> = Arc::<ScriptedEngine>::clone(&engine);
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://sparse-incarnation.invalid:50051")
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Grpc)
                .health_config(no_health_check())
                .engine_connector(connector)
                .build(),
        );
        worker.set_status(WorkerStatus::Ready);

        let registry = Arc::new(WorkerRegistry::new());
        registry.register(Arc::clone(&worker)).expect("register");
        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::new(LoadReaders::Aware),
            60,
            false,
            true,
        ));
        let sink = Arc::new(TrackingSink::default());
        let collector = KvEventCollector::new(Arc::new(SinkHost(Arc::clone(&sink))));
        collector.set_worker_registry(&registry);
        collector.set_load_sink(&monitor);

        let new_life = sink.reached_new_life.notified();
        collector
            .reconcile_worker(&worker, |_| Some(SubscriptionKind::Events))
            .await;
        tokio::time::timeout(Duration::from_secs(5), new_life)
            .await
            .expect("subscriber resynced to new incarnation after sparse stream");

        let rt = worker.runtime_state().expect("runtime");
        assert!(
            rt.contact_age().is_zero(),
            "unstamped incarnation-99 batch must refresh contact after reconnect backoff"
        );
        monitor.flush_pushed_for_test();
        let admitted = sink
            .admitted
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        assert_eq!(
            admitted,
            vec![
                (9, 77, true),
                (10, 77, true),
                (11, 77, false),
                (12, 77, false),
                (13, 77, false),
                (14, 77, false),
                (15, 77, false),
                (1, 99, false),
            ]
        );
        assert_eq!(
            *sink
                .resyncs
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
            vec![ResyncReason::Snapshot, ResyncReason::OutOfRange]
        );
        let calls: Vec<(u64, u64)> = engine
            .calls()
            .into_iter()
            .map(|(req, _)| (req.start_sequence_number, req.publisher_incarnation))
            .collect();
        assert_eq!(calls, vec![(0, 0), (15, 77), (0, 0)]);

        assert_eq!(rt.load_record_seq(), 5);
        assert!(rt.pushes_load_records());
        let snap = monitor.load_snapshot();
        let entry = snap.get(worker.url()).expect("pushed load published");
        assert_eq!(entry.loads[0].num_running_reqs, 9);
        assert_eq!(entry.loads[0].max_total_num_tokens, 8_192);
        let group_key = WorkerGroupKey {
            model_id: worker.model_id().to_string(),
            worker_type: WorkerType::Regular,
            connection_mode: ConnectionMode::Grpc,
        };
        poll_group_once_for_test(
            &monitor,
            &group_key,
            Duration::from_secs(10),
            tokio::time::Instant::now().into_std(),
        )
        .await;
        let totals = monitor.poll_totals();
        assert_eq!(
            (totals.suppressed, totals.polls, totals.fallbacks),
            (1, 0, 0)
        );
        liveness::sweep_with(
            &worker,
            Duration::from_secs(2),
            Duration::from_secs(3),
            Duration::from_secs(15),
        );
        assert_eq!(worker.stall_reason(), None);

        collector.reconcile_worker(&worker, |_| None).await;
        assert!(monitor.load_snapshot().get(worker.url()).is_none());
        assert!(!monitor.has_receipt(worker.url(), 0));
        assert!(!rt.pushes_load_records());
        collector.stop().await;
    }

    #[tokio::test(start_paused = true)]
    async fn load_only_and_rate_limited_replayed_batches_do_not_observe_event_lag() {
        use kv_index::{ApplyError, GroupViews, SequenceHash, StoredBlock, WorkerGroups};

        use super::super::apply::{apply_batch_measured, BlockIndex, HeldBlocks, WorkerIndexState};

        #[derive(Default)]
        struct NoopHeld;
        impl HeldBlocks for NoopHeld {
            fn contains_key(&self, _: SequenceHash) -> bool {
                false
            }
            fn len(&self) -> usize {
                0
            }
            fn hashes(&self) -> Vec<SequenceHash> {
                Vec::new()
            }
        }

        #[derive(Default)]
        struct NoopIndex {
            groups: GroupViews,
        }
        impl BlockIndex for NoopIndex {
            type Held = NoopHeld;
            fn apply_stored(
                &self,
                _: u32,
                _: &[StoredBlock],
                _: Option<SequenceHash>,
                _: &mut NoopHeld,
            ) -> Result<(), ApplyError> {
                Ok(())
            }
            fn apply_removed(&self, _: u32, _: &[SequenceHash], _: &mut NoopHeld) {}
            fn apply_cleared(&self, _: u32, _: &mut NoopHeld) {}
            fn groups(&self, worker: u32) -> Arc<WorkerGroups> {
                self.groups.get_or_create(worker)
            }
        }

        struct LagRecordingSink {
            url: &'static str,
            indexer: NoopIndex,
            state: Mutex<WorkerIndexState<NoopHeld>>,
            observed: Mutex<Vec<(u64, bool, bool)>>,
        }
        impl KvEventSink for LagRecordingSink {
            type Id = u8;
            type Batch = KvEventBatch;
            fn admit(
                &self,
                _: u8,
                _: u16,
                facts: BatchFacts,
                batch: &KvEventBatch,
            ) -> BatchOutcome {
                let mut state = self
                    .state
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let stats = apply_batch_measured(batch, self.url, 1, &self.indexer, &mut state);
                self.observed
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .push((facts.sequence, batch.replayed, stats.lag.is_some()));
                BatchOutcome::Applied
            }
            fn reconnected(&self, _: u8) {}
            fn resync(&self, _: u8, _: Option<u16>, _: ResyncReason) {}
            fn cursor(&self, _: u8, _: u16) -> Option<KvCursor> {
                None
            }
            fn removed(&self, _: u8) {}
            fn block_size(&self, _: &str) -> Option<u32> {
                None
            }
            fn set_block_size(&self, _: &str, _: u32) {}
        }

        const OLD_TS: f64 = 1_700_000_000.0;
        let load_only_batch = |seq: u64, sample: u64| KvEventBatch {
            sequence_number: seq,
            timestamp: OLD_TS,
            dp_rank: Some(0),
            publisher_incarnation: 77,
            replayed: false,
            load: Some(EngineLoad {
                running_requests: 3,
                sample,
                load_only: true,
                ..Default::default()
            }),
            ..Default::default()
        };
        let rate_limited = |seq: u64, replayed: bool| KvEventBatch {
            sequence_number: seq,
            timestamp: OLD_TS,
            dp_rank: Some(0),
            publisher_incarnation: 77,
            replayed,
            load: None,
            ..stored_batch(&[(i64::try_from(seq).expect("seq fits i64"), 16)])
        };
        let script = Script::Stream(vec![
            Ok(load_only_batch(0, 1)),
            Ok(rate_limited(1, true)),
            Ok(load_only_batch(1, 2)),
            Ok(rate_limited(2, false)),
            Ok(load_only_batch(2, 3)),
        ]);
        let (worker, _engine) = connected(script);
        let sink = Arc::new(LagRecordingSink {
            url: URL,
            indexer: NoopIndex::default(),
            state: Mutex::new(WorkerIndexState::default()),
            observed: Mutex::new(Vec::new()),
        });
        let avail = parking_lot::Mutex::new(());
        let sub = WorkerSubscription {
            worker: &worker,
            worker_url: worker.url(),
            roster: EngineRoster::single_cell(&worker),
            role: Role::Index { sink: &sink, id: 1 },
            model_id: "m",
            load_sink: None,
            wake: None,
            avail: &avail,
            incarnation: AtomicU64::new(0),
        };
        let (_keep, mut shutdown_rx) = oneshot::channel();
        let round = Rounds::subscription_round(&sub, &mut Backoff::new(), &mut shutdown_rx).await;
        assert!(matches!(round, Round::Backoff));
        assert_eq!(
            *sink
                .observed
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
            vec![(1, true, false), (2, false, true)],
            "load_only batches never enter apply; rate-limited replayed skips lag while live records it"
        );
    }
}
