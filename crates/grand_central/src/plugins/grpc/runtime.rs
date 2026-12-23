//! The I/O side of the gRPC plugin: one thread per process owns every stream. A deciding thread
//! never touches a socket; the I/O thread never waits on a decision.

use std::{
    any::Any,
    borrow::Cow,
    cell::RefMut,
    error::Error,
    fmt,
    future::Future,
    io,
    ops::RangeInclusive,
    panic::{self, AssertUnwindSafe},
    path::PathBuf,
    pin::Pin,
    sync::{
        atomic::{AtomicU64, AtomicUsize, Ordering},
        mpsc::sync_channel,
        Arc, Weak,
    },
    task::{Context, Poll},
    thread,
    time::{Duration, Instant},
};

use hyper_util::rt::TokioIo;
use parking_lot::{Condvar, Mutex};
use rustls::crypto::ring;
#[cfg(feature = "test-util")]
use tokio::sync::oneshot;
use tokio::{
    net::UnixStream,
    sync::{mpsc, watch, Notify},
    task::JoinSet,
};
use tokio_stream::wrappers::ReceiverStream;
use tonic::transport::{Certificate, Channel, ClientTlsConfig, Endpoint, Identity, Uri};
use tower::service_fn;

use super::{config::Transport, view};
use crate::{
    plugins::shared::{Budget, OpenDecisions},
    service::proto::{self, policy_plugin_client::PolicyPluginClient},
};

const OBSERVE_WINDOW: usize = 64;

/// Frames one `Decide` stream holds unanswered at most, the hello's `max_in_flight`; more are not
/// sent. One per phase per bound set; a pair plan opens both sides before either is read, so 2x4.
pub(crate) const WINDOW: usize = 8;

const WITNESS_TICK: Duration = Duration::from_millis(1);

/// The I/O thread's promise, in microseconds: while a frame is in flight it
/// runs at least this often. A longer gap is a stall, the host's.
pub(crate) const PROMISE_MICROS: u64 = 4_000;

/// Applies whatever the breaker is set to: a socket that refuses at once is dialled once a pause.
pub(crate) const RECONNECT_PAUSE: Duration = Duration::from_millis(100);

const STAND: Duration = Duration::from_secs(60);

const PEER_TEXT: usize = 256;

fn bounded(mut text: String) -> String {
    if text.len() > PEER_TEXT {
        let mut end = PEER_TEXT;
        while !text.is_char_boundary(end) {
            end -= 1;
        }
        text.truncate(end);
        text.push_str("...");
    }
    text
}

/// Judged before the message is decoded; a longer message ends the stream.
pub(crate) fn answer_bytes(max_candidates: u32, counters: usize) -> usize {
    const FIXED: usize = 64 * 1024;
    const A_CANDIDATE: usize = 16;
    const A_COUNTER: usize = 32;
    let candidates = usize::try_from(max_candidates).unwrap_or(usize::MAX);
    FIXED
        .saturating_add(A_CANDIDATE.saturating_mul(candidates))
        .saturating_add(A_COUNTER.saturating_mul(counters))
}

/// A frame whose answer was owed while the I/O thread did not run is the host's stall, and is left
/// out of the plugin's latency sample.
#[derive(Debug)]
pub(crate) struct Witness {
    origin: Instant,
    /// When the I/O thread last ran, in microseconds since `origin`.
    ran: AtomicU64,
    stall: Mutex<(u64, u64)>,
    in_flight: AtomicUsize,
    wake: Notify,
}

impl Witness {
    fn new() -> Self {
        Self {
            origin: Instant::now(),
            ran: AtomicU64::new(0),
            stall: Mutex::new((0, 0)),
            in_flight: AtomicUsize::new(0),
            wake: Notify::new(),
        }
    }

    fn micros(&self, instant: Instant) -> u64 {
        let since = instant.saturating_duration_since(self.origin);
        u64::try_from(since.as_micros()).unwrap_or(u64::MAX)
    }

    fn stamp(&self) -> Instant {
        let now = Instant::now();
        self.stamp_at(now);
        now
    }

    fn stamp_at(&self, now: Instant) {
        let now = self.micros(now);
        let before = self.ran.swap(now, Ordering::Relaxed);
        if now.saturating_sub(before) > PROMISE_MICROS {
            *self.stall.lock() = (before, now);
        }
    }

    /// Nothing ticked while none was in flight, so the first frame in flight stamps the witness
    /// itself and wakes the ticker: the promise runs from here.
    fn took_flight(&self, at: Instant) {
        if self.in_flight.fetch_add(1, Ordering::Relaxed) == 0 {
            self.ran.store(self.micros(at), Ordering::Relaxed);
            self.wake.notify_one();
        }
    }

    fn landed(&self) {
        self.in_flight.fetch_sub(1, Ordering::Relaxed);
    }

    /// Ends are exclusive. A frame whose budget is within the promise is excused only where
    /// another's flight shows the stall ([`Self::vouches_for`]).
    fn stalled_between(&self, from: Instant, until: Instant) -> bool {
        let (from, until) = (self.micros(from), self.micros(until));
        if until.saturating_sub(self.ran.load(Ordering::Relaxed)) > PROMISE_MICROS {
            return true;
        }
        let (start, end) = *self.stall.lock();
        start < end && start < until && from < end
    }

    /// A flight no longer than the promise ends before the thread can be seen late, so nothing says
    /// whether the thread ran.
    pub(crate) const fn vouches_for(flight_micros: u64) -> bool {
        flight_micros > PROMISE_MICROS
    }

    async fn ticks(self: Arc<Self>) {
        loop {
            while self.in_flight.load(Ordering::Relaxed) == 0 {
                self.wake.notified().await;
            }
            self.stamp();
            tokio::time::sleep(WITNESS_TICK).await;
        }
    }
}

pub(crate) struct Peer {
    pub(crate) name: String,
    pub(crate) transport: Transport,
    pub(crate) config: Vec<u8>,
    pub(crate) exposure: proto::Exposure,
    pub(crate) counters: Vec<String>,
    pub(crate) connect: Duration,
    pub(crate) answer_bytes: usize,
    pub(crate) versions: RangeInclusive<u32>,
    pub(crate) spoken: Spoken,
}

impl Peer {
    fn hello(&self, (protocol_min, protocol_max): (u32, u32)) -> proto::PluginHello {
        proto::PluginHello {
            protocol_min,
            protocol_max,
            plugin: self.name.clone(),
            config: self.config.clone(),
            exposure: Some(self.exposure.clone()),
            counters: self.counters.clone(),
            stages: view::FILTER | view::SCORE | view::PICK,
            max_in_flight: u32::try_from(WINDOW).unwrap_or(u32::MAX),
            // The spec's generation arrives with the `plugins` row.
            generation: 0,
        }
    }
}

/// By the contract's rule, the first `Decide` stream to settle fixes the version, a stream opened
/// while one stands is offered it alone, and the last one's end frees it.
pub(crate) struct Spoken {
    stand: watch::Sender<Stand>,
}

#[derive(Clone, Copy, Default)]
struct Stand {
    fixed: u32,
    standing: usize,
    /// The settles that fixed a version, the last one with them: a stream that settles where none
    /// stands and ends between two looks of the events task shows in this count alone.
    settles: u64,
}

impl Default for Spoken {
    fn default() -> Self {
        Self {
            stand: watch::Sender::new(Stand::default()),
        }
    }
}

impl Spoken {
    fn stand(&self) -> Stand {
        *self.stand.borrow()
    }

    fn offer(&self, versions: &RangeInclusive<u32>) -> (u32, u32) {
        match self.stand() {
            Stand { standing: 0, .. } => (*versions.start(), *versions.end()),
            Stand { fixed, .. } => (fixed, fixed),
        }
    }

    /// An ack that names a version other than the fixed one returns the fixed one: two streams were
    /// offered the range, and this one settled second.
    fn settle(&self, version: u32) -> Result<Standing<'_>, u32> {
        let mut other = None;
        self.stand.send_if_modified(|stand| {
            if stand.standing == 0 {
                stand.fixed = version;
                stand.standing = 1;
                stand.settles += 1;
                return true;
            }
            if stand.fixed == version {
                stand.standing += 1;
            } else {
                other = Some(stand.fixed);
            }
            false
        });
        match other {
            None => Ok(Standing(self)),
            Some(fixed) => Err(fixed),
        }
    }

    /// Returns true when a stream stands on a version older than `since`; an event that version
    /// first carries is then written to no stream, so it is not raised.
    pub(crate) fn stands_under(&self, since: u32) -> bool {
        let stand = self.stand();
        stand.standing != 0 && stand.fixed < since
    }
}

struct Standing<'a>(&'a Spoken);

impl Drop for Standing<'_> {
    fn drop(&mut self) {
        // No waiter reads a stream's end: the version stays the last one
        // fixed, and the next settle says what it is.
        self.0.stand.send_if_modified(|stand| {
            stand.standing = stand.standing.saturating_sub(1);
            false
        });
    }
}

pub(crate) trait LaneEvents: Send + Sync {
    fn connected(&self);
    fn stream_failed(&self, why: &str, at: Instant);
    fn late_answer(&self);
    fn observe_failed(&self, why: &str);
}

#[derive(Clone, Debug)]
pub(crate) enum Fault {
    Init(String),
    Stream(String),
}

impl fmt::Display for Fault {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Init(why) => write!(f, "init failed: {why}"),
            Self::Stream(why) => f.write_str(why),
        }
    }
}

impl From<&str> for Fault {
    fn from(why: &str) -> Self {
        Self::Stream(why.to_owned())
    }
}

impl From<String> for Fault {
    fn from(why: String) -> Self {
        Self::Stream(bounded(why))
    }
}

enum LaneState {
    Cold,
    Connecting,
    Ready {
        tx: mpsc::Sender<proto::PluginRequest>,
        stages: u32,
    },
    Failed(Fault, Instant),
}

#[derive(Default)]
struct Pending {
    /// The decision id an answer is wanted for; `0` when the place is free.
    id: u64,
    answer: Option<(Instant, proto::PluginDecision)>,
    broken: bool,
}

#[derive(Default)]
struct Table([Pending; WINDOW]);

impl Table {
    fn place(&mut self, id: u64) -> Option<&mut Pending> {
        self.0.iter_mut().find(|pending| pending.id == id)
    }

    fn arm(&mut self, id: u64) -> bool {
        let Some(free) = self.place(0) else {
            return false;
        };
        free.id = id;
        true
    }

    fn free(&mut self, id: u64) -> bool {
        if id == 0 {
            return false;
        }
        let Some(pending) = self.place(id) else {
            return false;
        };
        *pending = Pending::default();
        true
    }
}

pub(crate) struct Lane {
    peer: Arc<Peer>,
    events: Weak<dyn LaneEvents>,
    state: Mutex<LaneState>,
    ready: Condvar,
    pending: Mutex<Table>,
    answered: Condvar,
    witness: Arc<Witness>,
    ids: AtomicU64,
    closed: Notify,
}

impl fmt::Debug for Lane {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Lane")
            .field("plugin", &self.peer.name)
            .finish_non_exhaustive()
    }
}

pub(crate) enum Readiness {
    Ready(u32),
    NotYet,
    Failed,
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum SendError {
    NotReady,
    Full,
}

pub(crate) enum Wait {
    Answered(Instant, proto::PluginDecision),
    Missed,
    Broken,
}

impl Lane {
    fn new(peer: Arc<Peer>, events: Weak<dyn LaneEvents>, witness: Arc<Witness>) -> Self {
        Self {
            peer,
            events,
            state: Mutex::new(LaneState::Cold),
            ready: Condvar::new(),
            pending: Mutex::new(Table::default()),
            answered: Condvar::new(),
            witness,
            ids: AtomicU64::new(0),
            closed: Notify::new(),
        }
    }

    pub(crate) fn next_id(&self) -> u64 {
        self.ids.fetch_add(1, Ordering::Relaxed) + 1
    }

    pub(crate) fn ensure_connecting(self: &Arc<Self>, runtime: &Runtime) {
        self.ask(runtime, RECONNECT_PAUSE);
    }

    pub(crate) fn connect(self: &Arc<Self>, runtime: &Runtime) {
        self.ask(runtime, Duration::ZERO);
    }

    fn ask(self: &Arc<Self>, runtime: &Runtime, pause: Duration) {
        debug_assert!(
            self.is_of(runtime),
            "a lane asks the runtime that made it for its stream"
        );
        let mut state = self.state.lock();
        let due = match &*state {
            LaneState::Cold => true,
            LaneState::Failed(_, at) => at.elapsed() >= pause,
            LaneState::Connecting | LaneState::Ready { .. } => false,
        };
        if due {
            *state = LaneState::Connecting;
            drop(state);
            if !runtime.send(Command::Connect(Arc::clone(self))) {
                self.fail("the plugin runtime is gone".into());
            }
        }
    }

    fn is_of(&self, runtime: &Runtime) -> bool {
        runtime.stamps(&self.witness)
    }

    pub(crate) fn stalled_between(&self, from: Instant, until: Instant) -> bool {
        self.witness.stalled_between(from, until)
    }

    pub(crate) fn stages(&self) -> Option<u32> {
        match &*self.state.lock() {
            LaneState::Ready { stages, .. } => Some(*stages),
            _ => None,
        }
    }

    pub(crate) fn wait_ready(&self, deadline: Instant) -> Readiness {
        let mut state = self.state.lock();
        loop {
            match &*state {
                LaneState::Ready { stages, .. } => return Readiness::Ready(*stages),
                LaneState::Failed(..) | LaneState::Cold => return Readiness::Failed,
                LaneState::Connecting => {
                    if self.ready.wait_until(&mut state, deadline).timed_out() {
                        return match &*state {
                            LaneState::Ready { stages, .. } => Readiness::Ready(*stages),
                            LaneState::Connecting => Readiness::NotYet,
                            LaneState::Failed(..) | LaneState::Cold => Readiness::Failed,
                        };
                    }
                }
            }
        }
    }

    pub(crate) fn failure(&self) -> Option<Fault> {
        match &*self.state.lock() {
            LaneState::Failed(why, _) => Some(why.clone()),
            _ => None,
        }
    }

    pub(crate) fn send(
        &self,
        decision_id: u64,
        frame: proto::PluginDecide,
    ) -> Result<Instant, SendError> {
        let state = self.state.lock();
        let LaneState::Ready { tx, .. } = &*state else {
            return Err(SendError::NotReady);
        };
        let at = Instant::now();
        if !self.pending.lock().arm(decision_id) {
            return Err(SendError::Full);
        }
        self.witness.took_flight(at);
        let request = proto::PluginRequest {
            request: Some(proto::plugin_request::Request::Decide(frame)),
        };
        match tx.try_send(request) {
            Ok(()) => Ok(at),
            Err(mpsc::error::TrySendError::Full(_)) => {
                self.free(&mut self.pending.lock(), decision_id);
                Err(SendError::Full)
            }
            Err(mpsc::error::TrySendError::Closed(_)) => {
                self.free(&mut self.pending.lock(), decision_id);
                Err(SendError::NotReady)
            }
        }
    }

    /// The place is free when this returns, so an answer after a miss is late; an answer already in
    /// its place is returned whenever it arrived.
    pub(crate) fn wait_answer(&self, decision_id: u64, deadline: Instant) -> Wait {
        let mut table = self.pending.lock();
        loop {
            let Some(pending) = table.place(decision_id) else {
                return Wait::Broken;
            };
            if let Some((arrived, answer)) = pending.answer.take() {
                self.free(&mut table, decision_id);
                return Wait::Answered(arrived, answer);
            }
            if pending.broken {
                self.free(&mut table, decision_id);
                return Wait::Broken;
            }
            if self.answered.wait_until(&mut table, deadline).timed_out() {
                let answer = table.place(decision_id).and_then(|p| p.answer.take());
                self.free(&mut table, decision_id);
                return match answer {
                    Some((arrived, answer)) => Wait::Answered(arrived, answer),
                    None => Wait::Missed,
                };
            }
        }
    }

    pub(crate) fn forget(&self, decision_id: u64) {
        self.free(&mut self.pending.lock(), decision_id);
    }

    fn free(&self, table: &mut Table, decision_id: u64) {
        if table.free(decision_id) {
            self.witness.landed();
        }
    }

    pub(crate) fn close(&self) {
        self.fail("the plugin was dropped".into());
        self.closed.notify_one();
    }

    fn events(&self) -> Option<Arc<dyn LaneEvents>> {
        self.events.upgrade()
    }

    fn set_ready(&self, tx: mpsc::Sender<proto::PluginRequest>, stages: u32) {
        *self.state.lock() = LaneState::Ready { tx, stages };
        self.ready.notify_all();
    }

    fn fail(&self, why: Fault) -> Instant {
        let at = Instant::now();
        *self.state.lock() = LaneState::Failed(why, at);
        self.ready.notify_all();
        for pending in &mut self.pending.lock().0 {
            pending.broken = pending.id != 0;
        }
        self.answered.notify_all();
        at
    }

    /// The state is failed before the plugin is told, because the telling reads the host's clock,
    /// which may panic; the telling carries the instant the lane's pause runs from.
    fn fail_and_tell(&self, why: Fault) {
        let said = why.to_string();
        let at = self.fail(why);
        if let Some(events) = self.events() {
            events.stream_failed(&said, at);
        }
    }

    fn deliver(&self, decision: proto::PluginDecision) {
        // The I/O thread ran: an answer is stamped before it is handed on,
        // so a gap it arrives across is on the witness when it is read.
        let arrived = self.witness.stamp();
        let mut table = self.pending.lock();
        let place = match decision.decision_id {
            0 => None,
            id => table.place(id),
        };
        if let Some(pending) = place {
            pending.answer = Some((arrived, decision));
            drop(table);
            self.answered.notify_all();
        } else {
            drop(table);
            if let Some(events) = self.events() {
                events.late_answer();
            }
        }
    }
}

impl Drop for Lane {
    fn drop(&mut self) {
        // A frame still in its place when the lane goes never lands.
        for pending in &self.pending.get_mut().0 {
            if pending.id != 0 {
                self.witness.landed();
            }
        }
    }
}

pub(crate) struct ObserveLane {
    peer: Arc<Peer>,
    events: Weak<dyn LaneEvents>,
    queue: Mutex<Option<mpsc::Receiver<proto::ObserveRequest>>>,
}

impl ObserveLane {
    pub(crate) fn new(
        peer: Arc<Peer>,
        events: Weak<dyn LaneEvents>,
        queue: mpsc::Receiver<proto::ObserveRequest>,
    ) -> Self {
        Self {
            peer,
            events,
            queue: Mutex::new(Some(queue)),
        }
    }

    fn failed(&self, why: &str) {
        if let Some(events) = self.events.upgrade() {
            events.observe_failed(why);
        }
    }
}

pub(crate) enum Command {
    Connect(Arc<Lane>),
    Observe(Arc<ObserveLane>),
    #[cfg(feature = "test-util")]
    Hold(Duration, oneshot::Sender<()>),
}

/// The I/O thread every gRPC plugin of a process shares: a current-thread runtime that owns the
/// streams, and the clock the breakers read.
pub struct Runtime {
    decisions: Arc<OpenDecisions>,
    commands: mpsc::UnboundedSender<Command>,
    clock: Box<dyn Fn() -> u64 + Send + Sync>,
    witness: Arc<Witness>,
    io: Option<thread::JoinHandle<()>>,
}

impl fmt::Debug for Runtime {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Runtime").finish_non_exhaustive()
    }
}

impl Runtime {
    /// The runtime over `decisions`, on the process's monotonic clock.
    pub fn new(decisions: &Arc<OpenDecisions>) -> Result<Arc<Self>, io::Error> {
        let start = Instant::now();
        Self::with_clock(decisions, move || {
            u64::try_from(start.elapsed().as_micros()).unwrap_or(u64::MAX)
        })
    }

    /// The clock is in microseconds; the breakers' windows and cool-downs read it.
    pub fn with_clock(
        decisions: &Arc<OpenDecisions>,
        clock: impl Fn() -> u64 + Send + Sync + 'static,
    ) -> Result<Arc<Self>, io::Error> {
        let (commands, rx) = mpsc::unbounded_channel();
        let witness = Arc::new(Witness::new());
        // The I/O thread says whether its event loop built before the constructor returns, so a
        // host that cannot build one reads the error where it asked.
        let (built, building) = sync_channel(1);
        let io = thread::Builder::new()
            .name("smg-policy-grpc".to_owned())
            .spawn({
                let witness = Arc::clone(&witness);
                move || {
                    let io_loop = match tokio::runtime::Builder::new_current_thread()
                        .enable_all()
                        .build()
                    {
                        Ok(io_loop) => io_loop,
                        Err(error) => {
                            let _ = built.send(Err(error));
                            return;
                        }
                    };
                    let _ = built.send(Ok(()));
                    io_loop.block_on(async move { drop(run_commands(rx, witness).await) });
                }
            })?;
        match building.recv() {
            Ok(Ok(())) => {}
            Ok(Err(error)) => {
                let _ = io.join();
                return Err(error);
            }
            Err(_) => {
                let _ = io.join();
                return Err(io::Error::other(
                    "the I/O thread ended before its event loop was built",
                ));
            }
        }
        Ok(Arc::new(Self {
            decisions: Arc::clone(decisions),
            commands,
            clock: Box::new(clock),
            witness,
            io: Some(io),
        }))
    }

    /// Microseconds on the runtime's clock.
    pub fn now_micros(&self) -> u64 {
        (self.clock)()
    }

    pub(super) fn decision_budget(&self) -> RefMut<'_, Budget> {
        self.decisions.on_this_thread()
    }

    pub(crate) fn lane(&self, peer: Arc<Peer>, events: Weak<dyn LaneEvents>) -> Lane {
        Lane::new(peer, events, Arc::clone(&self.witness))
    }

    fn stamps(&self, witness: &Arc<Witness>) -> bool {
        Arc::ptr_eq(&self.witness, witness)
    }

    pub(crate) fn send(&self, command: Command) -> bool {
        self.commands.send(command).is_ok()
    }

    /// Holds the I/O thread off its work for `hold` and returns once the hold began, so a test can
    /// stand in for a host that takes the thread's core.
    #[cfg(feature = "test-util")]
    #[doc(hidden)]
    pub fn hold_io(&self, hold: Duration) {
        let (held, began) = oneshot::channel();
        if self.send(Command::Hold(hold, held)) {
            let _ = began.blocking_recv();
        }
    }
}

impl Drop for Runtime {
    fn drop(&mut self) {
        // The sender goes first so the I/O loop ends and drops every stream; the thread is not
        // joined when the last plugin went on that thread itself.
        let (closed, _) = mpsc::unbounded_channel();
        drop(std::mem::replace(&mut self.commands, closed));
        if let Some(io) = self.io.take() {
            if io.thread().id() != thread::current().id() {
                let _ = io.join();
            }
        }
    }
}

async fn run_commands(
    mut commands: mpsc::UnboundedReceiver<Command>,
    witness: Arc<Witness>,
) -> JoinSet<()> {
    let mut streams = JoinSet::new();
    streams.spawn(witness.ticks());
    loop {
        tokio::select! {
            command = commands.recv() => match command {
                Some(Command::Connect(lane)) => {
                    streams.spawn(run_lane(lane));
                }
                Some(Command::Observe(lane)) => {
                    streams.spawn(run_observe(lane));
                }
                #[cfg(feature = "test-util")]
                Some(Command::Hold(hold, held)) => {
                    let _ = held.send(());
                    thread::sleep(hold);
                }
                None => break,
            },
            Some(ended) = streams.join_next() => {
                if let Some(error) = ended.err().filter(tokio::task::JoinError::is_panic) {
                    tracing::error!(%error, "a plugin stream's task panicked");
                }
            }
        }
    }
    streams
}

struct Caught<F>(Pin<Box<F>>);

impl<F: Future> Future for Caught<F> {
    type Output = thread::Result<F::Output>;

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let turn = self.0.as_mut();
        match panic::catch_unwind(AssertUnwindSafe(|| turn.poll(cx))) {
            Ok(Poll::Pending) => Poll::Pending,
            Ok(Poll::Ready(output)) => Poll::Ready(Ok(output)),
            Err(panicked) => Poll::Ready(Err(panicked)),
        }
    }
}

fn panic_text(panicked: &(dyn Any + Send)) -> &str {
    panicked
        .downcast_ref::<&str>()
        .copied()
        .or_else(|| panicked.downcast_ref::<String>().map(String::as_str))
        .unwrap_or("a panic with no words")
}

fn chain(error: &dyn Error) -> String {
    let mut text = error.to_string();
    let mut source = error.source();
    while let Some(cause) = source {
        text.push_str(": ");
        text.push_str(&cause.to_string());
        source = cause.source();
    }
    text
}

async fn connect_unix(
    path: PathBuf,
    peer_uid: Option<u32>,
) -> Result<TokioIo<UnixStream>, io::Error> {
    let stream = UnixStream::connect(&path).await?;
    let expected = peer_uid.unwrap_or_else(|| rustix::process::geteuid().as_raw());
    let peer = stream.peer_cred()?.uid();
    if peer != expected {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            format!("the plugin's peer runs as uid {peer}, not {expected}"),
        ));
    }
    Ok(TokioIo::new(stream))
}

async fn channel(transport: &Transport, connect: Duration) -> Result<Channel, String> {
    match transport {
        Transport::Unix { path, peer_uid } => {
            let path = path.clone();
            let peer_uid = *peer_uid;
            // The authority is a placeholder: the connector dials the path.
            Endpoint::from_static("http://plugin.invalid")
                .connect_timeout(connect)
                .connect_with_connector(service_fn(move |_: Uri| {
                    connect_unix(path.clone(), peer_uid)
                }))
                .await
                .map_err(|e| chain(&e))
        }
        Transport::Tls { address, tls } => {
            // Installed once before the first stream unless the host installed its own provider.
            let _ = ring::default_provider().install_default();
            Endpoint::from_shared(format!("https://{address}"))
                .map_err(|e| chain(&e))?
                .tls_config(
                    ClientTlsConfig::new()
                        .ca_certificate(Certificate::from_pem(&tls.ca_pem))
                        .identity(Identity::from_pem(&tls.cert_pem, &tls.key_pem))
                        .domain_name(tls.server_name.clone()),
                )
                .map_err(|e| chain(&e))?
                .connect_timeout(connect)
                .connect()
                .await
                .map_err(|e| chain(&e))
        }
    }
}

type Inbound = tonic::Streaming<proto::PluginResponse>;

type Settled<'a> = (
    mpsc::Sender<proto::PluginRequest>,
    Inbound,
    u32,
    Standing<'a>,
);

async fn open_decide(peer: &Peer) -> Result<Settled<'_>, Fault> {
    let connect = peer.connect;
    let channel = tokio::time::timeout(connect, channel(&peer.transport, connect))
        .await
        .map_err(|_| "the connect did not settle within its frame")??;
    let mut client = PolicyPluginClient::new(channel).max_decoding_message_size(peer.answer_bytes);
    let (tx, rx) = mpsc::channel(WINDOW + 1);
    let (min, max) = peer.spoken.offer(&peer.versions);
    tx.try_send(proto::PluginRequest {
        request: Some(proto::plugin_request::Request::Hello(
            peer.hello((min, max)),
        )),
    })
    .map_err(|_| "the hello did not enter the stream")?;
    let response = tokio::time::timeout(
        connect,
        client.decide(tonic::Request::new(ReceiverStream::new(rx))),
    )
    .await
    .map_err(|_| "the stream did not open within the connect frame")?
    .map_err(|status| status.to_string())?;
    let mut inbound = response.into_inner();
    let first = tokio::time::timeout(connect, inbound.message())
        .await
        .map_err(|_| "the hello was not acked within the connect frame")?
        .map_err(|status| status.to_string())?;
    match first {
        Some(proto::PluginResponse {
            response: Some(proto::plugin_response::Response::Hello(ack)),
        }) => {
            if !ack.ok {
                return Err(Fault::Init(bounded(ack.error)));
            }
            if !(min..=max).contains(&ack.protocol) {
                let offered = if min == max {
                    min.to_string()
                } else {
                    format!("{min} to {max}")
                };
                return Err(format!(
                    "the plugin chose protocol {}, outside the offered {offered}",
                    ack.protocol
                )
                .into());
            }
            match peer.spoken.settle(ack.protocol) {
                Ok(standing) => Ok((tx, inbound, ack.stages, standing)),
                Err(fixed) => Err(format!(
                    "the plugin chose protocol {} on this stream and {fixed} on the one that settled first",
                    ack.protocol
                )
                .into()),
            }
        }
        Some(_) => Err("the first frame was not the hello's ack".into()),
        None => Err("the stream ended before the hello's ack".into()),
    }
}

async fn run_lane(lane: Arc<Lane>) {
    let (tx, mut inbound, stages, standing) = match open_decide(&lane.peer).await {
        Ok(opened) => opened,
        Err(why) => {
            lane.fail_and_tell(why);
            return;
        }
    };
    lane.set_ready(tx, stages);
    if let Some(events) = lane.events() {
        events.connected();
    }
    let why = loop {
        tokio::select! {
            () = lane.closed.notified() => break "the plugin was dropped".to_owned(),
            message = inbound.message() => match message {
                Ok(Some(proto::PluginResponse {
                    response: Some(proto::plugin_response::Response::Decision(decision)),
                })) => lane.deliver(decision),
                Ok(Some(_)) => {}
                Ok(None) => break "the plugin ended the stream".to_owned(),
                Err(status) => break status.to_string(),
            },
        }
    };
    // The stream's stand on its plugin's version goes first, however the stream ended, so a stream
    // opened on this failure is offered what the other streams leave.
    drop(standing);
    lane.fail_and_tell(Fault::Stream(bounded(why)));
}

async fn run_observe(lane: Arc<ObserveLane>) {
    let peer = &*lane.peer;
    observe(&lane, |version| open_observe(peer, version)).await;
}

#[derive(Default)]
struct Said {
    outage: bool,
    streak: bool,
}

impl Said {
    fn ended(&mut self, stood: bool) -> bool {
        if stood {
            *self = Self::default();
        }
        !std::mem::replace(&mut self.outage, true)
    }

    fn panicked(&mut self) -> bool {
        !std::mem::replace(&mut self.streak, true)
    }
}

type Opened<C> = (C, mpsc::Sender<proto::ObserveRequest>);

async fn observe<O, F, C, T>(lane: &ObserveLane, mut open: O)
where
    O: FnMut(u32) -> F,
    F: Future<Output = Result<Opened<C>, Cow<'static, str>>>,
    C: Future<Output = Result<T, tonic::Status>>,
{
    let Some(mut queue) = lane.queue.lock().take() else {
        return;
    };
    // Both counts only grow, so a number never goes down, on one stream or across two.
    let mut sent = 0_u64;
    let mut lost = 0_u64;
    let mut said = Said::default();
    let mut kept = None;
    while let Err(panicked) = Caught(Box::pin(observe_streams(
        lane, &mut queue, &mut kept, &mut sent, &mut lost, &mut said, &mut open,
    )))
    .await
    {
        if said.panicked() {
            tracing::error!(
                plugin = lane.peer.name,
                error = panic_text(&*panicked),
                "a plugin's observe task panicked"
            );
        }
        tokio::time::sleep(RECONNECT_PAUSE).await;
    }
}

/// A count carried late, by a thread that read it before another's refusal, moves no number back.
fn number(sent: &mut u64, lost: &mut u64, carried: u64) -> u64 {
    *lost = (*lost).max(carried);
    *sent += 1;
    *sent + *lost
}

/// Nothing answers a hello here, so it names `version` alone: the one the plugin's `Decide` streams
/// fixed.
async fn open_observe(
    peer: &Peer,
    version: u32,
) -> Result<
    Opened<impl Future<Output = Result<tonic::Response<proto::Ack>, tonic::Status>>>,
    Cow<'static, str>,
> {
    let dialled = tokio::time::timeout(peer.connect, channel(&peer.transport, peer.connect));
    let channel = match dialled.await {
        Ok(Ok(channel)) => channel,
        Ok(Err(why)) => return Err(Cow::Owned(why)),
        Err(_) => return Err(Cow::Borrowed("the connect did not settle within its frame")),
    };
    let mut client = PolicyPluginClient::new(channel).max_decoding_message_size(peer.answer_bytes);
    let (tx, rx) = mpsc::channel::<proto::ObserveRequest>(OBSERVE_WINDOW);
    let hello = proto::ObserveRequest {
        request: Some(proto::observe_request::Request::Hello(
            peer.hello((version, version)),
        )),
    };
    tx.try_send(hello)
        .map_err(|_| "the hello did not enter the stream")?;
    let call = async move {
        client
            .observe(tonic::Request::new(ReceiverStream::new(rx)))
            .await
    };
    Ok((call, tx))
}

async fn observe_streams<O, F, C, T>(
    lane: &ObserveLane,
    queue: &mut mpsc::Receiver<proto::ObserveRequest>,
    kept: &mut Option<Kept>,
    sent: &mut u64,
    lost: &mut u64,
    said: &mut Said,
    open: &mut O,
) where
    O: FnMut(u32) -> F,
    F: Future<Output = Result<Opened<C>, Cow<'static, str>>>,
    C: Future<Output = Result<T, tonic::Status>>,
{
    let frame = lane.peer.connect;
    let mut spoken = lane.peer.spoken.stand.subscribe();
    loop {
        if lane.events.strong_count() == 0 {
            return;
        }
        let (since, under) = kept
            .as_ref()
            .map_or((0, 0), |kept| (carried_since(&kept.word), kept.settles));
        let settled = spoken.wait_for(|stand| {
            stand.fixed != 0
                && (stand.standing != 0 || stand.fixed >= since || stand.settles != under)
        });
        let version = match tokio::time::timeout(frame, settled).await {
            Ok(Ok(stand)) => stand.fixed,
            Ok(Err(_)) => return,
            Err(_) => continue,
        };
        let (call, tx) = match open(version).await {
            Ok(opened) => opened,
            Err(why) => {
                // The state first, the telling after: a telling that panics is told once an outage.
                if said.ended(false) {
                    lane.failed(&why);
                }
                tokio::time::sleep(frame).await;
                continue;
            }
        };
        let moved = async {
            if spoken
                .wait_for(|stand| stand.fixed != version)
                .await
                .is_err()
            {
                std::future::pending::<()>().await;
            }
        };
        let requests = Requests {
            tx,
            version,
            spoken: &lane.peer.spoken,
            kept: &mut *kept,
        };
        let ended = match forward(call, requests, queue, sent, lost, frame, moved).await {
            Turn::Dropped => return,
            Turn::Moved { stood } => {
                if stood {
                    *said = Said::default();
                }
                continue;
            }
            Turn::Ended(ended) => ended,
        };
        if said.ended(ended.stood) {
            lane.failed(&ended.why);
        }
        // The pause runs from the instant the end was seen: a turn's wait
        // for the call's outcome is inside it.
        tokio::time::sleep_until(ended.at + frame).await;
    }
}

fn carried_since(request: &proto::ObserveRequest) -> u32 {
    match &request.request {
        Some(proto::observe_request::Request::Event(numbered)) => {
            numbered.event.as_ref().map_or(0, view::since)
        }
        _ => 0,
    }
}

struct Requests<'a> {
    tx: mpsc::Sender<proto::ObserveRequest>,
    version: u32,
    spoken: &'a Spoken,
    kept: &'a mut Option<Kept>,
}

struct Kept {
    word: proto::ObserveRequest,
    settles: u64,
}

enum Turn {
    Dropped,
    Moved { stood: bool },
    Ended(Ended),
}

struct Ended {
    why: Cow<'static, str>,
    stood: bool,
    at: tokio::time::Instant,
}

enum Found {
    Next,
    Yields,
    Gone,
    Closed,
}

async fn forward<C, T, M>(
    call: C,
    requests: Requests<'_>,
    queue: &mut mpsc::Receiver<proto::ObserveRequest>,
    sent: &mut u64,
    lost: &mut u64,
    frame: Duration,
    moved: M,
) -> Turn
where
    C: Future<Output = Result<T, tonic::Status>>,
    M: Future<Output = ()>,
{
    let Requests {
        tx,
        version,
        spoken,
        kept,
    } = requests;
    tokio::pin!(call);
    tokio::pin!(moved);
    let opened = tokio::time::Instant::now();
    let (outcome, at) = loop {
        // A word the call's version has no kind for is judged before room, so it does not wait
        // behind a full window.
        let send = async {
            let (mut event, under) = match kept.take() {
                Some(kept) => (kept.word, Some(kept.settles)),
                None => match queue.recv().await {
                    Some(event) => (event, None),
                    None => return Found::Closed,
                },
            };
            if let Some(proto::observe_request::Request::Event(numbered)) = event.request.as_ref() {
                let newer = numbered
                    .event
                    .as_ref()
                    .is_some_and(|event| view::since(event) > version);
                if newer {
                    let stand = spoken.stand();
                    let fixed = stand.fixed == version;
                    let settled = under.is_some_and(|under| stand.settles != under);
                    if fixed && (stand.standing != 0 || settled) {
                        *lost = (*lost).max(numbered.seq);
                        return Found::Next;
                    }
                    *kept = Some(Kept {
                        word: event,
                        settles: stand.settles,
                    });
                    return Found::Yields;
                }
            }
            let room = match tx.try_reserve() {
                Ok(room) => room,
                Err(refused) => {
                    let settles = under.unwrap_or_else(|| spoken.stand().settles);
                    *kept = Some(Kept {
                        word: event,
                        settles,
                    });
                    if matches!(refused, mpsc::error::TrySendError::Closed(())) {
                        return Found::Gone;
                    }
                    // The room this wait finds is given back: the turn that
                    // follows takes the kept event and asks again.
                    loop {
                        match tokio::time::timeout(frame, tx.reserve()).await {
                            Ok(Ok(_)) => return Found::Next,
                            Ok(Err(_)) => return Found::Gone,
                            Err(_) if queue.is_closed() => return Found::Closed,
                            Err(_) => {}
                        }
                    }
                }
            };
            // Numbered here, where it enters the stream: one task numbers
            // every event, in the order it sends.
            if let Some(proto::observe_request::Request::Event(numbered)) = event.request.as_mut() {
                numbered.seq = number(sent, lost, numbered.seq);
            }
            room.send(event);
            Found::Next
        };
        // One event a turn, and the move ahead of it: a call whose version
        // a settle has left takes no further event.
        let found = tokio::select! {
            biased;
            () = &mut moved => Found::Yields,
            outcome = &mut call => break (Some(outcome), tokio::time::Instant::now()),
            found = send => found,
        };
        match found {
            Found::Next => {}
            Found::Closed => {
                drop(tx);
                let _ = tokio::time::timeout(frame, &mut call).await;
                return Turn::Dropped;
            }
            Found::Yields => {
                let stood = opened.elapsed() >= STAND;
                drop(tx);
                let _ = tokio::time::timeout(frame, &mut call).await;
                return Turn::Moved { stood };
            }
            Found::Gone => {
                let at = tokio::time::Instant::now();
                break (tokio::time::timeout(frame, &mut call).await.ok(), at);
            }
        }
    };
    let why = match outcome {
        Some(Ok(_)) => Cow::Borrowed("the plugin ended the observe stream"),
        Some(Err(status)) => Cow::Owned(bounded(status.to_string())),
        None => Cow::Borrowed("the observe stream took no more events"),
    };
    Turn::Ended(Ended {
        why,
        stood: at.duration_since(opened) >= STAND,
        at,
    })
}

#[cfg(test)]
#[path = "../../../tests/unit/plugins/grpc/runtime/tests.rs"]
mod tests;
