use std::{
    collections::{BTreeSet, HashMap, VecDeque},
    future::{pending, Future},
    pin::pin,
    sync::{
        atomic::{AtomicU64, AtomicUsize, Ordering},
        Arc, Mutex, MutexGuard, OnceLock, PoisonError,
    },
    time::Duration,
};

use engine_zmq_client::{
    codec::OpaqueValue,
    mock_engine::{
        default_ready_response, hello_in_group, wait_for_endpoint, EngineInbound, MockEngineOutput,
    },
    protocol::{
        handshake::{HandshakeInitMessage, REQUEST_KIND_ADD},
        vllm::{
            logprobs::{Logprobs, PositionLogprobs, TokenLogprob},
            output::{
                DpControlMessage, DpControlOutput, EngineCoreEvent, EngineCoreEventType,
                EngineCoreFinishReason, EngineCoreOutput, EngineCoreOutputs, RequestBatchOutputs,
                RequestError, StopReason, UtilityCallOutput, UtilityOutput,
            },
            request::{EngineCoreRequest, MmFeaturesPayload},
            stats::{PrefillStats, SchedulerStats},
        },
    },
    EngineId, Error, ENGINE_CORE_DEAD_SENTINEL,
};
use tokio::{
    sync::{
        mpsc::{self, error::TryRecvError},
        watch,
    },
    task::{AbortHandle, JoinSet},
    time::Instant,
};

use crate::{
    bootstrap::{accept_and_close, bind},
    config::{Config, Role, ZmqWire},
    drain::InFlight,
    engine::{
        AdapterNamespace, BlockMedia, Engine, ErrorCause, GenEvent, Injected, LoadSnapshot,
        NewRequest, RequestNamespace, SchedEvent, SchedKind,
    },
    kv_zmq,
    script::{self, Answer, MatchedStop},
    stated_load,
};

// zeromq queues sends and exposes no flush/linger operation. Keep both sockets
// alive briefly after the last queued output so its background writer and the
// frontend can consume it before input EOF fails the frontend's requests.
// This is best-effort transport linger, not a delivery acknowledgement; the
// process-wide drain deadline still bounds shutdown if the frontend is stuck.
pub(crate) const OUTPUT_LINGER: Duration = Duration::from_secs(1);

/// A gateway binds a worker's handshake at its first health probe, up to one check interval (60 s
/// by default) after start; three 30 s rounds outlive that.
pub(crate) const DIAL_ROUNDS: u32 = 3;

#[derive(Default)]
pub struct OutputCounts {
    pub(crate) batch_messages: AtomicU64,
    pub(crate) outputs: AtomicU64,
    parks: AtomicU64,
    wakes: AtomicU64,
    wave: AtomicU64,
}

impl OutputCounts {
    fn pushed(&self, message: &EngineCoreOutputs) {
        if let Some(batch) = message.as_request_batch() {
            self.batch_messages.fetch_add(1, Ordering::Relaxed);
            self.outputs
                .fetch_add(batch.outputs.len() as u64, Ordering::Relaxed);
        }
    }

    fn parked(&self, next: u64) {
        self.parks.fetch_add(1, Ordering::Relaxed);
        self.wave.store(next, Ordering::Relaxed);
    }

    fn woken(&self, wave: u64) {
        self.wakes.fetch_add(1, Ordering::Relaxed);
        self.wave.store(wave, Ordering::Relaxed);
    }

    fn set_wave(&self, wave: u64) {
        self.wave.store(wave, Ordering::Relaxed);
    }

    pub fn read(&self) -> (u64, u64) {
        (
            self.batch_messages.load(Ordering::Relaxed),
            self.outputs.load(Ordering::Relaxed),
        )
    }

    pub fn waves(&self) -> (u64, u64, u64) {
        (
            self.parks.load(Ordering::Relaxed),
            self.wakes.load(Ordering::Relaxed),
            self.wave.load(Ordering::Relaxed),
        )
    }
}

static OUTPUT_COUNTS: OnceLock<Mutex<HashMap<String, Arc<OutputCounts>>>> = OnceLock::new();

/// Registers fresh counters for a newly connected rank, replacing any earlier connection's.
pub(crate) fn register_output_counts(name: &str) -> Arc<OutputCounts> {
    let counts = Arc::<OutputCounts>::default();
    OUTPUT_COUNTS
        .get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .insert(name.to_string(), counts.clone());
    counts
}

pub fn rank_output_counts(name: &str) -> Option<Arc<OutputCounts>> {
    OUTPUT_COUNTS
        .get()?
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .get(name)
        .cloned()
}

static LIVE_RANKS: OnceLock<Mutex<HashMap<String, watch::Sender<bool>>>> = OnceLock::new();

pub(crate) fn register_live_rank(name: &str, trigger: watch::Sender<bool>) {
    LIVE_RANKS
        .get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .insert(name.to_string(), trigger);
}

/// Sends one raw `ENGINE_CORE_DEAD` frame on the named live ZMQ rank and ends it.
pub fn send_engine_dead(name: &str) -> bool {
    let Some(ranks) = LIVE_RANKS.get() else {
        return false;
    };
    let mut ranks = ranks.lock().unwrap_or_else(PoisonError::into_inner);
    let Some(trigger) = ranks.remove(name) else {
        return false;
    };
    // Hold the lock across send so retire_live_rank on another thread cannot drop die_rx in between.
    trigger.send(true).is_ok()
}

pub(crate) fn retire_live_rank(name: &str, die_rx: watch::Receiver<bool>) -> bool {
    let Some(ranks) = LIVE_RANKS.get() else {
        return *die_rx.borrow();
    };
    let mut ranks = ranks.lock().unwrap_or_else(PoisonError::into_inner);
    let fired = *die_rx.borrow();
    drop(die_rx);
    if ranks.get(name).is_some_and(watch::Sender::is_closed) {
        ranks.remove(name);
    }
    fired
}

pub(crate) async fn wait_dead(rx: &mut watch::Receiver<bool>) {
    if rx.wait_for(|&dead| dead).await.is_err() {
        pending::<()>().await;
    }
}

struct LockstepGroup {
    state: Mutex<SyncState>,
    completed: watch::Sender<u64>,
}

struct SyncState {
    size: usize,
    joined: usize,
    members: usize,
    arrived: usize,
    with_work: usize,
    round: u64,
    outcome: Step,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Step {
    Run,
    Park,
}

struct ArrivalGuard<'a> {
    group: &'a LockstepGroup,
    round: u64,
    has_work: bool,
    armed: bool,
}

impl Drop for ArrivalGuard<'_> {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        let mut state = self
            .group
            .state
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if state.round == self.round {
            state.arrived = state.arrived.saturating_sub(1);
            if self.has_work {
                state.with_work = state.with_work.saturating_sub(1);
            }
        }
    }
}

impl LockstepGroup {
    fn new(size: usize) -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(SyncState {
                size,
                joined: 0,
                members: size,
                arrived: 0,
                with_work: 0,
                round: 0,
                outcome: Step::Park,
            }),
            completed: watch::Sender::new(0),
        })
    }

    async fn sync(&self, has_work: bool) -> Step {
        let mut completed = self.completed.subscribe();
        let round = {
            let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
            state.arrived += 1;
            if has_work {
                state.with_work += 1;
            }
            if state.arrived >= state.members {
                return self.complete(&mut state);
            }
            state.round
        };
        let mut guard = ArrivalGuard {
            group: self,
            round,
            has_work,
            armed: true,
        };
        while *completed.borrow_and_update() <= round {
            if completed.changed().await.is_err() {
                guard.armed = false;
                return Step::Park;
            }
        }
        guard.armed = false;
        self.state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .outcome
    }

    /// A rank set started at the same address gets a group of its own: never a place among leavers,
    /// never a share of a complete set.
    fn join(&self) -> bool {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if state.joined < state.size && state.members == state.size {
            state.joined += 1;
            true
        } else {
            false
        }
    }

    fn leave(&self) -> bool {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        state.members = state.members.saturating_sub(1);
        if state.members > 0 && state.arrived >= state.members {
            self.complete(&mut state);
        }
        state.members == 0 || state.size.saturating_sub(state.members) >= state.joined
    }

    fn complete(&self, state: &mut SyncState) -> Step {
        state.outcome = if state.with_work > 0 {
            Step::Run
        } else {
            Step::Park
        };
        state.round += 1;
        state.arrived = 0;
        state.with_work = 0;
        self.completed.send_replace(state.round);
        state.outcome
    }
}

struct Membership {
    group: Arc<LockstepGroup>,
    handshake_address: Option<String>,
}

impl Drop for Membership {
    fn drop(&mut self) {
        if self.group.leave() {
            if let Some(handshake_address) = &self.handshake_address {
                forget_lockstep_group(handshake_address, &self.group);
            }
        }
    }
}

static LOCKSTEP_GROUPS: OnceLock<Mutex<HashMap<String, Arc<LockstepGroup>>>> = OnceLock::new();

fn lockstep_groups() -> &'static Mutex<HashMap<String, Arc<LockstepGroup>>> {
    LOCKSTEP_GROUPS.get_or_init(|| Mutex::new(HashMap::new()))
}

fn lockstep_group(handshake_address: &str, size: usize) -> Arc<LockstepGroup> {
    let mut groups = lockstep_groups()
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    if let Some(group) = groups.get(handshake_address) {
        if group.join() {
            return group.clone();
        }
    }
    let group = LockstepGroup::new(size);
    group.join();
    groups.insert(handshake_address.to_string(), group.clone());
    group
}

fn forget_lockstep_group(handshake_address: &str, group: &Arc<LockstepGroup>) {
    let mut groups = lockstep_groups()
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    if groups
        .get(handshake_address)
        .is_some_and(|current| Arc::ptr_eq(current, group))
    {
        groups.remove(handshake_address);
    }
}

struct Lockstep {
    group: Arc<LockstepGroup>,
    _membership: Membership,
    wave: u64,
    unfinished: Arc<AtomicUsize>,
    start_wave_sent_for: Option<u64>,
}

impl Lockstep {
    fn maybe_start_wave(
        &mut self,
        engine_index: u32,
        parked_since_read: bool,
        has_work: bool,
    ) -> Option<EngineCoreOutputs> {
        if !parked_since_read || !has_work || self.start_wave_sent_for == Some(self.wave) {
            return None;
        }
        self.start_wave_sent_for = Some(self.wave);
        Some(start_wave(engine_index, self.wave))
    }
}

struct Unfinished(Arc<AtomicUsize>);

impl Unfinished {
    fn enter(count: &Arc<AtomicUsize>) -> Self {
        count.fetch_add(1, Ordering::SeqCst);
        Self(count.clone())
    }
}

impl Drop for Unfinished {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

#[cfg(test)]
static HANDOVER_GATES: OnceLock<Mutex<HashMap<u32, watch::Receiver<bool>>>> = OnceLock::new();

/// An add not yet handed over is not among the rank's unfinished requests, so a group with nothing
/// else to do parks with the add on its way; once the delayed add lands after a park, the rank
/// requests a new wave via `StartWave` if the group is still parked.
enum HandOver {
    Now(Unfinished),
    After {
        delay: Duration,
        unfinished: Arc<AtomicUsize>,
        on_land: Option<(mpsc::UnboundedSender<Control>, u64, u64)>,
        #[cfg(test)]
        gate: Option<watch::Receiver<bool>>,
    },
}

impl HandOver {
    fn new(
        delay: Duration,
        unfinished: &Arc<AtomicUsize>,
        on_land: Option<(mpsc::UnboundedSender<Control>, u64, u64)>,
    ) -> Self {
        if delay.is_zero() {
            Self::Now(Unfinished::enter(unfinished))
        } else {
            Self::After {
                delay,
                unfinished: unfinished.clone(),
                on_land,
                #[cfg(test)]
                gate: None,
            }
        }
    }

    #[cfg(test)]
    fn with_test_gate(mut self, engine_index: u32) -> Self {
        if let Self::After { gate, .. } = &mut self {
            *gate = HANDOVER_GATES.get().and_then(|map| {
                map.lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .get(&engine_index)
                    .cloned()
            });
        }
        self
    }

    async fn landed(self) -> Unfinished {
        match self {
            Self::Now(unfinished) => unfinished,
            Self::After {
                delay,
                unfinished,
                on_land,
                #[cfg(test)]
                gate,
            } => {
                tokio::time::sleep(delay).await;
                #[cfg(test)]
                if let Some(mut rx) = gate {
                    let _ = rx.wait_for(|open| *open).await;
                }
                let entered = Unfinished::enter(&unfinished);
                if let Some((control_tx, seq, read_parks)) = on_land {
                    let _ = control_tx.send(Control::WakeAfterPark { seq, read_parks });
                }
                entered
            }
        }
    }
}

#[derive(Clone)]
struct OpenRequests(Option<Arc<Mutex<Landings>>>);

type Landings = HashMap<String, Option<Instant>>;

impl OpenRequests {
    fn of(canned: bool) -> Self {
        Self(canned.then(Arc::default))
    }

    fn ids(&self) -> Option<MutexGuard<'_, Landings>> {
        let ids = self.0.as_ref()?;
        Some(ids.lock().unwrap_or_else(PoisonError::into_inner))
    }

    fn take_in(&self, request_id: &str, lands: Option<Instant>) {
        if let Some(mut ids) = self.ids() {
            ids.entry(request_id.to_string()).or_default();
        }
        if let Some(at) = lands {
            self.land(request_id, at);
        }
    }

    fn land(&self, request_id: &str, at: Instant) {
        if let Some(lands) = self.ids().as_mut().and_then(|ids| ids.get_mut(request_id)) {
            *lands = Some(lands.map_or(at, |known| known.min(at)));
        }
    }

    fn count(&self) -> usize {
        let now = Instant::now();
        let landed = |lands: &&Option<Instant>| lands.is_some_and(|at| at <= now);
        self.ids()
            .map_or(0, |ids| ids.values().filter(landed).count())
    }

    fn end(&self, finished: impl IntoIterator<Item = impl AsRef<str>>) {
        let mut finished = finished.into_iter().peekable();
        if finished.peek().is_none() {
            return;
        }
        if let Some(mut ids) = self.ids() {
            for request_id in finished {
                ids.remove(request_id.as_ref());
            }
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SubmitState {
    Waiting,
    Submitted,
    Aborted,
}

/// Orders a delayed engine submit (`HandOver::After`) against a racing frontend abort: the
/// `SubmitState` lock guards only the state transition and a non-blocking send, never an `.await`.
enum EngineHandOff {
    None,
    Submitted(Engine),
    Pending {
        engine: Engine,
        state: Arc<Mutex<SubmitState>>,
    },
}

impl EngineHandOff {
    fn pending(engine: Engine) -> (Self, Arc<Mutex<SubmitState>>) {
        let state = Arc::new(Mutex::new(SubmitState::Waiting));
        (
            Self::Pending {
                engine,
                state: state.clone(),
            },
            state,
        )
    }

    fn try_submit(state: &Mutex<SubmitState>, submit: impl FnOnce()) -> bool {
        let mut guard = state.lock().unwrap_or_else(PoisonError::into_inner);
        if *guard != SubmitState::Waiting {
            return false;
        }
        *guard = SubmitState::Submitted;
        submit();
        true
    }

    fn abort(&self, request_id: &str) {
        match self {
            Self::None => {}
            Self::Submitted(engine) => engine.abort(request_id.to_string()),
            Self::Pending { engine, state } => {
                let mut guard = state.lock().unwrap_or_else(PoisonError::into_inner);
                match *guard {
                    SubmitState::Waiting => *guard = SubmitState::Aborted,
                    SubmitState::Submitted => {
                        *guard = SubmitState::Aborted;
                        engine.abort(request_id.to_string());
                    }
                    SubmitState::Aborted => {}
                }
            }
        }
    }
}

struct Inflight {
    handle: AbortHandle,
    engine: EngineHandOff,
}

/// FIFO control lane to the writer: `serve_until` sends `Admit` before its sink exists (and
/// `Abort` before `Engine::abort`), and forwarders send `Land` before their first output on `out_rx`.
enum Control {
    Admit {
        seq: u64,
        request_id: String,
        lands: Option<Instant>,
    },
    Land {
        seq: u64,
        at: Instant,
    },
    WakeAfterPark {
        seq: u64,
        read_parks: u64,
    },
    Abort {
        request_id: String,
    },
}

enum PendingCount {
    Failed(Engine),
    Cut(Arc<AtomicU64>),
}

impl PendingCount {
    fn record(self) {
        match self {
            Self::Failed(engine) => engine.record_failure(),
            Self::Cut(counter) => {
                counter.fetch_add(1, Ordering::Relaxed);
            }
        }
    }
}

enum OutMsg {
    Direct(EngineCoreOutputs),
    Forwarded {
        seq: u64,
        message: EngineCoreOutputs,
        on_push: Option<PendingCount>,
    },
    EngineDead,
}

/// Issues sequence-tagged sinks only after enqueuing `Control::Admit`, so every admission precedes
/// every batch its sink can emit.
struct Admitter {
    next_seq: u64,
    control_tx: mpsc::UnboundedSender<Control>,
    out_tx: mpsc::UnboundedSender<OutMsg>,
}

impl Admitter {
    fn new(
        control_tx: mpsc::UnboundedSender<Control>,
        out_tx: mpsc::UnboundedSender<OutMsg>,
    ) -> Self {
        Self {
            next_seq: 1,
            control_tx,
            out_tx,
        }
    }

    fn admit(&mut self, request_id: &str, lands: Option<Instant>) -> ForwardSink {
        let seq = self.next_seq;
        self.next_seq += 1;
        let _ = self.control_tx.send(Control::Admit {
            seq,
            request_id: request_id.to_string(),
            lands,
        });
        ForwardSink {
            seq,
            tx: self.out_tx.clone(),
            control_tx: self.control_tx.clone(),
        }
    }

    fn abort(&self, request_id: String) {
        let _ = self.control_tx.send(Control::Abort { request_id });
    }

    fn send_direct(&self, message: EngineCoreOutputs) {
        let _ = self.out_tx.send(OutMsg::Direct(message));
    }

    fn direct_sender(&self) -> mpsc::UnboundedSender<OutMsg> {
        self.out_tx.clone()
    }

    fn send_engine_dead(&self) {
        let _ = self.out_tx.send(OutMsg::EngineDead);
    }
}

struct ForwardSink {
    seq: u64,
    tx: mpsc::UnboundedSender<OutMsg>,
    control_tx: mpsc::UnboundedSender<Control>,
}

impl ForwardSink {
    fn send(&self, message: EngineCoreOutputs) -> bool {
        self.send_counted(message, None)
    }

    fn send_counted(&self, message: EngineCoreOutputs, on_push: Option<PendingCount>) -> bool {
        self.tx
            .send(OutMsg::Forwarded {
                seq: self.seq,
                message,
                on_push,
            })
            .is_ok()
    }

    fn land_at(&self, at: Instant) {
        let _ = self.control_tx.send(Control::Land { seq: self.seq, at });
    }

    fn lander(&self) -> impl FnOnce() + Send + 'static {
        let (seq, control_tx) = (self.seq, self.control_tx.clone());
        move || {
            let _ = control_tx.send(Control::Land {
                seq,
                at: Instant::now(),
            });
        }
    }
}

#[derive(Default)]
struct LiveRequests {
    by_seq: HashMap<u64, String>,
    by_id: HashMap<String, Vec<u64>>,
}

impl LiveRequests {
    fn admit(&mut self, seq: u64, request_id: String) {
        self.by_seq.insert(seq, request_id.clone());
        self.by_id.entry(request_id).or_default().push(seq);
    }

    fn is_live(&self, seq: u64) -> bool {
        self.by_seq.contains_key(&seq)
    }

    fn id_of(&self, seq: u64) -> Option<&str> {
        self.by_seq.get(&seq).map(String::as_str)
    }

    fn finish_seq(&mut self, seq: u64) {
        if let Some(id) = self.by_seq.remove(&seq) {
            if let Some(seqs) = self.by_id.get_mut(&id) {
                seqs.retain(|&s| s != seq);
                if seqs.is_empty() {
                    self.by_id.remove(&id);
                }
            }
        }
    }

    fn abort(&mut self, request_id: &str) -> bool {
        let Some(seqs) = self.by_id.remove(request_id) else {
            return false;
        };
        for seq in seqs {
            self.by_seq.remove(&seq);
        }
        true
    }
}

/// The one place deciding what a forwarder may put on the socket: owns `control_rx` so every
/// `accept`, `take_step`, and `has_queued` call drains pending controls before acting.
struct OutputGate {
    control_rx: mpsc::UnboundedReceiver<Control>,
    controls_open: bool,
    live: LiveRequests,
    steps: Option<(StepQueue, Duration)>,
    open: OpenRequests,
    wake_after_park: HashMap<u64, u64>,
}

impl OutputGate {
    fn new(
        control_rx: mpsc::UnboundedReceiver<Control>,
        step: Option<Duration>,
        open: OpenRequests,
    ) -> Self {
        Self {
            control_rx,
            controls_open: true,
            live: LiveRequests::default(),
            steps: step.map(|period| (StepQueue::default(), period)),
            open,
            wake_after_park: HashMap::new(),
        }
    }

    fn take_wake_after_park(&mut self) -> Option<u64> {
        self.wake_after_park.drain().map(|(_, parks)| parks).min()
    }

    fn controls_open(&self) -> bool {
        self.controls_open
    }

    fn has_queued(&mut self) -> bool {
        self.drain();
        self.steps.as_ref().is_some_and(|(q, _)| !q.is_empty())
    }

    fn step_period(&self) -> Option<Duration> {
        self.steps.as_ref().map(|&(_, period)| period)
    }

    async fn recv_control(&mut self) {
        match self.control_rx.recv().await {
            Some(control) => self.apply(control),
            None => self.controls_open = false,
        }
    }

    fn apply(&mut self, control: Control) {
        match control {
            Control::Admit {
                seq,
                request_id,
                lands,
            } => {
                self.open.take_in(&request_id, lands);
                self.live.admit(seq, request_id);
            }
            Control::Land { seq, at } => {
                if let Some(id) = self.live.id_of(seq) {
                    self.open.land(id, at);
                }
            }
            Control::WakeAfterPark { seq, read_parks } => {
                if self.live.is_live(seq) {
                    self.wake_after_park.insert(seq, read_parks);
                }
            }
            Control::Abort { request_id } => {
                if self.live.abort(&request_id) {
                    self.wake_after_park
                        .retain(|&seq, _| self.live.is_live(seq));
                    if let Some((queue, _)) = self.steps.as_mut() {
                        queue.abort(&request_id);
                    }
                    self.open.end(std::iter::once(&request_id));
                }
            }
        }
    }

    fn drain(&mut self) {
        if !self.controls_open {
            return;
        }
        loop {
            match self.control_rx.try_recv() {
                Ok(control) => self.apply(control),
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => {
                    self.controls_open = false;
                    break;
                }
            }
        }
    }

    fn accept(
        &mut self,
        item: OutMsg,
        arm_step: Option<&mut Option<Instant>>,
    ) -> Option<(EngineCoreOutputs, Option<PendingCount>)> {
        self.drain();
        let (seq, message, on_push) = match item {
            OutMsg::Direct(message) => (None, message, None),
            OutMsg::Forwarded {
                seq,
                message,
                on_push,
            } => {
                if !self.live.is_live(seq) {
                    return None;
                }
                (Some(seq), message, on_push)
            }
            OutMsg::EngineDead => return None,
        };
        match (message, self.steps.as_mut()) {
            (EngineCoreOutputs::RequestBatch(batch), Some((queue, period))) => {
                queue.push_for(seq, batch, on_push);
                if let Some(next_at) = arm_step {
                    if next_at.is_none() {
                        *next_at = Some(Instant::now() + *period);
                    }
                }
                None
            }
            (message, _) => {
                if let Some(seq) = seq {
                    if is_terminal(&message) {
                        self.live.finish_seq(seq);
                    }
                }
                Some((message, on_push))
            }
        }
    }

    fn take_step(
        &mut self,
        going_out: &impl Fn(&mut EngineCoreOutputs),
    ) -> Option<(EngineCoreOutputs, Duration, Vec<PendingCount>)> {
        self.drain();
        let (queue, period) = self.steps.as_mut()?;
        let (mut step, finished_seqs, on_push) = queue.take_step()?;
        for seq in finished_seqs {
            self.live.finish_seq(seq);
            self.wake_after_park.remove(&seq);
        }
        going_out(&mut step);
        Some((step, *period, on_push))
    }
}

fn is_terminal(message: &EngineCoreOutputs) -> bool {
    let EngineCoreOutputs::RequestBatch(batch) = message else {
        return false;
    };
    batch
        .finished_requests
        .as_ref()
        .is_some_and(|ids| !ids.is_empty())
        || batch
            .outputs
            .iter()
            .any(|output| output.finish_reason.is_some())
}

fn include_finished_set(init: &HandshakeInitMessage) -> bool {
    let external_lb = init
        .parallel_config
        .get("data_parallel_external_lb")
        .and_then(OpaqueValue::as_bool)
        .unwrap_or(false);
    init.addresses.coordinator_output.is_some() && !external_lb
}

fn wave_start_is_for(engine_index: u32, exclude_engine_index: Option<u32>) -> bool {
    exclude_engine_index != Some(engine_index)
}

fn wave_complete(engine_index: u32, wave: u64) -> EngineCoreOutputs {
    EngineCoreOutputs::DpControl(DpControlOutput {
        engine_index,
        timestamp: 0.0,
        control: DpControlMessage::WaveComplete(wave),
    })
}

fn start_wave(engine_index: u32, wave: u64) -> EngineCoreOutputs {
    EngineCoreOutputs::DpControl(DpControlOutput {
        engine_index,
        timestamp: 0.0,
        control: DpControlMessage::StartWave(wave),
    })
}

async fn drain_out_rx(
    out_rx: &mut mpsc::UnboundedReceiver<OutMsg>,
    gate: &mut OutputGate,
    output: &mut MockEngineOutput,
    counts: &OutputCounts,
    going_out: &impl Fn(&mut EngineCoreOutputs),
    outputs_open: &mut bool,
    engine_dead: &mut bool,
) -> bool {
    loop {
        match out_rx.try_recv() {
            Ok(OutMsg::EngineDead) => {
                *engine_dead = true;
                return true;
            }
            Ok(item) => {
                if let Some((mut message, on_push)) = gate.accept(item, None) {
                    going_out(&mut message);
                    if !push_counted(output, counts, &message, on_push).await {
                        return false;
                    }
                }
            }
            Err(TryRecvError::Empty) => return true,
            Err(TryRecvError::Disconnected) => {
                *outputs_open = false;
                return true;
            }
        }
    }
}

#[expect(clippy::too_many_arguments, reason = "writer wake-check state")]
async fn maybe_wake_parked_lockstep(
    lockstep: &mut Option<Lockstep>,
    out_rx: &mut mpsc::UnboundedReceiver<OutMsg>,
    gate: &mut OutputGate,
    output: &mut MockEngineOutput,
    counts: &OutputCounts,
    going_out: &impl Fn(&mut EngineCoreOutputs),
    outputs_open: &mut bool,
    engine_dead: &mut bool,
    engine_index: u32,
    parked: bool,
) -> bool {
    let Some(group) = lockstep.as_mut() else {
        return true;
    };
    if !parked {
        return true;
    }
    gate.drain();
    let Some(read_parks) = gate.take_wake_after_park() else {
        return true;
    };
    // Same order as the step tick: a forwarder sends its terminal and only then lets the count go,
    // so zero means the terminal is already in a channel.
    let unfinished = group.unfinished.load(Ordering::SeqCst) > 0;
    if !drain_out_rx(
        out_rx,
        gate,
        output,
        counts,
        going_out,
        outputs_open,
        engine_dead,
    )
    .await
    {
        return false;
    }
    if *engine_dead {
        return true;
    }
    let has_work = unfinished || gate.has_queued();
    let Some(wake) = group.maybe_start_wave(engine_index, counts.waves().0 > read_parks, has_work)
    else {
        return true;
    };
    push(output, counts, &wake).await
}

fn msgpack_truthy(value: &OpaqueValue) -> bool {
    match value {
        OpaqueValue::Nil => false,
        OpaqueValue::Boolean(b) => *b,
        OpaqueValue::Integer(n) => n.as_i64() != Some(0) && n.as_u64() != Some(0),
        OpaqueValue::F32(f) => *f != 0.0,
        OpaqueValue::F64(f) => *f != 0.0,
        OpaqueValue::String(s) => !s.as_bytes().is_empty(),
        OpaqueValue::Binary(b) => !b.is_empty(),
        OpaqueValue::Array(a) => !a.is_empty(),
        OpaqueValue::Map(m) => !m.is_empty(),
        OpaqueValue::Ext(_, _) => true,
    }
}

fn parse_reset_prefix_cache_args(args: &[OpaqueValue]) -> Result<(bool, bool), String> {
    if args.len() > 2 {
        return Err(format!(
            "Call to reset_prefix_cache method failed: expected at most 2 arguments, got {}",
            args.len()
        ));
    }
    Ok((
        args.first().is_some_and(msgpack_truthy),
        args.get(1).is_some_and(msgpack_truthy),
    ))
}

fn utility_reply(
    engine_index: u32,
    call_id: i64,
    outcome: Result<OpaqueValue, String>,
) -> EngineCoreOutputs {
    EngineCoreOutputs::Utility(UtilityCallOutput {
        engine_index,
        timestamp: 0.0,
        output: UtilityOutput::from_outcome(call_id, outcome),
    })
}

struct StopOnDrop(watch::Sender<bool>);

impl Drop for StopOnDrop {
    fn drop(&mut self) {
        let _ = self.0.send(true);
    }
}

pub(crate) async fn close_kv(kv: Option<kv_zmq::Bound>) {
    if let Some((_, bound)) = kv {
        bound.close().await;
    }
}

fn opaque_field<'a>(
    entries: &'a [(OpaqueValue, OpaqueValue)],
    key: &str,
) -> Option<&'a OpaqueValue> {
    entries
        .iter()
        .find(|(name, _)| name.as_str() == Some(key))
        .map(|(_, value)| value)
}

fn raw_media_item(index: usize, item: &OpaqueValue) -> Result<BlockMedia, String> {
    let entries = item
        .as_map()
        .ok_or_else(|| format!("raw mm_features[{index}] must be a map"))?;
    let identifier = opaque_field(entries, "identifier")
        .and_then(OpaqueValue::as_str)
        .ok_or_else(|| format!("raw mm_features[{index}].identifier must be a string"))?
        .to_string();
    let position = opaque_field(entries, "mm_position")
        .and_then(OpaqueValue::as_map)
        .ok_or_else(|| format!("raw mm_features[{index}].mm_position must be a map"))?;
    let unsigned = |field: &str| {
        let value = opaque_field(position, field)
            .and_then(OpaqueValue::as_u64)
            .ok_or_else(|| {
                format!("raw mm_features[{index}].mm_position.{field} must be an unsigned integer")
            })?;
        usize::try_from(value)
            .map_err(|_| format!("raw mm_features[{index}].mm_position.{field} exceeds usize"))
    };
    Ok(BlockMedia {
        identifier,
        offset: unsigned("offset")?,
        length: unsigned("length")?,
    })
}

fn raw_media(features: &OpaqueValue) -> Result<Vec<BlockMedia>, String> {
    let items = features
        .as_array()
        .ok_or_else(|| "raw mm_features must be an array".to_string())?;
    items
        .iter()
        .enumerate()
        .map(|(index, item)| raw_media_item(index, item))
        .collect()
}

fn request_namespace(request: &EngineCoreRequest) -> Result<Option<Arc<RequestNamespace>>, String> {
    let lora = request.lora_request.as_ref();
    let media = match request.mm_features.as_ref() {
        Some(MmFeaturesPayload::Typed(features)) => features
            .iter()
            .map(|feature| BlockMedia {
                identifier: feature.identifier.clone(),
                offset: feature.mm_position.offset,
                length: feature.mm_position.length,
            })
            .collect(),
        Some(MmFeaturesPayload::Raw(features)) => raw_media(features)?,
        None => Vec::new(),
    };
    let namespace = RequestNamespace {
        lora: lora.map(|lora| AdapterNamespace {
            id: i64::try_from(lora.lora_int_id).ok(),
            name: lora.lora_name.clone(),
        }),
        media,
    };
    Ok((namespace != RequestNamespace::default()).then(|| Arc::new(namespace)))
}

/// Builds every rank future in a ZMQ cohort before any is spawned, sharing one private lockstep
/// group (never placed in the shared per-address registry) when `--zmq-lockstep` is enabled so no
/// early exit, stray future, or temporary cohort can strand or split a group.
#[must_use = "rank futures do nothing unless spawned or awaited"]
pub fn cohort_until<F, Fut>(
    cfg: &Arc<Config>,
    handshake_address: &str,
    mut make_shutdown: F,
) -> Vec<impl Future<Output = ()> + Send + 'static>
where
    F: FnMut() -> Fut,
    Fut: Future<Output = ()> + Send + 'static,
{
    let group_size = cfg.zmq_lockstep.then(|| usize::from(cfg.zmq_count));
    let cohort_group = group_size.map(LockstepGroup::new);
    (0..cfg.zmq_count)
        .map(|i| {
            let engine_index = cfg.zmq_start_index.saturating_add(u32::from(i));
            let member = cohort_group.as_ref().map(|group| {
                (
                    group.clone(),
                    Membership {
                        group: group.clone(),
                        handshake_address: None,
                    },
                )
            });
            run_rank_until_with_kv(
                Arc::clone(cfg),
                handshake_address.to_string(),
                engine_index,
                None,
                make_shutdown(),
                group_size,
                member,
            )
        })
        .collect()
}

pub fn serve(
    cfg: Arc<Config>,
    handshake_address: String,
    engine_index: u32,
) -> impl Future<Output = ()> + Send + 'static {
    serve_until(cfg, handshake_address, engine_index, pending())
}

pub fn serve_until(
    cfg: Arc<Config>,
    handshake_address: String,
    engine_index: u32,
    shutdown: impl Future<Output = ()> + Send + 'static,
) -> impl Future<Output = ()> + Send + 'static {
    serve_until_with_kv(cfg, handshake_address, engine_index, None, shutdown)
}

/// Serve one mock ZMQ EngineCore rank, optionally using a pre-bound KV-event publisher.
///
/// For a lockstep rank (`--zmq-lockstep`), takes its seat synchronously before returning the
/// future; dropping the future before writer handoff (including before its first poll) releases
/// the seat, and once connected the output writer holds the seat until it ends.
pub fn serve_until_with_kv(
    cfg: Arc<Config>,
    handshake_address: String,
    engine_index: u32,
    kv: Option<(kv_zmq::KvZmqConfig, kv_zmq::BoundPublisher)>,
    shutdown: impl Future<Output = ()> + Send + 'static,
) -> impl Future<Output = ()> + Send + 'static {
    let group_size = cfg.zmq_lockstep.then(|| usize::from(cfg.zmq_count));
    let lockstep_member = group_size.map(|size| {
        let group = lockstep_group(&handshake_address, size);
        let membership = Membership {
            group: group.clone(),
            handshake_address: Some(handshake_address.clone()),
        };
        (group, membership)
    });
    run_rank_until_with_kv(
        cfg,
        handshake_address,
        engine_index,
        kv,
        shutdown,
        group_size,
        lockstep_member,
    )
}

async fn run_rank_until_with_kv(
    cfg: Arc<Config>,
    handshake_address: String,
    engine_index: u32,
    kv: Option<(kv_zmq::KvZmqConfig, kv_zmq::BoundPublisher)>,
    shutdown: impl Future<Output = ()> + Send + 'static,
    group_size: Option<usize>,
    lockstep_member: Option<(Arc<LockstepGroup>, Membership)>,
) {
    if cfg.zmq_wire == ZmqWire::TokenSpeed {
        drop(lockstep_member);
        crate::zmq_tokenspeed::run_rank_until(cfg, handshake_address, engine_index, kv, shutdown)
            .await;
        return;
    }
    if cfg.zmq_wire == ZmqWire::Sglang {
        drop(lockstep_member);
        crate::zmq_sglang::run_rank_until(cfg, handshake_address, engine_index, kv, shutdown).await;
        return;
    }
    let Ok(rank_u16) = u16::try_from(engine_index) else {
        tracing::error!("zmq engine {engine_index}: engine_index exceeds u16::MAX");
        close_kv(kv).await;
        return;
    };
    if cfg.context_length == 0 {
        tracing::error!("zmq engine {engine_index}: --context-length must be at least 1");
        close_kv(kv).await;
        return;
    }
    let name = format!("zmq:{engine_index}");
    let params = cfg.engine_params_for(&name);
    if params.block_size == 0 {
        tracing::error!("zmq engine {engine_index}: --block-size must be at least 1");
        close_kv(kv).await;
        return;
    }
    if let Err(e) = script::ensure_loaded(&cfg) {
        tracing::error!("zmq engine {engine_index} cannot load script: {e}");
        close_kv(kv).await;
        return;
    }
    let kv_bound = match kv {
        Some((mut kv_cfg, bound)) => {
            let rank = i32::from(rank_u16);
            let compat = if !cfg.realistic {
                Err("pre-bound KV-event publisher requires --engine realistic".into())
            } else if let Some(r) = kv_cfg.dp_rank.filter(|&r| r != rank) {
                Err(format!("pre-bound dp_rank {r} != {engine_index}"))
            } else {
                kv_cfg.dp_rank = kv_cfg.dp_rank.or_else(|| cfg.zmq_kv_dp_rank(engine_index));
                kv_zmq::check_params(&params, kv_cfg.wire)
            };
            if let Err(e) = compat {
                tracing::error!("zmq engine {engine_index}: {e}");
                bound.close().await;
                return;
            }
            Some((kv_cfg, bound))
        }
        None => match kv_zmq::bind_checked(&params, cfg.try_kv_zmq_for_zmq(engine_index)).await {
            Ok(bound) => bound,
            Err(e) => return tracing::error!("zmq engine {engine_index}: {e}"),
        },
    };
    let _stated = stated_load::register(&name, 1);
    script::register(&name);
    let mut ready = default_ready_response();
    if let Some((kv_cfg, bound)) = &kv_bound {
        let local_hs = kv_zmq::is_loopback_handshake(&handshake_address);
        ready.kv_events_config = bound.handshake_config(kv_cfg, local_hs);
    }
    ready.data_parallel_rank = engine_index;
    ready.instance_id = format!("mock-zmq-{engine_index}");
    ready.max_model_len = u64::from(cfg.context_length);
    ready.max_num_seqs = u64::try_from(params.max_running).unwrap_or(u64::MAX);
    ready.block_size = u64::from(params.block_size);
    ready.max_num_batched_tokens = i64::from(params.max_batched_tokens);
    if params.kv_capacity_tokens > 0 {
        ready.num_gpu_blocks = params.capacity_blocks();
        ready.kv_cache_size_tokens = Some(params.kv_capacity_tokens);
    } else {
        ready.num_gpu_blocks = 0;
        ready.kv_cache_size_tokens = None;
    }
    // A lockstep group states its size in its HELLO (a frontend not told the count awaits the whole
    // group) and in the ready response (which makes the connector wake the group).
    if let Some(size) = group_size {
        ready.data_parallel_size = size as u64;
    }
    ready.request_types = vec![REQUEST_KIND_ADD.to_string(), "abort".to_string()];
    if let Some(role) = cfg.role {
        ready.disaggregation_mode = Some(role.as_str().to_string());
    }
    let bootstrap_port = u16::try_from(engine_index)
        .ok()
        .and_then(|index| cfg.grpc_count.checked_add(index))
        .and_then(|index| cfg.bootstrap_port_for(index));
    let bootstrap = match bind(&cfg.host, bootstrap_port).await {
        Ok(listener) => listener,
        Err(e) => {
            tracing::error!("zmq engine {engine_index}: {e}");
            close_kv(kv_bound).await;
            return;
        }
    };
    let _bootstrap_stop = bootstrap.map(|listener| {
        let (stop, stopped) = watch::channel(false);
        #[expect(
            clippy::disallowed_methods,
            reason = "the acceptor ends with the rank: the guard's drop stops it"
        )]
        tokio::spawn(accept_and_close(listener, stopped));
        StopOnDrop(stop)
    });
    if let Some(port) = bootstrap_port {
        ready.bootstrap_host = Some(cfg.host.clone());
        ready.bootstrap_port = Some(port);
    }

    let (die_tx, mut die_rx) = watch::channel(false);
    register_live_rank(&name, die_tx);
    let mut shutdown = pin!(shutdown);
    for round in 1..=DIAL_ROUNDS {
        let waited = tokio::select! {
            waited = wait_for_endpoint(&handshake_address) => waited,
            () = &mut shutdown => {
                tracing::info!(
                    "zmq engine {engine_index}: stopping before the frontend bound {handshake_address}"
                );
                close_kv(kv_bound).await;
                return;
            }
        };
        match waited {
            Ok(()) => break,
            Err(error) if round < DIAL_ROUNDS => tracing::warn!(
                "zmq engine {engine_index}: {error}; dialing {handshake_address} again (round {} of {DIAL_ROUNDS})",
                round + 1
            ),
            Err(error) => {
                tracing::error!("zmq engine {engine_index} handshake failed: {error}");
                close_kv(kv_bound).await;
                return;
            }
        }
    }

    let mock = tokio::select! {
        biased;
        () = &mut shutdown => {
            tracing::info!(
                "zmq engine {engine_index}: stopping during the handshake with {handshake_address}"
            );
            close_kv(kv_bound).await;
            return;
        }
        connected = async {
            hello_in_group(
                &handshake_address,
                EngineId::from_engine_index(engine_index),
                group_size,
            )
            .await?
            .ready(ready)
            .await
        } => match connected {
            Ok(mock) => mock,
            Err(error) => {
                tracing::error!("zmq engine {engine_index} handshake failed: {error}");
                close_kv(kv_bound).await;
                return;
            }
        },
    };
    tracing::info!("zmq mock engine {engine_index} connected to {handshake_address}");

    let include_finished = include_finished_set(&mock.init);
    let (mut input, output) = mock.split();
    let (writer_dead_tx, mut writer_dead_rx) = watch::channel(false);
    let engine = cfg
        .realistic
        .then(|| Engine::spawn_named(cfg.engine_for(&name), name.clone(), true));
    let clock = engine.as_ref().map_or_else(Instant::now, Engine::clock);
    let kv_guard = kv_zmq::KvPublisherGuard::spawn(
        engine.as_ref().zip(kv_bound).map(|(e, kv)| (e.clone(), kv)),
    );
    let mut retire = crate::engine::Retire(engine.clone());

    let (out_tx, mut out_rx) = mpsc::unbounded_channel::<OutMsg>();
    // Frontend admissions and aborts travel on one FIFO control lane to the writer so the writer
    // gates every forwarded batch and drops queued outputs without touching engine-decided aborts.
    let (control_tx, control_rx) = mpsc::unbounded_channel::<Control>();
    let mut admitter = Admitter::new(control_tx, out_tx);
    let (wake_tx, mut wakes) = mpsc::unbounded_channel::<u64>();
    let wake_tx = cfg.zmq_lockstep.then_some(wake_tx);
    let step = (cfg.zmq_step_ms > 0).then(|| Duration::from_millis(cfg.zmq_step_ms));
    let counts = register_output_counts(&name);
    let read_counts = counts.clone();
    let unfinished = Arc::new(AtomicUsize::new(0));
    let open = OpenRequests::of(engine.is_none());
    let going_out = {
        let (name, engine, open, disable_log_stats) = (
            name.clone(),
            engine.clone(),
            open.clone(),
            cfg.zmq_disable_log_stats,
        );
        move |message: &mut EngineCoreOutputs| {
            state_out(message, &name, engine.as_ref(), &open, clock);
            if disable_log_stats {
                strip_log_stats(message);
            }
        }
    };
    let add_delay = Duration::from_millis(cfg.zmq_add_delay_ms);
    let mut lockstep = lockstep_member.map(|(group, _membership)| Lockstep {
        _membership,
        group,
        wave: 0,
        unfinished: unfinished.clone(),
        start_wave_sent_for: None,
    });
    #[expect(
        clippy::disallowed_methods,
        reason = "the writer ends with the output and control channels; a drain awaits it"
    )]
    let writer = tokio::spawn(async move {
        let mut output = output;
        let mut gate = OutputGate::new(control_rx, step, open);
        let mut next_step_at: Option<Instant> = None;
        let mut outputs_open = true;
        let mut engine_dead = false;
        while !engine_dead && (outputs_open || gate.controls_open() || gate.has_queued()) {
            // Once the reader has closed its control channel (drain or closed input), no further
            // StartDpWave will arrive; arm the step for any queued output so sync finishes as
            // siblings arrive or leave.
            if let Some(group) = lockstep.as_ref() {
                if !gate.controls_open() && next_step_at.is_none() && gate.has_queued() {
                    if let Some(period) = gate.step_period() {
                        counts.woken(group.wave);
                        next_step_at = Some(Instant::now() + period);
                    }
                }
            }
            let due = async {
                match next_step_at {
                    Some(at) => tokio::time::sleep_until(at).await,
                    None => pending().await,
                }
            };
            tokio::select! {
                biased;
                () = due => {
                    let Some(period) = gate.step_period() else {
                        continue;
                    };
                    if let Some(group) = lockstep.as_mut() {
                        // The count of forwards in flight is read before the channels are drained:
                        // a forwarder sends its terminal and only then lets the count go, so zero
                        // means the terminal is already in a channel.
                        let unfinished = group.unfinished.load(Ordering::SeqCst) > 0;
                        if !drain_out_rx(
                            &mut out_rx,
                            &mut gate,
                            &mut output,
                            &counts,
                            &going_out,
                            &mut outputs_open,
                            &mut engine_dead,
                        )
                        .await
                        {
                            return;
                        }
                        if engine_dead {
                            break;
                        }
                        let has_work = unfinished || gate.has_queued();
                        let step = tokio::select! {
                            biased;
                            () = wait_dead(&mut writer_dead_rx) => {
                                engine_dead = true;
                                break;
                            }
                            step = group.group.sync(has_work) => step,
                        };
                        if step == Step::Park {
                            let drained = group.wave;
                            group.wave += 1;
                            counts.parked(group.wave);
                            let report = wave_complete(engine_index, drained);
                            if !push(&mut output, &counts, &report).await {
                                return;
                            }
                            next_step_at = None;
                            if !maybe_wake_parked_lockstep(
                                &mut lockstep,
                                &mut out_rx,
                                &mut gate,
                                &mut output,
                                &counts,
                                &going_out,
                                &mut outputs_open,
                                &mut engine_dead,
                                engine_index,
                                true,
                            )
                            .await
                            {
                                return;
                            }
                            continue;
                        }
                        if let Some((message, _, on_push)) = gate.take_step(&going_out) {
                            if !push_counted(&mut output, &counts, &message, on_push).await {
                                return;
                            }
                        }
                        next_step_at = Some(Instant::now() + period);
                        continue;
                    }
                    match gate.take_step(&going_out) {
                        Some((message, period, on_push)) => {
                            if !push_counted(&mut output, &counts, &message, on_push).await {
                                return;
                            }
                            next_step_at = Some(Instant::now() + period);
                        }
                        None => next_step_at = None,
                    }
                }
                Some(wave) = wakes.recv(), if lockstep.is_some() => {
                    if let (Some(group), Some(period)) = (lockstep.as_mut(), gate.step_period()) {
                        if wave >= group.wave {
                            group.wave = wave;
                            if next_step_at.is_none() {
                                counts.woken(wave);
                                next_step_at = Some(Instant::now() + period);
                            } else {
                                counts.set_wave(wave);
                            }
                        } else {
                            tracing::debug!(
                                "zmq engine {engine_index} drops the start of wave {wave}, below its own {}",
                                group.wave
                            );
                        }
                    }
                }
                () = gate.recv_control(), if gate.controls_open() => {
                    if !maybe_wake_parked_lockstep(
                        &mut lockstep,
                        &mut out_rx,
                        &mut gate,
                        &mut output,
                        &counts,
                        &going_out,
                        &mut outputs_open,
                        &mut engine_dead,
                        engine_index,
                        next_step_at.is_none(),
                    )
                    .await
                    {
                        return;
                    }
                }
                received = out_rx.recv(), if outputs_open => match received {
                    Some(OutMsg::EngineDead) => {
                        engine_dead = true;
                        break;
                    }
                    Some(item) => {
                        let arm_step = lockstep.is_none().then_some(&mut next_step_at);
                        if let Some((mut message, on_push)) = gate.accept(item, arm_step) {
                            going_out(&mut message);
                            if !push_counted(&mut output, &counts, &message, on_push).await {
                                return;
                            }
                        }
                        if !maybe_wake_parked_lockstep(
                            &mut lockstep,
                            &mut out_rx,
                            &mut gate,
                            &mut output,
                            &counts,
                            &going_out,
                            &mut outputs_open,
                            &mut engine_dead,
                            engine_index,
                            next_step_at.is_none(),
                        )
                        .await
                        {
                            return;
                        }
                    }
                    None => outputs_open = false,
                },
            }
        }
        if engine_dead {
            if let Err(error) = output
                .send_frames(vec![bytes::Bytes::from_static(ENGINE_CORE_DEAD_SENTINEL)])
                .await
            {
                tracing::warn!("zmq engine {engine_index} dead-frame send failed: {error}");
            }
        }
        // The rank leaves its group before the linger, so the group's next
        // sync does not wait a second for it.
        drop(lockstep);
        tokio::time::sleep(OUTPUT_LINGER).await;
        drop(output);
    });

    enum RankExit {
        Drained,
        InputClosed,
        EngineDead,
    }
    let mut stopped = false;
    let mut forwarders = JoinSet::new();
    let mut utilities = JoinSet::new();
    let mut inflight: HashMap<String, Inflight> = HashMap::new();
    let exit = loop {
        if *die_rx.borrow() {
            break RankExit::EngineDead;
        }
        let inbound = tokio::select! {
            () = wait_dead(&mut die_rx) => break RankExit::EngineDead,
            inbound = input.recv() => inbound,
            () = &mut shutdown, if !stopped => {
                tracing::info!(
                    "zmq engine {engine_index}: stopping, admitting no more requests; {} in flight",
                    forwarders.len()
                );
                stopped = true;
                continue;
            }
            // The guard keeps an empty set from yielding `None` before a stop.
            joined = forwarders.join_next(), if stopped || !forwarders.is_empty() => {
                match joined {
                    Some(Ok(())) => continue,
                    Some(Err(e)) if e.is_panic() => {
                        tracing::error!("zmq engine {engine_index} forwarder panicked: {e}");
                        continue;
                    }
                    Some(Err(_)) => continue,
                    None => break RankExit::Drained,
                }
            }
            joined = utilities.join_next(), if !utilities.is_empty() => {
                if let Some(Err(e)) = joined {
                    if e.is_panic() {
                        tracing::error!("zmq engine {engine_index} utility task panicked: {e}");
                    }
                }
                continue;
            }
        };
        if *die_rx.borrow() {
            break RankExit::EngineDead;
        }
        match inbound {
            Ok(EngineInbound::Add(request)) if stopped => {
                admitter.send_direct(terminal_batch(
                    engine_index,
                    request.request_id,
                    EngineCoreFinishReason::Abort,
                    true,
                ));
            }
            Ok(EngineInbound::Add(request)) => {
                inflight.retain(|_, entry| !entry.handle.is_finished());
                let request_id = request.request_id.clone();
                let namespace = match request_namespace(&request) {
                    Ok(namespace) => namespace,
                    Err(message) => {
                        let sink = admitter.admit(&request_id, None);
                        let _ = sink.send(terminal_batch_with_error(
                            engine_index,
                            request_id,
                            EngineCoreFinishReason::Error,
                            true,
                            wire_error(&ErrorCause {
                                code: "validation_error".to_string(),
                                message,
                                retryable: false,
                            }),
                        ));
                        continue;
                    }
                };
                let read_at = Instant::now();
                let is_prefill = cfg.role == Some(Role::Prefill);
                let prefill_on_engine = is_prefill && cfg.prefill_engine && engine.is_some();
                let prefill_short_circuit = is_prefill && !prefill_on_engine;
                let prefill_fault = if prefill_short_circuit {
                    match take_request_fault(engine.as_ref()) {
                        Some(armed) => Some(armed),
                        None => {
                            let sink = admitter.admit(&request_id, Some(read_at + add_delay));
                            let _ = sink.send(terminal_batch(
                                engine_index,
                                request_id,
                                EngineCoreFinishReason::Stop,
                                include_finished,
                            ));
                            continue;
                        }
                    }
                } else {
                    None
                };
                let prompt = request.prompt_token_ids.clone().unwrap_or_default();
                let mut max_new = if prefill_on_engine {
                    0
                } else {
                    request
                        .sampling_params
                        .as_ref()
                        .map(|params| params.max_tokens)
                        .filter(|&max| max > 0)
                        .unwrap_or(cfg.output_tokens)
                };

                let in_flight = InFlight::enter();
                let lands = add_delay.is_zero().then_some(read_at);
                let sink = admitter.admit(&request_id, lands);
                let on_land = cfg
                    .zmq_lockstep
                    .then(|| (admitter.control_tx.clone(), sink.seq, read_counts.waves().0));
                let hand_over = HandOver::new(add_delay, &unfinished, on_land);
                #[cfg(test)]
                let hand_over = hand_over.with_test_gate(engine_index);
                let land = sink.lander();
                let scripted = if is_prefill {
                    None
                } else {
                    match script::take_ids(&cfg, &name, &prompt) {
                        Ok(scripted) => scripted,
                        Err(_) => {
                            sink.land_at(read_at + add_delay);
                            let _ = sink.send(terminal_batch(
                                engine_index,
                                request_id,
                                EngineCoreFinishReason::Error,
                                true,
                            ));
                            continue;
                        }
                    }
                };
                if let Some(answer) = scripted {
                    let answer = answer.cut_to(
                        request
                            .sampling_params
                            .as_ref()
                            .map(|params| params.max_tokens)
                            .filter(|&max| max > 0),
                    );
                    let top_logprobs = request
                        .sampling_params
                        .as_ref()
                        .and_then(|params| params.logprobs)
                        .map(|n| usize::try_from(n).unwrap_or(usize::MAX));
                    let scripted = scripted_request(
                        request_id.clone(),
                        engine_index,
                        prompt.len(),
                        answer,
                        top_logprobs,
                        sink,
                        engine.clone(),
                        include_finished,
                        in_flight,
                    );
                    let forwarder = forwarders.spawn(async move {
                        let _unfinished = hand_over.landed().await;
                        land();
                        scripted.await;
                    });
                    inflight.insert(
                        request_id,
                        Inflight {
                            handle: forwarder,
                            engine: EngineHandOff::None,
                        },
                    );
                    continue;
                }
                let mut stall = Duration::ZERO;
                let mut cut = None;
                let fault = prefill_fault.or_else(|| take_request_fault(engine.as_ref()));
                if let Some((fault_engine, fault)) = fault {
                    let wire_err = fault.error.as_ref().and_then(wire_error);
                    if let Some((finish, include_set, count)) = pre_engine_terminal(
                        &fault,
                        is_prefill,
                        prefill_short_circuit,
                        include_finished,
                    ) {
                        let on_push = count.into_pending(fault_engine);
                        if matches!(hand_over, HandOver::Now(_)) && fault.stall.is_zero() {
                            let _ = sink.send_counted(
                                terminal_batch_with_error(
                                    engine_index,
                                    request_id,
                                    finish,
                                    include_set,
                                    wire_err,
                                ),
                                on_push,
                            );
                            continue;
                        }
                        let hold = fault.stall;
                        let fail_id = request_id.clone();
                        let forwarder = forwarders.spawn(async move {
                            let _in_flight = in_flight;
                            let _unfinished = hand_over.landed().await;
                            if !hold.is_zero() {
                                tokio::time::sleep(hold).await;
                            }
                            let _ = sink.send_counted(
                                terminal_batch_with_error(
                                    engine_index,
                                    fail_id,
                                    finish,
                                    include_set,
                                    wire_err,
                                ),
                                on_push,
                            );
                        });
                        inflight.insert(
                            request_id,
                            Inflight {
                                handle: forwarder,
                                engine: EngineHandOff::None,
                            },
                        );
                        continue;
                    }
                    stall = fault.stall;
                    if let Some(after) = fault.after_tokens {
                        max_new = max_new.min(after.saturating_add(1));
                        cut = Some(CutFault {
                            after,
                            counter: fault_engine.cut_counter(),
                            error: wire_err,
                        });
                    }
                }
                let (gen_tx, gen_rx) = mpsc::unbounded_channel::<GenEvent>();
                let cache_salt = request.cache_salt;
                let start = {
                    let (engine, request_id) = (engine.clone(), request_id.clone());
                    let (gen_delay, prefix) = (cfg.gen_delay, cfg.engine.output_prefix.clone());
                    move || match &engine {
                        Some(engine) => engine.submit_partitioned(
                            NewRequest {
                                request_id,
                                prompt_token_ids: prompt,
                                max_new,
                                choice: 0,
                                events: gen_tx,
                            },
                            cache_salt,
                            namespace,
                        ),
                        None => {
                            #[expect(
                                clippy::disallowed_methods,
                                reason = "canned producer self-terminates after Done"
                            )]
                            let _canned =
                                tokio::spawn(canned_generate(gen_tx, max_new, gen_delay, prefix));
                        }
                    }
                };
                let forward = forward_request(
                    request_id.clone(),
                    engine_index,
                    gen_rx,
                    sink,
                    engine.clone(),
                    prefill_on_engine,
                    include_finished,
                    cut,
                    in_flight,
                );
                let (forwarder, hand_off) = match hand_over {
                    HandOver::Now(unfinished) if stall.is_zero() => {
                        start();
                        let handle = forwarders.spawn(async move {
                            let _unfinished = unfinished;
                            forward.await;
                        });
                        let hand_off = engine
                            .clone()
                            .map_or(EngineHandOff::None, EngineHandOff::Submitted);
                        (handle, hand_off)
                    }
                    late => {
                        let (hand_off, submit_state) = match engine.clone() {
                            Some(engine) => {
                                let (hand_off, state) = EngineHandOff::pending(engine);
                                (hand_off, Some(state))
                            }
                            None => (EngineHandOff::None, None),
                        };
                        let handle = forwarders.spawn(async move {
                            let _unfinished = late.landed().await;
                            if !stall.is_zero() {
                                tokio::time::sleep(stall).await;
                            }
                            let submitted = match submit_state {
                                Some(state) => EngineHandOff::try_submit(&state, start),
                                None => {
                                    start();
                                    true
                                }
                            };
                            if !submitted {
                                return;
                            }
                            land();
                            forward.await;
                        });
                        (handle, hand_off)
                    }
                };
                inflight.insert(
                    request_id,
                    Inflight {
                        handle: forwarder,
                        engine: hand_off,
                    },
                );
            }
            Ok(EngineInbound::Abort(request_ids)) => {
                for request_id in request_ids {
                    // Close the writer's gate first so nothing Engine::abort emits can slip past.
                    admitter.abort(request_id.clone());
                    if let Some(entry) = inflight.remove(&request_id) {
                        entry.handle.abort();
                        entry.engine.abort(&request_id);
                    }
                }
            }
            Ok(EngineInbound::StartDpWave {
                wave,
                exclude_engine_index,
            }) => match &wake_tx {
                Some(wake_tx) if wave_start_is_for(engine_index, exclude_engine_index) => {
                    let _ = wake_tx.send(wave);
                }
                Some(_) => {}
                None => tracing::debug!("zmq engine {engine_index} ignoring start of wave {wave}"),
            },
            Ok(EngineInbound::Utility(call)) => {
                let immediate = if call.method == "reset_prefix_cache" {
                    match parse_reset_prefix_cache_args(&call.args) {
                        Ok((reset_running, _)) => match &engine {
                            Some(engine) => {
                                let applied = engine.send_reset_prefix_cache(reset_running);
                                let out_tx = admitter.direct_sender();
                                utilities.spawn(async move {
                                    let outcome = applied
                                        .await
                                        .map(OpaqueValue::from)
                                        .map_err(|_| {
                                            "Call to reset_prefix_cache method failed: engine stopped"
                                                .to_string()
                                        });
                                    let _ = out_tx.send(OutMsg::Direct(utility_reply(
                                        engine_index,
                                        call.call_id,
                                        outcome,
                                    )));
                                });
                                None
                            }
                            None => Some(Ok(OpaqueValue::from(true))),
                        },
                        Err(message) => Some(Err(message)),
                    }
                } else {
                    Some(Err(format!(
                        "Call to {} method failed: the mock engine has no such method",
                        call.method
                    )))
                };
                if let Some(outcome) = immediate {
                    admitter.send_direct(utility_reply(engine_index, call.call_id, outcome));
                }
            }
            // A handshake timeout is the mock module's read bound, not a disconnect; an idle rank
            // must keep waiting, because the process ends when its last rank does.
            Err(Error::HandshakeTimeout { .. }) => {}
            Err(error) => {
                tracing::info!("zmq engine {engine_index} input closed: {error}");
                break RankExit::InputClosed;
            }
        }
    };
    // On a multi-thread runtime a hook can land between any non-dead loop break and retire.
    let exit = if retire_live_rank(&name, die_rx) {
        RankExit::EngineDead
    } else {
        exit
    };
    if let Some(engine) = &engine {
        engine.retire_from_oracle();
    }
    match exit {
        RankExit::Drained => {
            // Keep the input alive until the writer's linger finishes: dropping it early makes the
            // frontend fail even queued final outputs.
            drop(admitter);
            if let Err(e) = writer.await {
                tracing::error!("zmq engine {engine_index} output writer panicked: {e}");
            }
        }
        RankExit::EngineDead => {
            tracing::info!(
                "zmq engine {engine_index}: engine-dead hook fired; aborting {} in flight and sending ENGINE_CORE_DEAD",
                forwarders.len()
            );
            // Stop and join forwarders before aborting on the engine so none can forward the
            // abort's `Done` as an `Abort` output ahead of the dead frame.
            forwarders.abort_all();
            while forwarders.join_next().await.is_some() {}
            for (request_id, entry) in inflight.drain() {
                entry.engine.abort(&request_id);
            }
            // Already retired above and in-flight work was aborted; keep the pause state.
            retire.0 = None;
            admitter.send_engine_dead();
            let _ = writer_dead_tx.send(true);
            drop(admitter);
            if let Err(e) = writer.await {
                tracing::error!("zmq engine {engine_index} output writer panicked: {e}");
            }
        }
        RankExit::InputClosed => {
            forwarders.detach_all();
        }
    }
    drop(retire);
    kv_guard.stop().await;
}

#[derive(Clone, Copy)]
enum FaultCount {
    None,
    Failed,
    Cut,
}

impl FaultCount {
    fn into_pending(self, engine: &Engine) -> Option<PendingCount> {
        match self {
            Self::None => None,
            Self::Failed => Some(PendingCount::Failed(engine.clone())),
            Self::Cut => Some(PendingCount::Cut(engine.cut_counter())),
        }
    }
}

struct CutFault {
    after: u32,
    counter: Arc<AtomicU64>,
    error: Option<Box<RequestError>>,
}

fn wire_error(cause: &ErrorCause) -> Option<Box<RequestError>> {
    serde_json::from_value(serde_json::json!({
        "code": cause.code,
        "message": cause.message,
        "retryable": cause.retryable,
    }))
    .ok()
    .map(Box::new)
}

fn take_request_fault(engine: Option<&Engine>) -> Option<(&Engine, Injected)> {
    let engine = engine?;
    Some((engine, engine.inject()?))
}

fn pre_engine_terminal(
    fault: &Injected,
    is_prefill: bool,
    prefill_short_circuit: bool,
    include_finished: bool,
) -> Option<(EngineCoreFinishReason, bool, FaultCount)> {
    if !fault.finish_error && fault.status != 0 && (is_prefill || fault.after_tokens.is_none()) {
        let count = if fault.after_tokens.is_some() {
            FaultCount::Cut
        } else {
            FaultCount::Failed
        };
        return Some((EngineCoreFinishReason::Error, true, count));
    }
    if prefill_short_circuit {
        return Some(if fault.finish_error {
            (
                EngineCoreFinishReason::Error,
                include_finished,
                FaultCount::Cut,
            )
        } else {
            (
                EngineCoreFinishReason::Stop,
                include_finished,
                FaultCount::None,
            )
        });
    }
    None
}

#[expect(
    clippy::too_many_arguments,
    reason = "one request's wire facts, handed to its forwarder task"
)]
async fn forward_request(
    request_id: String,
    engine_index: u32,
    mut gen_rx: mpsc::UnboundedReceiver<GenEvent>,
    out: ForwardSink,
    engine: Option<Engine>,
    prefill_only: bool,
    include_finished: bool,
    cut: Option<CutFault>,
    _in_flight: InFlight,
) {
    let mut prefill_reported = engine.is_none();
    let mut emitted = 0u32;
    let mut cut_triggered = false;
    let mut cut_scheduling = Vec::new();
    let clock = engine.as_ref().map(Engine::clock);
    while let Some(event) = gen_rx.recv().await {
        let load = engine
            .as_ref()
            .filter(|engine| !engine.load_muted())
            .map(|engine| to_scheduler_stats(&engine.load(), 0));
        match event {
            GenEvent::Token {
                token_id,
                prompt_tokens,
                cached_tokens,
                scheduling,
            } => {
                if let Some(cut_fault) = &cut {
                    if emitted >= cut_fault.after {
                        cut_triggered = true;
                        cut_scheduling.extend(scheduling);
                        continue;
                    }
                }
                let prefill =
                    (!prefill_reported).then(|| prefill_stats(prompt_tokens, cached_tokens));
                prefill_reported = true;
                let events = clock.and_then(|clock| wire_events(scheduling, clock));
                let batch = token_batch(
                    engine_index,
                    request_id.clone(),
                    vec![token_id],
                    None,
                    false,
                    load,
                    prefill,
                    events,
                    None,
                );
                if !out.send(batch) {
                    return;
                }
                emitted = emitted.saturating_add(1);
            }
            GenEvent::Done {
                finish_reason,
                prompt_tokens,
                cached_tokens,
                scheduling,
                ..
            } => {
                let mut finish = if cut_triggered {
                    EngineCoreFinishReason::Error
                } else {
                    map_finish(finish_reason)
                };
                let mut cut_applied = cut_triggered;
                if prefill_only {
                    if finish != EngineCoreFinishReason::Abort && cut.is_some() {
                        cut_applied = true;
                        finish = EngineCoreFinishReason::Error;
                    }
                    if finish == EngineCoreFinishReason::Length {
                        finish = EngineCoreFinishReason::Stop;
                    }
                }
                let (on_push, error) = match cut {
                    Some(cut_fault) => (
                        cut_applied.then_some(PendingCount::Cut(cut_fault.counter)),
                        cut_fault.error,
                    ),
                    None => (None, None),
                };
                let include_set = include_finished || finish == EngineCoreFinishReason::Abort;
                let prefill = (!prefill_reported && prefill_completed(finish))
                    .then(|| prefill_stats(prompt_tokens, cached_tokens));
                let scheduling = if cut_scheduling.is_empty() {
                    scheduling
                } else {
                    cut_scheduling.extend(scheduling);
                    cut_scheduling
                };
                let events = clock.and_then(|clock| wire_events(scheduling, clock));
                let batch = token_batch(
                    engine_index,
                    request_id,
                    Vec::new(),
                    Some(finish),
                    include_set,
                    load,
                    prefill,
                    events,
                    error,
                );
                let _ = out.send_counted(batch, on_push);
                return;
            }
        }
    }
}

fn prefill_completed(finish: EngineCoreFinishReason) -> bool {
    !matches!(
        finish,
        EngineCoreFinishReason::Abort | EngineCoreFinishReason::Error
    )
}

fn prefill_stats(prompt_tokens: u32, cached_tokens: u32) -> PrefillStats {
    PrefillStats {
        num_prompt_tokens: prompt_tokens,
        num_computed_tokens: prompt_tokens.saturating_sub(cached_tokens),
        num_cached_tokens: cached_tokens,
        ..Default::default()
    }
}

fn scripted_prefill_stats(answer: &Answer, prompt_len: usize) -> Option<PrefillStats> {
    let report =
        !answer.output_ids.is_empty() || prefill_completed(map_finish(&answer.finish_reason));
    report.then(|| prefill_stats(answer.prompt_tokens(prompt_len), answer.cached_tokens))
}

#[expect(
    clippy::too_many_arguments,
    reason = "one request's wire facts, handed to its forwarder task"
)]
async fn scripted_request(
    request_id: String,
    engine_index: u32,
    prompt_len: usize,
    answer: Answer,
    top_logprobs: Option<usize>,
    out: ForwardSink,
    engine: Option<Engine>,
    include_finished: bool,
    _in_flight: InFlight,
) {
    let mut frames = answer.token_frames();
    if frames.is_empty() {
        frames.push(script::Frame {
            ids: Vec::new(),
            pieces: Vec::new(),
            logprobs: Vec::new(),
            last: true,
        });
    }
    let mut prefill = scripted_prefill_stats(&answer, prompt_len);
    if !answer.stall.is_zero() {
        tokio::time::sleep(answer.stall).await;
    }
    let mut top = script::TopTable::new(top_logprobs.map_or(0, |n| n.max(1)));
    for (n, frame) in frames.into_iter().enumerate() {
        if n > 0 && !answer.delay.is_zero() {
            tokio::time::sleep(answer.delay).await;
        }
        let load = engine
            .as_ref()
            .filter(|engine| !engine.load_muted())
            .map(|engine| to_scheduler_stats(&engine.load(), 0));
        let new_logprobs = top_logprobs
            .filter(|_| !frame.ids.is_empty() && frame.logprobs.len() == frame.ids.len())
            .map(|n| Logprobs {
                positions: answer
                    .top_logprobs_in(&mut top, &frame.ids, &frame.logprobs)
                    .into_iter()
                    .map(|position| PositionLogprobs {
                        entries: wire_columns(&position, n),
                    })
                    .collect(),
            });
        let (finish_reason, stop_reason, error) = if frame.last {
            let finish = map_finish(&answer.finish_reason);
            (
                Some(finish),
                answer.matched_stop.as_ref().map(|stop| match stop {
                    MatchedStop::Token(id) => StopReason::TokenId(*id),
                    MatchedStop::Text(text) => StopReason::Text(text.clone()),
                }),
                (finish == EngineCoreFinishReason::Error)
                    .then(|| answer.error.as_ref().and_then(wire_error))
                    .flatten(),
            )
        } else {
            (None, None, None)
        };
        let states_set = frame.last
            && (include_finished || finish_reason == Some(EngineCoreFinishReason::Abort));
        let batch = EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
            engine_index,
            outputs: vec![EngineCoreOutput {
                request_id: request_id.clone().into(),
                new_token_ids: frame.ids,
                new_logprobs,
                finish_reason,
                stop_reason,
                prefill_stats: prefill.take(),
                error,
                ..Default::default()
            }],
            scheduler_stats: load,
            finished_requests: states_set.then(|| BTreeSet::from([request_id.clone()])),
            ..Default::default()
        });
        if !out.send(batch) {
            return;
        }
    }
}

fn wire_columns(position: &script::TopAlternatives, n: usize) -> Vec<TokenLogprob> {
    let candidates = position
        .ids
        .iter()
        .copied()
        .zip(position.values.iter().copied());
    let own = candidates
        .clone()
        .next()
        .map(|(token_id, logprob)| TokenLogprob {
            token_id,
            logprob,
            rank: 1,
        });
    let ranked = candidates
        .take(n)
        .enumerate()
        .map(|(index, (token_id, logprob))| TokenLogprob {
            token_id,
            logprob,
            rank: u32::try_from(index + 1).unwrap_or(u32::MAX),
        });
    own.into_iter().chain(ranked).collect()
}

async fn canned_generate(
    gen_tx: mpsc::UnboundedSender<GenEvent>,
    output_tokens: u32,
    gen_delay: Duration,
    output_prefix: Vec<u32>,
) {
    for i in 0..output_tokens {
        if !gen_delay.is_zero() {
            tokio::time::sleep(gen_delay).await;
        }
        let event = GenEvent::Token {
            token_id: output_prefix.get(i as usize).copied().unwrap_or(100 + i),
            prompt_tokens: 1,
            cached_tokens: 0,
            scheduling: Vec::new(),
        };
        if gen_tx.send(event).is_err() {
            return;
        }
    }
    let _ = gen_tx.send(GenEvent::Done {
        finish_reason: "stop",
        prompt_tokens: 1,
        completion_tokens: output_tokens,
        cached_tokens: 0,
        scheduling: Vec::new(),
    });
}

#[expect(clippy::too_many_arguments, reason = "one request's wire batch fields")]
fn token_batch(
    engine_index: u32,
    request_id: String,
    new_token_ids: Vec<u32>,
    finish_reason: Option<EngineCoreFinishReason>,
    include_finished: bool,
    scheduler_stats: Option<SchedulerStats>,
    prefill_stats: Option<PrefillStats>,
    events: Option<Vec<EngineCoreEvent>>,
    error: Option<Box<RequestError>>,
) -> EngineCoreOutputs {
    let finished_requests = finish_reason
        .filter(|_| include_finished)
        .map(|_| BTreeSet::from([request_id.clone()]));
    let error = error.filter(|_| finish_reason == Some(EngineCoreFinishReason::Error));
    EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
        engine_index,
        outputs: vec![EngineCoreOutput {
            request_id: request_id.into(),
            new_token_ids,
            finish_reason,
            events,
            prefill_stats,
            error,
            ..Default::default()
        }],
        scheduler_stats,
        finished_requests,
        ..Default::default()
    })
}

fn strip_log_stats(message: &mut EngineCoreOutputs) {
    let EngineCoreOutputs::RequestBatch(batch) = message else {
        return;
    };
    batch.scheduler_stats = None;
    for output in &mut batch.outputs {
        output.events = None;
    }
}

async fn push(
    output: &mut MockEngineOutput,
    counts: &OutputCounts,
    message: &EngineCoreOutputs,
) -> bool {
    if let Err(error) = output.send_outputs(message).await {
        tracing::warn!("zmq engine output send failed: {error}");
        return false;
    }
    counts.pushed(message);
    true
}

async fn push_counted(
    output: &mut MockEngineOutput,
    counts: &OutputCounts,
    message: &EngineCoreOutputs,
    on_push: impl IntoIterator<Item = PendingCount>,
) -> bool {
    if !push(output, counts, message).await {
        return false;
    }
    for count in on_push {
        count.record();
    }
    true
}

struct Pending {
    seq: Option<u64>,
    output: Option<EngineCoreOutput>,
    terminal: bool,
    report_finished: bool,
    on_push: Option<PendingCount>,
}

#[derive(Default)]
struct StepQueue {
    waiting: HashMap<String, VecDeque<Pending>>,
    order: Vec<String>,
    header: RequestBatchOutputs,
}

impl StepQueue {
    #[cfg(test)]
    fn push(&mut self, batch: RequestBatchOutputs) {
        self.push_for(None, batch, None);
    }

    fn push_for(
        &mut self,
        seq: Option<u64>,
        batch: RequestBatchOutputs,
        mut on_push: Option<PendingCount>,
    ) {
        let finished = batch.finished_requests.unwrap_or_default();
        let mut named = BTreeSet::new();
        for output in batch.outputs {
            let report_finished = finished.contains(output.request_id.as_str());
            let terminal = report_finished || output.finish_reason.is_some();
            named.insert(String::from(&output.request_id));
            self.queue_of(String::from(&output.request_id))
                .push_back(Pending {
                    seq,
                    output: Some(output),
                    terminal,
                    report_finished,
                    on_push: on_push.take(),
                });
        }
        for request_id in finished.into_iter().filter(|id| !named.contains(id)) {
            self.queue_of(request_id).push_back(Pending {
                seq,
                output: None,
                terminal: true,
                report_finished: true,
                on_push: on_push.take(),
            });
        }
        self.header.engine_index = batch.engine_index;
        if batch.scheduler_stats.is_some() {
            self.header.scheduler_stats = batch.scheduler_stats;
        }
        if batch.kv_transfer.is_some() {
            self.header.kv_transfer = batch.kv_transfer;
        }
    }

    fn is_empty(&self) -> bool {
        self.order.is_empty()
    }

    fn abort(&mut self, request_id: &str) {
        if self.waiting.remove(request_id).is_some() {
            self.order.retain(|id| id != request_id);
            if self.order.is_empty() {
                self.header = RequestBatchOutputs {
                    engine_index: self.header.engine_index,
                    ..Default::default()
                };
            }
        }
    }

    fn queue_of(&mut self, request_id: String) -> &mut VecDeque<Pending> {
        if !self.waiting.contains_key(&request_id) {
            self.order.push(request_id.clone());
        }
        self.waiting.entry(request_id).or_default()
    }

    #[cfg(test)]
    fn next_step(&mut self) -> Option<EngineCoreOutputs> {
        self.take_step().map(|(step, _, _)| step)
    }

    fn take_step(&mut self) -> Option<(EngineCoreOutputs, Vec<u64>, Vec<PendingCount>)> {
        if self.order.is_empty() {
            return None;
        }
        let mut outputs = Vec::with_capacity(self.order.len());
        let mut finished = BTreeSet::new();
        let mut finished_seqs = Vec::new();
        let mut on_push = Vec::new();
        for request_id in &self.order {
            let Some(pending) = self
                .waiting
                .get_mut(request_id)
                .and_then(VecDeque::pop_front)
            else {
                continue;
            };
            if let Some(output) = pending.output {
                outputs.push(output);
            }
            if pending.report_finished {
                finished.insert(request_id.clone());
            }
            if pending.terminal {
                if let Some(seq) = pending.seq {
                    finished_seqs.push(seq);
                }
            }
            if let Some(count) = pending.on_push {
                on_push.push(count);
            }
        }
        let waiting = &mut self.waiting;
        self.order.retain(|request_id| {
            if waiting
                .get(request_id)
                .is_some_and(|queue| !queue.is_empty())
            {
                true
            } else {
                waiting.remove(request_id);
                false
            }
        });
        let header = std::mem::take(&mut self.header);
        self.header.engine_index = header.engine_index;
        Some((
            EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
                outputs,
                finished_requests: (!finished.is_empty()).then_some(finished),
                ..header
            }),
            finished_seqs,
            on_push,
        ))
    }
}

fn terminal_batch(
    engine_index: u32,
    request_id: String,
    finish_reason: EngineCoreFinishReason,
    include_finished: bool,
) -> EngineCoreOutputs {
    terminal_batch_with_error(
        engine_index,
        request_id,
        finish_reason,
        include_finished,
        None,
    )
}

fn terminal_batch_with_error(
    engine_index: u32,
    request_id: String,
    finish_reason: EngineCoreFinishReason,
    include_finished: bool,
    error: Option<Box<RequestError>>,
) -> EngineCoreOutputs {
    token_batch(
        engine_index,
        request_id,
        Vec::new(),
        Some(finish_reason),
        include_finished,
        None,
        None,
        None,
        error,
    )
}

fn to_scheduler_stats(snapshot: &LoadSnapshot, skipped_waiting: u64) -> SchedulerStats {
    SchedulerStats {
        num_running_reqs: snapshot.num_running_reqs.max(0) as u64,
        num_waiting_reqs: snapshot.num_waiting_reqs.max(0) as u64,
        num_skipped_waiting_reqs: skipped_waiting,
        kv_cache_usage: snapshot.token_usage,
    }
}

fn since(clock: Instant, at: Instant) -> f64 {
    at.saturating_duration_since(clock).as_secs_f64()
}

fn wire_events(events: Vec<SchedEvent>, clock: Instant) -> Option<Vec<EngineCoreEvent>> {
    (!events.is_empty()).then(|| {
        events
            .into_iter()
            .map(|event| EngineCoreEvent {
                r#type: match event.kind {
                    SchedKind::Queued => EngineCoreEventType::Queued,
                    SchedKind::Scheduled => EngineCoreEventType::Scheduled,
                    SchedKind::Preempted => EngineCoreEventType::Preempted,
                },
                timestamp: since(clock, event.at),
            })
            .collect()
    })
}

fn state_out(
    message: &mut EngineCoreOutputs,
    name: &str,
    engine: Option<&Engine>,
    open: &OpenRequests,
    clock: Instant,
) {
    let EngineCoreOutputs::RequestBatch(batch) = message else {
        return;
    };
    batch.timestamp = since(clock, Instant::now());
    if let Some(stated) = stated_stats(name, engine, open) {
        batch.scheduler_stats = Some(stated);
    }
    let finished_outputs = batch
        .outputs
        .iter()
        .filter(|output| output.finish_reason.is_some())
        .map(|output| output.request_id.as_str());
    let finished_set = batch.finished_requests.iter().flatten().map(String::as_str);
    open.end(finished_outputs.chain(finished_set));
}

fn stated_stats(
    name: &str,
    engine: Option<&Engine>,
    open: &OpenRequests,
) -> Option<SchedulerStats> {
    let stated = stated_load::current(name);
    if !stated.stated_once() || engine.is_some_and(Engine::load_muted) {
        return None;
    }
    let mut snapshot = engine.map_or_else(|| LoadSnapshot::canned(open.count()), Engine::load);
    let fields = stated.overlay(0, &mut snapshot, Vec::new);
    let skipped = fields
        .num_skipped_waiting_reqs
        .and_then(|n| u64::try_from(n).ok())
        .unwrap_or(0);
    Some(to_scheduler_stats(&snapshot, skipped))
}

fn map_finish(reason: &str) -> EngineCoreFinishReason {
    match reason {
        "length" => EngineCoreFinishReason::Length,
        "abort" => EngineCoreFinishReason::Abort,
        "error" => EngineCoreFinishReason::Error,
        _ => EngineCoreFinishReason::Stop,
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use engine_servicer::{ServicerConfig, VllmModelInfo, VllmServicerConfig, VllmServicerServer};
    use engine_zmq_client::{
        connect_handshake,
        connector::EngineCoreStream,
        protocol::{
            handshake::EngineCoreReadyResponse,
            vllm::{
                request::EngineCoreRequestType, sampling::EngineCoreSamplingParams, VllmLayout,
                VllmProtocol,
            },
            EngineProtocol,
        },
        transport::{run_output_loop, send_message},
        EngineCoreClient,
    };
    use futures::StreamExt;
    use smg_grpc_client::vllm_proto::{self as vllm, vllm_engine_client::VllmEngineClient};
    use tokio::{io::AsyncReadExt, sync::oneshot};
    use tonic::transport::Channel;

    use super::*;
    use crate::{
        admin,
        config::SchedulerWire,
        engine::{fleet_engines, EngineParams, FaultScope, RequestFault, TimingModel},
        grpc, tls,
    };

    type VllmClient = VllmEngineClient<Channel>;

    fn test_config() -> Config {
        Config {
            host: "127.0.0.1".to_string(),
            http_base_port: 0,
            http_count: 0,
            grpc_base_port: 0,
            grpc_count: 0,
            zmq_handshake: None,
            zmq_count: 0,
            zmq_start_index: 0,
            model_id: "mock-model".to_string(),
            tokenizer_path: String::new(),
            gen_delay: Duration::from_millis(0),
            output_tokens: 4,
            realistic: true,
            engine: EngineParams::default(),
            ..Config::default()
        }
    }

    fn batch(
        request_id: &str,
        ids: Vec<u32>,
        finish: Option<EngineCoreFinishReason>,
        running: Option<u64>,
    ) -> RequestBatchOutputs {
        let stats = running.map(|running| SchedulerStats {
            num_running_reqs: running,
            ..Default::default()
        });
        let include_finished = matches!(
            finish,
            Some(EngineCoreFinishReason::Abort | EngineCoreFinishReason::Error)
        );
        token_batch(
            0,
            request_id.to_string(),
            ids,
            finish,
            include_finished,
            stats,
            None,
            None,
            None,
        )
        .as_request_batch()
        .cloned()
        .expect("a batch")
    }

    fn step_of(queue: &mut StepQueue) -> RequestBatchOutputs {
        queue
            .next_step()
            .as_ref()
            .and_then(EngineCoreOutputs::as_request_batch)
            .cloned()
            .expect("a step")
    }

    fn requests(step: &RequestBatchOutputs) -> Vec<&str> {
        step.outputs
            .iter()
            .map(|output| output.request_id.as_str())
            .collect()
    }

    #[test]
    fn a_step_carries_one_output_per_request_and_a_fast_request_waits_its_turn() {
        let mut queue = StepQueue::default();
        assert!(queue.next_step().is_none(), "nothing waits");
        queue.push(batch("a", vec![1], None, None));
        queue.push(batch("a", vec![2], None, None));
        queue.push(batch("b", vec![3], None, None));
        queue.push(batch("a", vec![4], None, None));
        queue.push(batch("c", vec![5], None, None));
        let first = step_of(&mut queue);
        assert_eq!(requests(&first), ["a", "b", "c"]);
        assert_eq!(first.outputs[0].new_token_ids, [1]);
        let second = step_of(&mut queue);
        assert_eq!(requests(&second), ["a"]);
        assert_eq!(second.outputs[0].new_token_ids, [2]);
        let third = step_of(&mut queue);
        assert_eq!(requests(&third), ["a"]);
        assert_eq!(third.outputs[0].new_token_ids, [4]);
        assert!(queue.next_step().is_none(), "every output went out");
        queue.push(batch("b", vec![6], None, None));
        assert_eq!(
            requests(&step_of(&mut queue)),
            ["b"],
            "a request may come back"
        );
    }

    #[test]
    fn a_finish_rides_with_its_output_and_the_load_with_the_next_step() {
        let mut queue = StepQueue::default();
        queue.push(batch("a", vec![1], None, Some(2)));
        queue.push(batch(
            "a",
            vec![2],
            Some(EngineCoreFinishReason::Length),
            None,
        ));
        queue.push(batch("b", vec![3], None, None));
        let first = step_of(&mut queue);
        assert_eq!(requests(&first), ["a", "b"]);
        assert_eq!(first.finished_requests, None);
        assert_eq!(
            first
                .scheduler_stats
                .as_ref()
                .map(|stats| stats.num_running_reqs),
            Some(2)
        );
        let second = step_of(&mut queue);
        assert_eq!(requests(&second), ["a"]);
        assert_eq!(second.finished_requests, None);
        assert_eq!(
            second.outputs[0].finish_reason,
            Some(EngineCoreFinishReason::Length)
        );
        assert_eq!(
            second.scheduler_stats, None,
            "the load went with the step before"
        );
        queue.push(RequestBatchOutputs {
            engine_index: 0,
            finished_requests: Some(BTreeSet::from(["b".to_string()])),
            ..Default::default()
        });
        let third = step_of(&mut queue);
        assert!(
            third.outputs.is_empty(),
            "an acknowledgement carries no output"
        );
        assert_eq!(
            third.finished_requests,
            Some(BTreeSet::from(["b".to_string()]))
        );
        assert!(queue.next_step().is_none());
    }

    fn init_message(
        inputs: Vec<String>,
        outputs: Vec<String>,
        coordinator_input: Option<&str>,
        coordinator_output: Option<&str>,
        external_lb: Option<bool>,
    ) -> HandshakeInitMessage {
        use engine_zmq_client::protocol::handshake::HandshakeAddresses;
        let parallel_config = external_lb
            .map(|flag| {
                [(
                    "data_parallel_external_lb".into(),
                    OpaqueValue::Boolean(flag),
                )]
                .into()
            })
            .unwrap_or_default();
        HandshakeInitMessage {
            addresses: HandshakeAddresses {
                inputs,
                outputs,
                coordinator_input: coordinator_input.map(str::to_string),
                coordinator_output: coordinator_output.map(str::to_string),
                frontend_stats_publish_address: None,
            },
            parallel_config,
        }
    }

    #[test]
    fn step_queue_keeps_finished_requests_only_when_input_sets_it() {
        let mut queue = StepQueue::default();
        let push = |q: &mut StepQueue, seq, id: &str, tok, r, set| {
            let b = token_batch(
                0,
                id.into(),
                vec![tok],
                Some(r),
                set,
                None,
                None,
                None,
                None,
            )
            .as_request_batch()
            .cloned()
            .expect("batch");
            q.push_for(Some(seq), b, None);
        };
        push(
            &mut queue,
            11,
            "r-no-set",
            5,
            EngineCoreFinishReason::Length,
            false,
        );
        push(
            &mut queue,
            22,
            "r-with-set",
            7,
            EngineCoreFinishReason::Abort,
            true,
        );
        let (step, finished_seqs, _) = queue.take_step().expect("mixed step");
        let step = step.as_request_batch().expect("request batch");
        assert_eq!(requests(step), ["r-no-set", "r-with-set"]);
        assert_eq!(
            step.finished_requests,
            Some(BTreeSet::from(["r-with-set".into()]))
        );
        assert_eq!(finished_seqs, [11, 22]);

        push(
            &mut queue,
            33,
            "r-alone",
            9,
            EngineCoreFinishReason::Stop,
            false,
        );
        let (alone, alone_seqs, _) = queue.take_step().expect("alone step");
        let alone = alone.as_request_batch().expect("request batch");
        assert_eq!(requests(alone), ["r-alone"]);
        assert_eq!(
            (alone.finished_requests.as_ref(), alone_seqs),
            (None, vec![33])
        );
    }

    #[test]
    fn finished_requests_handshake_checks_coordinator_output_and_external_lb() {
        for (coord_in, coord_out, ext_lb, want) in [
            (None, None, None, false),
            (Some("ipc://ci"), None, None, false),
            (None, Some("ipc://co"), None, true),
            (None, Some("ipc://co"), Some(false), true),
            (None, Some("ipc://co"), Some(true), false),
            (None, None, Some(true), false),
        ] {
            let init = init_message(
                vec!["ipc://in.sock".into()],
                vec!["ipc://out.sock".into()],
                coord_in,
                coord_out,
                ext_lb,
            );
            assert_eq!(include_finished_set(&init), want);
        }
    }

    #[tokio::test]
    async fn forward_request_finished_requests_sets_abort_always_and_gates_length_and_error() {
        for (reason, want_reason, include_finished, want_set, seq, prompt_tokens) in [
            (
                "length",
                EngineCoreFinishReason::Length,
                false,
                false,
                11u64,
                21u32,
            ),
            ("length", EngineCoreFinishReason::Length, true, true, 12, 22),
            ("error", EngineCoreFinishReason::Error, false, false, 13, 23),
            ("error", EngineCoreFinishReason::Error, true, true, 14, 24),
            ("abort", EngineCoreFinishReason::Abort, false, true, 15, 25),
            ("abort", EngineCoreFinishReason::Abort, true, true, 16, 26),
        ] {
            let (gen_tx, gen_rx) = mpsc::unbounded_channel();
            let (out_tx, mut out_rx) = mpsc::unbounded_channel();
            let (control_tx, _control_rx) = mpsc::unbounded_channel();
            let sink = ForwardSink {
                seq,
                tx: out_tx,
                control_tx,
            };
            let id = format!("fwd-{reason}-{include_finished}");
            gen_tx
                .send(GenEvent::Done {
                    finish_reason: reason,
                    prompt_tokens,
                    completion_tokens: 0,
                    cached_tokens: 0,
                    scheduling: Vec::new(),
                })
                .expect("send done");
            drop(gen_tx);
            within(
                forward_request(
                    id.clone(),
                    0,
                    gen_rx,
                    sink,
                    None,
                    false,
                    include_finished,
                    None,
                    InFlight::enter(),
                ),
                &id,
            )
            .await;
            let OutMsg::Forwarded {
                seq: got_seq,
                message,
                ..
            } = within(out_rx.recv(), &id).await.expect("forwarded batch")
            else {
                panic!("{id}: expected forwarded batch");
            };
            let batch = message.as_request_batch().expect("request batch");
            assert_eq!(got_seq, seq, "{id}");
            assert_eq!(batch.outputs.len(), 1, "{id}");
            assert_eq!(batch.outputs[0].request_id.as_str(), id, "{id}");
            assert_eq!(batch.outputs[0].finish_reason, Some(want_reason), "{id}");
            assert_eq!(
                batch.finished_requests,
                want_set.then(|| BTreeSet::from([id.clone()])),
                "{id}"
            );
        }
    }

    #[tokio::test]
    async fn forward_request_cut_defers_count_to_terminal_push_and_reads_load_at_done() {
        let engine = Engine::spawn(linear_cfg(false, 10.0).engine);
        let (hold_tx, mut hold_rx) = mpsc::unbounded_channel();
        engine.submit_salted(
            NewRequest {
                request_id: "hold".into(),
                prompt_token_ids: (1..=16).collect(),
                max_new: 500,
                choice: 0,
                events: hold_tx,
            },
            None,
        );
        let _ = within(hold_rx.recv(), "hold first token").await;
        engine.pause();
        within(
            async {
                while engine.load().num_running_reqs != 1 {
                    tokio::time::sleep(Duration::from_millis(5)).await;
                }
            },
            "hold running",
        )
        .await;

        let (gen_tx, gen_rx) = mpsc::unbounded_channel();
        let (out_tx, mut out_rx) = mpsc::unbounded_channel();
        let (control_tx, _control_rx) = mpsc::unbounded_channel();
        let sink = ForwardSink {
            seq: 31,
            tx: out_tx,
            control_tx,
        };
        let cuts = Arc::new(AtomicU64::new(0));
        #[expect(clippy::disallowed_methods, reason = "joined before the test returns")]
        let task = tokio::spawn(forward_request(
            "fwd-cut".into(),
            0,
            gen_rx,
            sink,
            Some(engine.clone()),
            false,
            false,
            Some(CutFault {
                after: 1,
                counter: Arc::clone(&cuts),
                error: None,
            }),
            InFlight::enter(),
        ));

        let tok = |token_id| GenEvent::Token {
            token_id,
            prompt_tokens: 16,
            cached_tokens: 0,
            scheduling: Vec::new(),
        };
        gen_tx.send(tok(10)).expect("tok 1");
        let OutMsg::Forwarded { message: first, .. } =
            within(out_rx.recv(), "tok 1 out").await.expect("first")
        else {
            panic!("expected forwarded token batch");
        };
        assert_eq!(
            first.as_request_batch().expect("b").outputs[0].new_token_ids,
            [10]
        );

        gen_tx.send(tok(11)).expect("tok 2");
        tokio::time::sleep(Duration::from_millis(20)).await;
        assert_eq!(
            cuts.load(Ordering::Relaxed),
            0,
            "cut must not count at token K+1 before terminal push"
        );
        assert!(out_rx.try_recv().is_err(), "token K+1 is swallowed");

        engine.abort("hold".into());
        wait_engine_idle(&engine).await;
        gen_tx
            .send(GenEvent::Done {
                finish_reason: "length",
                prompt_tokens: 16,
                completion_tokens: 2,
                cached_tokens: 0,
                scheduling: Vec::new(),
            })
            .expect("done");
        drop(gen_tx);

        let OutMsg::Forwarded {
            message: last,
            on_push,
            ..
        } = within(out_rx.recv(), "terminal out").await.expect("last")
        else {
            panic!("expected forwarded terminal batch");
        };
        assert_eq!(
            cuts.load(Ordering::Relaxed),
            0,
            "cut waits for writer push to apply on_push"
        );
        on_push.expect("terminal carries pending cut").record();
        assert_eq!(cuts.load(Ordering::Relaxed), 1);
        let batch = last.as_request_batch().expect("request batch");
        assert_eq!(
            batch.outputs[0].finish_reason,
            Some(EngineCoreFinishReason::Error)
        );
        assert!(batch.outputs[0].new_token_ids.is_empty());
        assert_eq!(batch.finished_requests, None);
        let stats = batch.scheduler_stats.as_ref().expect("scheduler stats");
        assert_eq!((stats.num_running_reqs, stats.num_waiting_reqs), (0, 0));
        assert_eq!(stats.kv_cache_usage, 0.0);
        within(task, "forwarder done").await.expect("join ok");
    }

    #[tokio::test]
    async fn scripted_request_finished_requests_sets_abort_always_and_gates_other_finishes() {
        for (reason, want_reason, include_finished, want_set, seq, prompt_len, tok_a, tok_b) in [
            (
                "stop",
                EngineCoreFinishReason::Stop,
                false,
                false,
                21u64,
                31usize,
                51u32,
                61u32,
            ),
            (
                "stop",
                EngineCoreFinishReason::Stop,
                true,
                true,
                22,
                32,
                52,
                62,
            ),
            (
                "length",
                EngineCoreFinishReason::Length,
                false,
                false,
                27,
                37,
                57,
                67,
            ),
            (
                "length",
                EngineCoreFinishReason::Length,
                true,
                true,
                28,
                38,
                58,
                68,
            ),
            (
                "error",
                EngineCoreFinishReason::Error,
                false,
                false,
                23,
                33,
                53,
                63,
            ),
            (
                "error",
                EngineCoreFinishReason::Error,
                true,
                true,
                24,
                34,
                54,
                64,
            ),
            (
                "abort",
                EngineCoreFinishReason::Abort,
                false,
                true,
                25,
                35,
                55,
                65,
            ),
            (
                "abort",
                EngineCoreFinishReason::Abort,
                true,
                true,
                26,
                36,
                56,
                66,
            ),
        ] {
            let (out_tx, mut out_rx) = mpsc::unbounded_channel();
            let (control_tx, _control_rx) = mpsc::unbounded_channel();
            let sink = ForwardSink {
                seq,
                tx: out_tx,
                control_tx,
            };
            let id = format!("scr-direct-{reason}-{include_finished}");
            let answer = scripted_answer(&[tok_a, tok_b], None, 0, reason).answer;
            within(
                scripted_request(
                    id.clone(),
                    0,
                    prompt_len,
                    answer,
                    None,
                    sink,
                    None,
                    include_finished,
                    InFlight::enter(),
                ),
                &id,
            )
            .await;
            let OutMsg::Forwarded { message: first, .. } =
                within(out_rx.recv(), &id).await.expect("first frame")
            else {
                panic!("{id}: expected forwarded first frame");
            };
            let first = first.as_request_batch().expect("first batch");
            assert_eq!(first.outputs[0].finish_reason, None, "{id}");
            assert_eq!(first.finished_requests, None, "{id} non-terminal");

            let OutMsg::Forwarded {
                seq: got_seq,
                message: last,
                ..
            } = within(out_rx.recv(), &id).await.expect("terminal frame")
            else {
                panic!("{id}: expected forwarded terminal frame");
            };
            let last = last.as_request_batch().expect("terminal batch");
            assert_eq!(got_seq, seq, "{id}");
            assert_eq!(last.outputs[0].finish_reason, Some(want_reason), "{id}");
            assert_eq!(
                last.finished_requests,
                want_set.then(|| BTreeSet::from([id.clone()])),
                "{id}"
            );
        }
    }

    #[test]
    fn a_step_states_its_open_requests_and_the_load_as_it_goes_out() {
        let name = "zmq:a-step-states";
        let _serving = stated_load::register(name, 1);
        let open = OpenRequests::of(true);
        let clock = Instant::now();
        let step = |queue: &mut StepQueue| {
            let mut out = queue.next_step().expect("a step");
            state_out(&mut out, name, None, &open, clock);
            let stats = out.as_request_batch().expect("a batch").scheduler_stats;
            stats.map(|stats| (stats.num_running_reqs, stats.kv_cache_usage))
        };
        let state = |usage: f64| {
            let usage = serde_json::json!({"token_usage": usage});
            stated_load::replace(name, Some(usage)).expect("a statement");
        };
        let stop = Some(EngineCoreFinishReason::Stop);
        let now = Some(Instant::now());
        let later = now.map(|now| now + Duration::from_secs(3600));
        let mut queue = StepQueue::default();
        open.take_in("early", now);
        queue.push(batch("early", vec![9], stop, None));
        assert_eq!(step(&mut queue), None, "nothing was stated");
        assert_eq!(open.count(), 0, "its last output went out");

        state(0.25);
        open.take_in("a", now);
        queue.push(batch("a", vec![1], None, None));
        queue.push(batch("a", vec![2], None, None));
        queue.push(batch("a", vec![3], stop, None));
        assert_eq!(step(&mut queue), Some((1, 0.25)));
        state(0.5);
        open.take_in("b", None);
        assert_eq!(step(&mut queue), Some((1, 0.5)), "`b` has not landed");
        open.land("b", Instant::now());
        assert_eq!(step(&mut queue), Some((2, 0.5)), "the last step of `a`");
        queue.push(batch("b", vec![4], stop, None));
        queue.abort("a");
        assert_eq!(step(&mut queue), Some((1, 0.5)), "`b` alone is open");
        assert_eq!(open.count(), 0);
        open.take_in("c", now);
        queue.push(batch("c", vec![5], None, None));
        queue.push(batch("c", vec![6], None, None));
        assert_eq!(step(&mut queue), Some((1, 0.5)));
        queue.abort("c");
        open.end([&"c".to_string()]);
        assert!(queue.next_step().is_none(), "abort emits no step");
        assert_eq!(open.count(), 0);
        open.take_in("d", None);
        open.end([&"d".to_string()]);
        open.land("d", Instant::now());
        assert_eq!(open.count(), 0);
        open.take_in("q", later);
        queue.push(batch("q", Vec::new(), stop, None));
        assert_eq!(step(&mut queue), Some((0, 0.5)));
        assert!(queue.is_empty(), "nothing waits");
        open.take_in("p", now);
        queue.push(batch("p", Vec::new(), stop, None));
        assert_eq!(step(&mut queue), Some((1, 0.5)));
        let none = OpenRequests::of(false);
        none.take_in("e", now);
        assert_eq!(none.count(), 0);
    }

    #[tokio::test]
    async fn stepped_rank_batches_carry_monotonic_positive_timestamps() {
        let mut queue = StepQueue::default();
        let mut first = batch("a", vec![1], None, None);
        first.timestamp = 12.5;
        let mut second = batch("a", vec![2], None, None);
        second.timestamp = 25.0;
        queue.push(first);
        queue.push(second);
        assert_eq!(step_of(&mut queue).timestamp, 0.0);
        assert_eq!(step_of(&mut queue).timestamp, 0.0);

        let mut cfg = test_config();
        cfg.zmq_step_ms = 15;
        cfg.engine.timing = TimingModel::Linear {
            prefill_tps: 100_000.0,
            decode_base_ms: 1.0,
            decode_per_req_ms: 0.0,
        };
        let rank = RunningRank::start(cfg, 4_320).await;
        let prompt: Vec<u32> = (1..=16).collect();
        let (mut s1, mut s2, mut s3) = (
            rank.submit("step-1", &prompt, 3).await,
            rank.submit("step-2", &prompt, 3).await,
            rank.submit("step-3", &prompt, 3).await,
        );
        let (o1, o2, o3) = tokio::join!(
            drain_outputs(&mut s1),
            drain_outputs(&mut s2),
            drain_outputs(&mut s3),
        );
        for (name, out) in [("step-1", o1), ("step-2", o2), ("step-3", o3)] {
            assert_eq!(out.len(), 4, "{name}");
            let stamps = assert_positive_monotonic_stamps(&out, name);
            assert!(
                stamps.last().unwrap() > &stamps[0],
                "{name}: step timestamps did not advance: {stamps:?}"
            );
            assert_events(
                &out[0],
                &[EngineCoreEventType::Queued, EngineCoreEventType::Scheduled],
                name,
            );
            assert!(out[1..].iter().all(|o| o.events.is_none()), "{name}");
        }
    }

    #[test]
    fn the_frontends_abort_drops_the_outputs_still_waiting_for_its_request() {
        let mut queue = StepQueue::default();
        queue.push(batch("a", vec![1], None, None));
        queue.push(batch("a", vec![2], None, None));
        queue.push(batch("b", vec![3], None, None));
        queue.abort("a");
        let first = step_of(&mut queue);
        assert_eq!(requests(&first), ["b"]);
        assert_eq!(first.outputs[0].new_token_ids, [3]);
        assert_eq!(first.finished_requests, None);
        assert!(
            queue.next_step().is_none(),
            "nothing of a's is left behind the abort"
        );
        queue.push(batch("only", vec![9], None, None));
        queue.abort("only");
        assert!(
            queue.is_empty(),
            "aborting the sole queued request empties the queue"
        );
        assert!(queue.next_step().is_none());
    }

    #[test]
    fn an_abort_the_engine_answers_with_keeps_its_waiting_tokens() {
        let mut queue = StepQueue::default();
        queue.push(batch("a", vec![1], None, None));
        queue.push(batch(
            "a",
            vec![2],
            Some(EngineCoreFinishReason::Abort),
            None,
        ));
        let first = step_of(&mut queue);
        assert_eq!(first.outputs[0].new_token_ids, [1]);
        assert_eq!(first.finished_requests, None);
        let second = step_of(&mut queue);
        assert_eq!(second.outputs[0].new_token_ids, [2]);
        assert_eq!(
            second.outputs[0].finish_reason,
            Some(EngineCoreFinishReason::Abort)
        );
        assert_eq!(
            second.finished_requests,
            Some(BTreeSet::from(["a".to_string()]))
        );
        assert!(queue.next_step().is_none());
    }

    #[test]
    fn output_counts_read_batch_messages_and_their_outputs() {
        let counts = OutputCounts::default();
        let mut queue = StepQueue::default();
        queue.push(batch("a", vec![1], None, None));
        queue.push(batch("b", vec![2], None, None));
        queue.push(batch("c", vec![3], None, None));
        counts.pushed(&queue.next_step().expect("a step of three"));
        counts.pushed(&token_batch(
            0,
            "a".to_string(),
            vec![4],
            None,
            false,
            None,
            None,
            None,
            None,
        ));
        counts.pushed(&EngineCoreOutputs::Utility(UtilityCallOutput {
            engine_index: 0,
            timestamp: 0.0,
            output: UtilityOutput::from_outcome(7, Err("not answered".to_string())),
        }));
        assert_eq!(counts.read(), (2, 4));
    }

    #[tokio::test]
    async fn end_to_end_generate_over_ipc() {
        let dir = tempfile::tempdir().unwrap();
        let endpoint = |name: &str| format!("ipc://{}", dir.path().join(name).display());
        let (handshake, input, output) = (
            endpoint("hs.sock"),
            endpoint("in.sock"),
            endpoint("out.sock"),
        );

        let cfg = Arc::new(test_config());
        #[expect(
            clippy::disallowed_methods,
            reason = "serve loops until the test drops its handles"
        )]
        let _engine = tokio::spawn(serve(cfg, handshake.clone(), 0));

        let transport = connect_handshake(&handshake, 1, &input, &output, Duration::from_secs(10))
            .await
            .expect("frontend handshake");
        let client = EngineCoreClient::new(transport);
        assert_eq!(client.engines()[0].ready_response.data_parallel_rank, 0);

        let mut stream = client
            .submit(EngineCoreRequest {
                request_id: "t1".to_string(),
                prompt_token_ids: Some(vec![1, 2, 3]),
                ..Default::default()
            })
            .await
            .expect("submit");

        let mut tokens = Vec::new();
        let mut finished = false;
        while let Some(item) = stream.next().await {
            let output = item.expect("output ok");
            tokens.extend(output.new_token_ids.clone());
            if output.finished() {
                finished = true;
                break;
            }
        }
        assert!(finished, "stream should reach a terminal output");
        assert_eq!(
            tokens.len(),
            4,
            "a request without max_tokens gets output_tokens tokens"
        );
    }

    struct RunningRank {
        _dir: tempfile::TempDir,
        client: EngineCoreClient,
        stop: watch::Sender<bool>,
        tasks: Vec<tokio::task::JoinHandle<()>>,
    }

    impl Drop for RunningRank {
        fn drop(&mut self) {
            let _ = self.stop.send(true);
            self.tasks.iter().for_each(tokio::task::JoinHandle::abort);
        }
    }

    impl RunningRank {
        async fn start(cfg: Config, index: u32) -> Self {
            let dir = tempfile::tempdir().expect("tempdir");
            let ep = |n: &str| format!("ipc://{}", dir.path().join(n).display());
            let (hs, inp, out) = (ep("hs.sock"), ep("in.sock"), ep("out.sock"));
            let (stop, tasks) = spawn_ranks(Arc::new(cfg), &hs, &[index]);
            let t = connect_handshake(&hs, 1, &inp, &out, Duration::from_secs(10))
                .await
                .expect("handshake");
            Self {
                _dir: dir,
                client: EngineCoreClient::new(t),
                stop,
                tasks,
            }
        }

        async fn submit(&self, id: &str, prompt: &[u32], max: u32) -> EngineCoreStream {
            self.submit_with_salt(id, prompt, max, None).await
        }

        async fn submit_with_salt(
            &self,
            id: &str,
            prompt: &[u32],
            max: u32,
            cache_salt: Option<&str>,
        ) -> EngineCoreStream {
            let sampling_params = (max > 0).then(|| EngineCoreSamplingParams {
                max_tokens: max,
                ..Default::default()
            });
            self.client
                .submit(EngineCoreRequest {
                    request_id: id.to_string(),
                    prompt_token_ids: Some(prompt.to_vec()),
                    sampling_params,
                    cache_salt: cache_salt.map(str::to_string),
                    ..Default::default()
                })
                .await
                .expect("submit")
        }
    }

    async fn drain_outputs(stream: &mut EngineCoreStream) -> Vec<EngineCoreOutput> {
        tokio::time::timeout(Duration::from_secs(10), async {
            let mut out = Vec::new();
            while let Some(item) = stream.next().await {
                let item = item.expect("output ok");
                let done = item.finished();
                out.push(item);
                if done {
                    return out;
                }
            }
            panic!("stream ended without a terminal output");
        })
        .await
        .expect("outputs within 10s")
    }

    fn want_prefill(prompt: u32, computed: u32, cached: u32) -> PrefillStats {
        PrefillStats {
            num_prompt_tokens: prompt,
            num_computed_tokens: computed,
            num_cached_tokens: cached,
            ..Default::default()
        }
    }

    fn prefill_cfg(prefix_cache: bool) -> Config {
        let mut cfg = test_config();
        cfg.engine.block_size = 16;
        cfg.engine.prefix_cache = prefix_cache;
        cfg
    }

    #[tokio::test]
    async fn a_realistic_rank_reports_prompt_and_cached_tokens_through_handshake() {
        let prompt: Vec<u32> = (1..=40).collect();

        for (index, cache, wants) in [
            (
                4_301,
                true,
                [want_prefill(40, 40, 0), want_prefill(40, 8, 32)],
            ),
            (
                4_302,
                false,
                [want_prefill(40, 40, 0), want_prefill(40, 40, 0)],
            ),
        ] {
            let rank = RunningRank::start(prefill_cfg(cache), index).await;
            for (n, want) in wants.into_iter().enumerate() {
                let id = format!("r-{index}-{n}");
                let out = drain_outputs(&mut rank.submit(&id, &prompt, 3).await).await;
                assert_eq!(
                    (out.len(), out[0].prefill_stats.as_ref()),
                    (4, Some(&want)),
                    "{id}"
                );
                assert!(out[1..].iter().all(|o| o.prefill_stats.is_none()), "{id}");
            }
        }

        let mut cfg = test_config();
        cfg.realistic = false;
        let canned = RunningRank::start(cfg, 4_303).await;
        let out = drain_outputs(&mut canned.submit("c1", &prompt, 3).await).await;
        assert!(out.iter().all(|o| o.prefill_stats.is_none()), "{out:?}");
    }

    #[tokio::test]
    async fn a_realistic_zmq_rank_partitions_prefix_cache_and_kv_events_by_cache_salt() {
        use engine_servicer::kv_wire::{Normalizer, WireBatch};
        use smg_grpc_client::common_proto::kv_cache_event::Data;

        let index = 4_341;
        let rank = RunningRank::start(prefill_cfg(true), index).await;
        let engine = find_rank_engine(&format!("zmq:{index}")).await;
        let mut kv = engine.subscribe_kv(0);
        let prompt: Vec<u32> = (1..=40).collect();

        let long_salt = "s".repeat(128);
        let non_ascii = "tenant-αβγ-🔑";
        let mm_salt = format!("mm:{}", "ab".repeat(32));
        let sequence = [
            ("s-a1", Some("tenant-a"), want_prefill(40, 40, 0)),
            ("s-a2", Some("tenant-a"), want_prefill(40, 8, 32)),
            ("s-b1", Some("tenant-b"), want_prefill(40, 40, 0)),
            ("s-u1", None, want_prefill(40, 40, 0)),
            ("s-u2", None, want_prefill(40, 8, 32)),
            ("s-empty", Some(""), want_prefill(40, 8, 32)),
            (
                "s-long-1",
                Some(long_salt.as_str()),
                want_prefill(40, 40, 0),
            ),
            (
                "s-long-2",
                Some(long_salt.as_str()),
                want_prefill(40, 8, 32),
            ),
            ("s-utf8-1", Some(non_ascii), want_prefill(40, 40, 0)),
            ("s-utf8-2", Some(non_ascii), want_prefill(40, 8, 32)),
            ("s-mm-1", Some(mm_salt.as_str()), want_prefill(40, 40, 0)),
            ("s-mm-2", Some(mm_salt.as_str()), want_prefill(40, 8, 32)),
            ("s-u3", None, want_prefill(40, 8, 32)),
        ];
        for (id, salt, want) in sequence {
            let out = drain_outputs(&mut rank.submit_with_salt(id, &prompt, 3, salt).await).await;
            assert_eq!(
                (out.len(), out[0].prefill_stats.as_ref()),
                (4, Some(&want)),
                "{id}"
            );
            assert!(out[1..].iter().all(|o| o.prefill_stats.is_none()), "{id}");
        }

        let target_batches = u64::try_from(engine.load().num_kv_batches).unwrap_or(0);
        let mut relay = Normalizer::new();
        let mut event_id = 0;
        let mut relayed_salts = Vec::new();
        let mut first_extra_lens = None;
        let mut seen = 0;
        while seen < target_batches {
            let batch = tokio::time::timeout(Duration::from_secs(10), kv.next())
                .await
                .expect("kv batch arrives")
                .expect("stream open")
                .expect("batch ok");
            seen = batch.sequence_number;
            let payload = kv_zmq::encode_batch(&batch, Some(0), kv_zmq::Wire::Vllm, &[]);
            let wire: WireBatch = rmp_serde::from_slice(&payload).expect("relay decodes");
            let norm = relay.normalize_batch(wire, batch.sequence_number, &mut event_id);
            for ev in norm.events {
                if let Some(Data::Stored(stored)) = ev.data {
                    if first_extra_lens.is_none() {
                        first_extra_lens = Some(
                            stored
                                .blocks
                                .iter()
                                .map(|b| b.extra_keys.len())
                                .collect::<Vec<_>>(),
                        );
                    }
                    relayed_salts.push(stored.cache_salt);
                }
            }
        }
        assert_eq!(
            first_extra_lens.as_deref(),
            Some(&[1, 0][..]),
            "vLLM wire names cache_salt on block 0 only"
        );
        assert_eq!(
            relayed_salts,
            vec![
                Some("tenant-a".to_string()),
                Some("tenant-b".to_string()),
                None,
                Some(long_salt),
                Some(non_ascii.to_string()),
                Some(mm_salt),
            ],
            "each cold store relays its request's cache_salt"
        );
    }

    #[tokio::test]
    async fn realistic_zmq_prefill_stats_match_engine_events_and_grpc_wire() {
        use vllm::generate_response::Response as GenResp;

        async fn grpc_pair(uri: String, tag: &str, prompt: &[u32]) -> Vec<(u32, u32)> {
            let mut client = VllmEngineClient::connect(uri).await.expect("connect");
            let mut counts = Vec::new();
            for n in 1..=2 {
                let req = vllm::GenerateRequest {
                    request_id: format!("{tag}-{n}"),
                    input: Some(vllm::generate_request::Input::Tokenized(
                        vllm::TokenizedInput {
                            input_ids: prompt.to_vec(),
                            ..Default::default()
                        },
                    )),
                    sampling_params: Some(vllm::SamplingParams {
                        max_tokens: Some(3),
                        ..Default::default()
                    }),
                    stream: true,
                    ..Default::default()
                };
                let mut stream = client.generate(req).await.expect("generate").into_inner();
                let mut seen = Vec::new();
                let mut chunk_tokens = 0usize;
                let mut completes = Vec::new();
                while let Some(item) = stream.message().await.expect("frame") {
                    match item.response.expect("response") {
                        GenResp::Chunk(c) => {
                            assert!(completes.is_empty(), "{tag}-{n}: chunk after complete");
                            chunk_tokens += c.token_ids.len();
                            seen.push((c.prompt_tokens, c.cached_tokens));
                        }
                        GenResp::Complete(c) => {
                            completes.push((
                                c.finish_reason,
                                c.output_ids.len(),
                                c.completion_tokens,
                            ));
                            seen.push((c.prompt_tokens, c.cached_tokens));
                        }
                    }
                }
                assert_eq!(chunk_tokens, 3, "{tag}-{n}: streamed token count");
                assert_eq!(
                    completes,
                    vec![("length".to_string(), 3, 3)],
                    "{tag}-{n}: terminal completion"
                );
                assert!(seen.iter().all(|&p| p == seen[0]), "{tag}-{n}: {seen:?}");
                counts.push(seen[0]);
            }
            counts
        }

        let cfg = prefill_cfg(true);
        let prompt: Vec<u32> = (101..=140).collect();

        let engine = Engine::spawn(cfg.engine.clone());
        let mut engine_counts = Vec::new();
        for id in ["e1", "e2"] {
            let (events, mut rx) = mpsc::unbounded_channel();
            engine.submit(NewRequest {
                request_id: id.into(),
                prompt_token_ids: prompt.clone(),
                max_new: 3,
                choice: 0,
                events,
            });
            let mut seen = Vec::new();
            while let Some(ev) = rx.recv().await {
                match ev {
                    GenEvent::Token {
                        prompt_tokens: p,
                        cached_tokens: c,
                        ..
                    }
                    | GenEvent::Done {
                        prompt_tokens: p,
                        cached_tokens: c,
                        ..
                    } => {
                        seen.push((p, c));
                    }
                }
            }
            assert!(seen.len() == 4 && seen.iter().all(|&p| p == seen[0]));
            engine_counts.push(seen[0]);
        }
        assert_eq!(engine_counts, vec![(40, 0), (40, 32)]);

        let servicer = ServicerRank::start(cfg.clone(), 4_305).await;
        let zmq_counts = grpc_pair(format!("http://{}", servicer.address()), "z", &prompt).await;
        servicer.shutdown().await;
        assert_eq!(zmq_counts, engine_counts);

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind");
        let addr = listener.local_addr().expect("addr");
        let mut grpc_cfg = cfg;
        grpc_cfg.grpc_wire = SchedulerWire::Vllm;
        #[expect(clippy::disallowed_methods, reason = "aborted before returning")]
        let grpc_task = tokio::spawn(grpc::serve_with_listener(Arc::new(grpc_cfg), listener));
        let grpc_counts = grpc_pair(format!("http://{addr}"), "g", &prompt).await;
        grpc_task.abort();
        assert_eq!(grpc_counts, engine_counts);
    }

    fn assert_positive_monotonic_stamps(outputs: &[EngineCoreOutput], tag: &str) -> Vec<f64> {
        let stamps: Vec<f64> = outputs
            .iter()
            .map(|o| {
                let ts = o.batch_timestamp.expect("decoded batch_timestamp");
                assert!(ts.is_finite() && ts > 0.0, "{tag}: bad timestamp {ts}");
                ts
            })
            .collect();
        assert!(
            stamps.windows(2).all(|w| w[0] <= w[1]),
            "{tag}: non-monotonic timestamps {stamps:?}"
        );
        stamps
    }

    fn assert_events(
        output: &EngineCoreOutput,
        want: &[EngineCoreEventType],
        tag: &str,
    ) -> Vec<f64> {
        let events = output.events.as_ref().expect("scheduling events");
        let kinds: Vec<_> = events.iter().map(|e| e.r#type).collect();
        assert_eq!(kinds, want, "{tag}");
        let batch_ts = output.batch_timestamp.expect("decoded batch_timestamp");
        let times: Vec<f64> = events
            .iter()
            .map(|e| {
                assert!(
                    e.timestamp.is_finite() && e.timestamp >= 0.0,
                    "{tag}: {e:?}"
                );
                e.timestamp
            })
            .collect();
        assert!(
            times.windows(2).all(|w| w[0] <= w[1]) && *times.last().unwrap() <= batch_ts,
            "{tag}: events {times:?} vs batch {batch_ts}"
        );
        times
    }

    async fn find_rank_engine(name: &str) -> Engine {
        tokio::time::timeout(Duration::from_secs(10), async {
            loop {
                if let Some(e) = fleet_engines().into_iter().find(|e| e.name() == name) {
                    return e;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .unwrap_or_else(|_| panic!("{name} engine did not register"))
    }

    async fn wait_in_flight(engine: &Engine, want: usize) {
        tokio::time::timeout(Duration::from_secs(5), async {
            while engine.in_flight() < want {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .unwrap_or_else(|_| panic!("engine did not reach {want} in-flight requests"));
    }

    struct ServicerRank {
        _dir: tempfile::TempDir,
        server: VllmServicerServer,
        stop: watch::Sender<bool>,
        tasks: Vec<tokio::task::JoinHandle<()>>,
        client: VllmClient,
    }

    impl ServicerRank {
        async fn start(cfg: Config, index: u32) -> Self {
            Self::start_ranks(
                cfg,
                &[index],
                VllmModelInfo {
                    model_path: "mock-model".into(),
                    is_generation: true,
                    max_context_length: 32_768,
                    vocab_size: 32_000,
                    ..Default::default()
                },
            )
            .await
        }

        async fn start_ranks(cfg: Config, indices: &[u32], model: VllmModelInfo) -> Self {
            let dir = tempfile::tempdir().expect("tempdir");
            let ipc = format!("ipc://{}", dir.path().join("engine").display());
            let hs = format!("ipc://{}", dir.path().join("hs.sock").display());
            let mut servicer = ServicerConfig::new("127.0.0.1:0", &ipc, &hs);
            servicer.engine_count = indices.len();
            let server = VllmServicerServer::start(VllmServicerConfig {
                servicer,
                model,
                parallel_config: Default::default(),
                media_processor: None,
            })
            .expect("vllm servicer starts");
            let (stop, tasks) = spawn_ranks(Arc::new(cfg), &hs, indices);
            let deadline = Instant::now() + Duration::from_secs(10);
            while !server.engine_ready() {
                assert!(Instant::now() < deadline, "{:?}", server.last_error());
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
            let channel = Channel::from_shared(format!("http://{}", server.address()))
                .expect("grpc uri")
                .timeout(Duration::from_secs(10))
                .connect()
                .await
                .expect("grpc connect");
            let client = VllmClient::new(channel);
            Self {
                _dir: dir,
                server,
                stop,
                tasks,
                client,
            }
        }

        fn address(&self) -> String {
            self.server.address()
        }

        async fn shutdown(self) {
            let Self {
                _dir,
                server,
                stop,
                tasks,
                client,
            } = self;
            drop(client);
            let _ = stop.send(true);
            tasks.iter().for_each(tokio::task::JoinHandle::abort);
            tokio::task::spawn_blocking(move || server.stop(Duration::from_secs(5)))
                .await
                .expect("servicer stop task")
                .expect("clean stop");
            drop(_dir);
        }

        fn request(id: &str, prompt: &[u32], max_tokens: u32) -> vllm::GenerateRequest {
            vllm::GenerateRequest {
                request_id: id.to_string(),
                input: Some(vllm::generate_request::Input::Tokenized(
                    vllm::TokenizedInput {
                        input_ids: prompt.to_vec(),
                        ..Default::default()
                    },
                )),
                sampling_params: Some(vllm::SamplingParams {
                    max_tokens: Some(max_tokens),
                    ..Default::default()
                }),
                stream: true,
                ..Default::default()
            }
        }

        async fn send(
            client: &mut VllmClient,
            id: &str,
            prompt: &[u32],
            max_tokens: u32,
        ) -> Vec<vllm::GenerateResponse> {
            let mut stream = client
                .generate(Self::request(id, prompt, max_tokens))
                .await
                .expect("generate")
                .into_inner();
            let mut frames = Vec::new();
            while let Some(frame) = stream.message().await.expect("frame") {
                frames.push(frame);
            }
            frames
        }

        async fn send_err(
            client: &mut VllmClient,
            id: &str,
            prompt: &[u32],
            max_tokens: u32,
        ) -> (Vec<vllm::GenerateResponse>, tonic::Status) {
            let mut stream = client
                .generate(Self::request(id, prompt, max_tokens))
                .await
                .expect("generate")
                .into_inner();
            let mut before = Vec::new();
            loop {
                match within(stream.message(), id).await {
                    Ok(Some(frame)) => before.push(frame),
                    Ok(None) => panic!("{id}: expected stream error (saw {} frames)", before.len()),
                    Err(status) => return (before, status),
                }
            }
        }

        async fn generate(&mut self, id: &str, prompt: &[u32], max_tokens: u32) {
            let _ = Self::send(&mut self.client, id, prompt, max_tokens).await;
        }

        async fn load(&mut self) -> vllm::SchedulerLoad {
            let loads = self
                .client
                .get_loads(vllm::GetLoadsRequest::default())
                .await
                .expect("get_loads")
                .into_inner();
            assert_eq!(loads.loads.len(), 1);
            loads.loads.into_iter().next().expect("one rank load")
        }

        async fn prefill_throughput(&mut self) -> Option<f64> {
            self.load().await.prefill_throughput
        }

        async fn cache_hit_rate(&mut self) -> f64 {
            self.load().await.cache_hit_rate
        }
    }

    #[tokio::test]
    async fn a_realistic_rank_emits_scheduling_events_and_monotonic_batch_timestamps() {
        use EngineCoreEventType as E;

        let mut cfg = prefill_cfg(true);
        cfg.engine.timing = TimingModel::Linear {
            prefill_tps: 4_000.0,
            decode_base_ms: 5.0,
            decode_per_req_ms: 0.0,
        };
        let prompt: Vec<u32> = (1..=40).collect();
        let rank = RunningRank::start(cfg.clone(), 4_310).await;
        let out = drain_outputs(&mut rank.submit("ev-1", &prompt, 3).await).await;
        assert_eq!(out.len(), 4);
        assert_positive_monotonic_stamps(&out, "ev-1");
        assert_events(&out[0], &[E::Queued, E::Scheduled], "ev-1");
        assert!(out[1..].iter().all(|o| o.events.is_none()));

        cfg.output_tokens = 0;
        let zero_rank = RunningRank::start(cfg, 4_311).await;
        let zero = drain_outputs(&mut zero_rank.submit("ev-zero", &prompt, 0).await).await;
        assert_eq!(zero.len(), 1);
        assert!(zero[0].new_token_ids.is_empty());
        assert_eq!(zero[0].finish_reason, Some(EngineCoreFinishReason::Length));
        assert_positive_monotonic_stamps(&zero, "ev-zero");
        assert_events(&zero[0], &[E::Queued, E::Scheduled], "ev-zero");
    }

    #[tokio::test]
    async fn preempted_realistic_requests_emit_preempted_and_scheduled_and_skip_prefill_sampling() {
        use EngineCoreEventType as E;

        async fn run_pair(
            cfg: Config,
            index: u32,
            a: (&str, &[u32], u32),
            b: (&str, &[u32], u32),
        ) -> (Vec<EngineCoreOutput>, Vec<EngineCoreOutput>) {
            let rank = RunningRank::start(cfg, index).await;
            let engine = find_rank_engine(&format!("zmq:{index}")).await;
            engine.pause();
            let mut s1 = rank.submit(a.0, a.1, a.2).await;
            wait_in_flight(&engine, 1).await;
            let mut s2 = rank.submit(b.0, b.1, b.2).await;
            wait_in_flight(&engine, 2).await;
            engine.resume();
            tokio::join!(drain_outputs(&mut s1), drain_outputs(&mut s2))
        }

        let mut decode_cfg = test_config();
        decode_cfg.engine = EngineParams {
            block_size: 4,
            kv_capacity_tokens: 64,
            max_running: 64,
            prefix_cache: false,
            timing: TimingModel::Linear {
                prefill_tps: 100_000.0,
                decode_base_ms: 1.0,
                decode_per_req_ms: 0.0,
            },
            ..Default::default()
        };
        let p1: Vec<u32> = (0..24).collect();
        let p2: Vec<u32> = (100..124).collect();
        let (out1, out2) =
            run_pair(decode_cfg, 4_312, ("dec-1", &p1, 40), ("dec-2", &p2, 40)).await;
        assert_eq!((out1.len(), out2.len()), (41, 41));
        assert_positive_monotonic_stamps(&out2, "dec-2");
        let first_times = assert_events(&out2[0], &[E::Queued, E::Scheduled], "dec-2");
        let resumed: Vec<_> = out2[1..].iter().filter(|o| o.events.is_some()).collect();
        assert_eq!(resumed.len(), 1);
        let resumed_times = assert_events(resumed[0], &[E::Preempted, E::Scheduled], "dec-2-res");
        assert!(first_times[1] < resumed_times[0]);

        let mut pre_cfg = test_config();
        pre_cfg.engine = EngineParams {
            block_size: 4,
            kv_capacity_tokens: 20,
            max_batched_tokens: 12,
            reserve_full_isl: false,
            prefix_cache: false,
            timing: TimingModel::Linear {
                prefill_tps: 400.0,
                decode_base_ms: 2.0,
                decode_per_req_ms: 0.0,
            },
            ..Default::default()
        };
        let f1: Vec<u32> = (1..=8).collect();
        let f2: Vec<u32> = (101..=112).collect();
        let (_, pre2) = run_pair(
            pre_cfg.clone(),
            4_313,
            ("pre-1", &f1, 12),
            ("pre-2", &f2, 2),
        )
        .await;
        assert_eq!(pre2.len(), 3);
        assert_positive_monotonic_stamps(&pre2, "pre-2");
        assert_events(
            &pre2[0],
            &[E::Queued, E::Scheduled, E::Preempted, E::Scheduled],
            "pre-2",
        );
        assert!(pre2[1..].iter().all(|o| o.events.is_none()));

        let mut servicer = ServicerRank::start(pre_cfg, 4_314).await;
        let srv_engine = find_rank_engine("zmq:4314").await;
        srv_engine.pause();
        let (mut c1, mut c2) = (servicer.client.clone(), servicer.client.clone());
        #[expect(clippy::disallowed_methods, reason = "joined before returning")]
        let t1 = tokio::spawn(async move { ServicerRank::send(&mut c1, "sf-1", &f1, 12).await });
        wait_in_flight(&srv_engine, 1).await;
        #[expect(clippy::disallowed_methods, reason = "joined before returning")]
        let t2 = tokio::spawn(async move { ServicerRank::send(&mut c2, "sf-2", &f2, 2).await });
        wait_in_flight(&srv_engine, 2).await;
        srv_engine.resume();
        t1.await.expect("sf-1");
        t2.await.expect("sf-2");
        assert_eq!(servicer.prefill_throughput().await, None);
        let f3: Vec<u32> = (201..=212).collect();
        servicer.generate("sf-3", &f3, 2).await;
        assert!(servicer.prefill_throughput().await.is_some());
        servicer.shutdown().await;
    }

    // Matches `engine::MAX_SCHEDULE_LAG` (50 ms): each pass may catch up by at most that much
    // between arming the schedule on wake and stamping `Scheduled` at `pass_start`.
    const MAX_PASS_CATCHUP_SECS: f64 = 0.050;

    #[expect(
        clippy::too_many_arguments,
        reason = "test assertion comparing servicer rate, engine rate, and wall bounds"
    )]
    fn assert_servicer_prefill_rate(
        label: &str,
        rate: f64,
        engine_rate: f64,
        tokens: f64,
        samples: usize,
        modeled_tps: f64,
        wall_secs: f64,
        overhead_secs: f64,
    ) {
        assert!(
            (engine_rate - modeled_tps).abs() < 1e-6,
            "{label}: engine modeled prefill rate {engine_rate} != {modeled_tps}"
        );
        assert!(
            rate.is_finite() && rate > 0.0,
            "{label}: servicer rate {rate} must be finite and positive"
        );
        let implied_secs = tokens / rate;
        let min_secs = (tokens / modeled_tps - samples as f64 * MAX_PASS_CATCHUP_SECS).max(0.0);
        assert!(
            implied_secs + 1e-3 >= min_secs,
            "{label}: implied prefill {implied_secs:.4}s below modeled minus catch-up {min_secs:.4}s (rate={rate})"
        );
        assert!(
            implied_secs <= wall_secs - overhead_secs + 1e-3,
            "{label}: implied prefill {implied_secs:.4}s exceeded wall {wall_secs:.4}s minus overhead {overhead_secs:.4}s (rate={rate})"
        );
    }

    #[tokio::test]
    async fn a_servicer_publishes_modeled_prefill_throughput_with_and_without_request_overhead() {
        let prompt: Vec<u32> = (1..=1_600).collect();
        for (index, overhead_ms) in [(4_315, 0.0), (4_316, 400.0)] {
            let mut cfg = test_config();
            cfg.engine = EngineParams {
                prefix_cache: false,
                request_overhead_ms: overhead_ms,
                timing: TimingModel::Linear {
                    prefill_tps: 8_000.0,
                    decode_base_ms: 5.0,
                    decode_per_req_ms: 0.0,
                },
                ..Default::default()
            };
            let mut servicer = ServicerRank::start(cfg, index).await;
            let engine = find_rank_engine(&format!("zmq:{index}")).await;
            let t1 = Instant::now();
            servicer
                .generate(&format!("ov-{index}-1"), &prompt, 2)
                .await;
            let wall1 = t1.elapsed().as_secs_f64();
            assert_eq!(
                servicer.prefill_throughput().await,
                None,
                "overhead={overhead_ms}: one sample must not publish prefill_throughput"
            );
            let t2 = Instant::now();
            servicer
                .generate(&format!("ov-{index}-2"), &prompt, 2)
                .await;
            let wall2 = t2.elapsed().as_secs_f64();
            let rate = servicer
                .prefill_throughput()
                .await
                .unwrap_or_else(|| panic!("overhead={overhead_ms}: expected prefill_throughput"));
            let engine_rate = engine
                .load()
                .prefill_throughput
                .unwrap_or_else(|| panic!("overhead={overhead_ms}: expected engine rate"));
            servicer.shutdown().await;
            assert_servicer_prefill_rate(
                &format!("overhead={overhead_ms}"),
                rate,
                engine_rate,
                (prompt.len() * 2) as f64,
                2,
                8_000.0,
                wall1 + wall2,
                2.0 * overhead_ms / 1_000.0,
            );
        }
    }

    fn prefill_engine_cfg(prefix_cache: bool, prefill_tps: f64) -> Config {
        let mut cfg = prefill_cfg(prefix_cache);
        cfg.role = Some(Role::Prefill);
        cfg.prefill_engine = true;
        cfg.engine.timing = TimingModel::Linear {
            prefill_tps,
            decode_base_ms: 5.0,
            decode_per_req_ms: 0.0,
        };
        cfg
    }

    #[tokio::test]
    async fn a_servicer_publishes_prefill_throughput_for_a_prefill_rank_only_under_prefill_engine()
    {
        let prompt: Vec<u32> = (1..=1_600).collect();
        let mut on = ServicerRank::start(prefill_engine_cfg(false, 8_000.0), 4_330).await;
        let engine = find_rank_engine("zmq:4330").await;
        let t1 = Instant::now();
        on.generate("pe-srv-1", &prompt, 1).await;
        let wall1 = t1.elapsed().as_secs_f64();
        assert_eq!(on.prefill_throughput().await, None);
        let t2 = Instant::now();
        on.generate("pe-srv-2", &prompt, 1).await;
        let wall2 = t2.elapsed().as_secs_f64();
        let rate = on
            .prefill_throughput()
            .await
            .expect("prefill_throughput after two prefill-engine requests");
        let engine_rate = engine
            .load()
            .prefill_throughput
            .expect("engine prefill_throughput after two prefill-engine requests");
        on.shutdown().await;
        assert_servicer_prefill_rate(
            "prefill_engine",
            rate,
            engine_rate,
            (prompt.len() * 2) as f64,
            2,
            8_000.0,
            wall1 + wall2,
            0.0,
        );

        let mut off_cfg = prefill_engine_cfg(false, 8_000.0);
        off_cfg.prefill_engine = false;
        let mut off = ServicerRank::start(off_cfg, 4_331).await;
        off.generate("pe-off-1", &prompt, 1).await;
        off.generate("pe-off-2", &prompt, 1).await;
        assert_eq!(off.prefill_throughput().await, None);
        off.shutdown().await;
    }

    #[tokio::test]
    async fn a_zero_token_realistic_request_reports_prefill_stats_on_its_terminal_output() {
        let mut cfg = prefill_cfg(true);
        cfg.output_tokens = 0;
        let rank = RunningRank::start(cfg, 4_306).await;
        let prompt: Vec<u32> = (201..=240).collect();
        for (id, want) in [
            ("z0-1", want_prefill(40, 40, 0)),
            ("z0-2", want_prefill(40, 8, 32)),
        ] {
            let out = drain_outputs(&mut rank.submit(id, &prompt, 0).await).await;
            assert_eq!(out.len(), 1);
            assert!(out[0].new_token_ids.is_empty());
            assert_eq!(out[0].finish_reason, Some(EngineCoreFinishReason::Length));
            assert_eq!(out[0].prefill_stats, Some(want), "{id}");
        }
    }

    #[tokio::test]
    async fn an_engine_aborted_realistic_request_reports_prefill_stats_once() {
        let mut cfg = prefill_cfg(true);
        cfg.engine.timing = TimingModel::Linear {
            prefill_tps: 8_000.0,
            decode_base_ms: 500.0,
            decode_per_req_ms: 0.0,
        };
        let rank = RunningRank::start(cfg, 4_307).await;
        let engine = find_rank_engine("zmq:4307").await;
        let prompt: Vec<u32> = (301..=340).collect();

        engine.pause();
        let mut queued = rank.submit("abort-queued", &prompt, 4).await;
        let deadline = Instant::now() + Duration::from_secs(5);
        while engine.output_silence().is_none() {
            assert!(Instant::now() < deadline, "queued request not admitted");
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        engine.abort("abort-queued".into());
        let aborted = drain_outputs(&mut queued).await;
        engine.resume();
        assert_eq!(aborted.len(), 1);
        assert!(aborted[0].new_token_ids.is_empty());
        assert_eq!(
            aborted[0].finish_reason,
            Some(EngineCoreFinishReason::Abort)
        );
        assert_eq!(aborted[0].prefill_stats, None, "{aborted:?}");
        assert!(aborted[0].events.is_none());

        let _ = drain_outputs(&mut rank.submit("warm", &prompt, 1).await).await;
        let mut running = rank.submit("abort-decode", &prompt, 50).await;
        let first = tokio::time::timeout(Duration::from_secs(10), running.next())
            .await
            .expect("first token")
            .expect("an output")
            .expect("output ok");
        assert_eq!((first.new_token_ids.len(), first.finish_reason), (1, None));
        assert_eq!(first.prefill_stats, Some(want_prefill(40, 8, 32)));
        engine.abort("abort-decode".into());
        let rest = drain_outputs(&mut running).await;
        let last_finish = rest.last().and_then(|o| o.finish_reason);
        assert_eq!(last_finish, Some(EngineCoreFinishReason::Abort));
        assert!(rest.iter().all(|o| o.prefill_stats.is_none()), "{rest:?}");
        assert!(rest.last().unwrap().events.is_none());
    }

    #[tokio::test]
    async fn an_engine_abort_mid_prefill_with_warm_cache_omits_prefill_stats() {
        use vllm::generate_response::Response as GenResp;

        let mut cfg = prefill_cfg(true);
        cfg.engine.max_batched_tokens = 16;
        cfg.engine.timing = TimingModel::Linear {
            prefill_tps: 800.0,
            decode_base_ms: 5.0,
            decode_per_req_ms: 0.0,
        };
        let warm_prompt: Vec<u32> = (401..=440).collect();
        let long_prompt: Vec<u32> = (401..=432).chain(10_001..=13_200).collect();

        let rank = RunningRank::start(cfg.clone(), 4_343).await;
        let engine = find_rank_engine("zmq:4343").await;
        let warm = drain_outputs(&mut rank.submit("warm-prefill", &warm_prompt, 1).await).await;
        assert_eq!(warm[0].prefill_stats, Some(want_prefill(40, 40, 0)));

        let mut running = rank.submit("abort-warm-prefill", &long_prompt, 4).await;
        within(
            async {
                while engine.load().num_running_reqs == 0 {
                    tokio::time::sleep(Duration::from_millis(5)).await;
                }
            },
            "warm prefill admitted",
        )
        .await;
        engine.pause();
        let cached = crate::engine::records_since(0, usize::MAX)
            .into_iter()
            .find(|r| r.worker == "zmq:4343" && r.request_id == "abort-warm-prefill")
            .expect("warm prefill record")
            .cached_tokens;
        assert_eq!(cached, 32);
        engine.abort("abort-warm-prefill".into());
        let aborted = drain_outputs(&mut running).await;
        engine.resume();
        assert_eq!(aborted.len(), 1, "{aborted:?}");
        assert!(aborted[0].new_token_ids.is_empty(), "{aborted:?}");
        assert_eq!(
            aborted[0].finish_reason,
            Some(EngineCoreFinishReason::Abort)
        );
        assert_eq!(aborted[0].prefill_stats, None, "{aborted:?}");
        assert!(aborted[0].events.is_none(), "{aborted:?}");

        let mut servicer = ServicerRank::start(cfg, 4_344).await;
        let srv_engine = find_rank_engine("zmq:4344").await;
        servicer.generate("srv-warm-1", &warm_prompt, 1).await;
        servicer.generate("srv-warm-2", &warm_prompt, 1).await;
        let cached_prefix = 32usize;
        let warm_prompts = 2 * warm_prompt.len();
        let want_before = cached_prefix as f64 / warm_prompts as f64;
        let before_rate = servicer.cache_hit_rate().await;
        assert!(
            (before_rate - want_before).abs() < 1e-6,
            "before abort: got {before_rate}, want {want_before} ({cached_prefix}/{warm_prompts})"
        );

        let mut client = servicer.client.clone();
        let req_prompt = long_prompt.clone();
        #[expect(clippy::disallowed_methods, reason = "joined before returning")]
        let call = tokio::spawn(async move {
            ServicerRank::send(&mut client, "srv-abort-warm", &req_prompt, 4).await
        });
        within(
            async {
                while srv_engine.load().num_running_reqs == 0 {
                    tokio::time::sleep(Duration::from_millis(5)).await;
                }
            },
            "servicer warm prefill admitted",
        )
        .await;
        srv_engine.pause();
        let srv_cached = crate::engine::records_since(0, usize::MAX)
            .into_iter()
            .find(|r| r.worker == "zmq:4344" && r.request_id == "srv-abort-warm")
            .expect("servicer warm prefill record")
            .cached_tokens;
        assert_eq!(srv_cached, 32);
        srv_engine.abort("srv-abort-warm".into());
        let frames = within(call, "servicer aborted stream")
            .await
            .expect("stream task");
        srv_engine.resume();
        assert_eq!(frames.len(), 1, "{frames:?}");
        let Some(GenResp::Complete(complete)) = frames[0].response.as_ref() else {
            panic!("expected Complete, got {:?}", frames[0]);
        };
        assert_eq!(complete.finish_reason, "abort");
        assert!(complete.output_ids.is_empty());
        assert_eq!(complete.prompt_tokens, long_prompt.len() as u32);
        assert_eq!(complete.cached_tokens, 0, "{complete:?}");
        let total_prompts = warm_prompts + long_prompt.len();
        let want_after = cached_prefix as f64 / total_prompts as f64;
        let after_rate = servicer.cache_hit_rate().await;
        assert!(
            (after_rate - want_after).abs() < 1e-6,
            "after abort: got {after_rate}, want {want_after} ({cached_prefix}/{total_prompts})"
        );
        servicer.shutdown().await;
    }

    fn scripted_answer(
        ids: &[u32],
        prompt: Option<u32>,
        cached: u32,
        finish: &str,
    ) -> script::Scripted {
        Answer::parse(&serde_json::json!({
            "output_ids": ids, "output_text": "", "prompt_tokens": prompt,
            "cached_tokens": cached, "finish_reason": finish,
        }))
        .expect("script")
    }

    #[test]
    fn scripted_prefill_stats_follows_realistic_computed_token_rules() {
        for (ids, prompt, cached, finish, want) in [
            (&[20][..], None, 0, "stop", Some((10, 10, 0))),
            (&[20], None, 4, "stop", Some((10, 6, 4))),
            (&[20], None, 10, "stop", Some((10, 0, 10))),
            (&[20], None, 25, "stop", Some((10, 0, 25))),
            (&[20], Some(100), 40, "stop", Some((100, 60, 40))),
            (&[20], None, 4, "abort", Some((10, 6, 4))),
            (&[20], None, 4, "error", Some((10, 6, 4))),
            (&[], None, 4, "stop", Some((10, 6, 4))),
            (&[], None, 4, "length", Some((10, 6, 4))),
            (&[], None, 4, "abort", None),
            (&[], None, 4, "error", None),
        ] {
            let answer = scripted_answer(ids, prompt, cached, finish).answer;
            let want = want.map(|(p, c, h)| want_prefill(p, c, h));
            assert_eq!(scripted_prefill_stats(&answer, 10), want);
        }
        let zero_chunks = Answer::parse(&serde_json::json!({
            "output_text": "", "chunks": [0, 0], "finish_reason": "abort",
        }))
        .expect("script")
        .answer;
        assert_eq!(scripted_prefill_stats(&zero_chunks, 10), None);
    }

    #[tokio::test]
    async fn a_scripted_rank_reports_computed_prompt_tokens_once_over_zmq() {
        use EngineCoreFinishReason as F;
        let mut cfg = test_config();
        cfg.realistic = false;
        let rank = RunningRank::start(cfg, 4_308).await;
        for (i, (ids, prompt, cached, reason, frames, finish, want)) in [
            (
                &[20, 21][..],
                Some(10),
                4,
                "abort",
                2,
                F::Abort,
                Some((10, 6, 4)),
            ),
            (&[], None, 1, "abort", 1, F::Abort, None),
            (&[], None, 1, "error", 1, F::Error, None),
            (&[], None, 1, "stop", 1, F::Stop, Some((3, 2, 1))),
            (&[], None, 1, "length", 1, F::Length, Some((3, 2, 1))),
        ]
        .into_iter()
        .enumerate()
        {
            script::enqueue(
                "zmq:4308",
                vec![scripted_answer(ids, prompt, cached, reason)],
            )
            .expect("rank");
            let out = drain_outputs(&mut rank.submit(&format!("s-{i}"), &[4, 5, 6], 0).await).await;
            let tokens: Vec<u32> = out.iter().flat_map(|o| o.new_token_ids.clone()).collect();
            let want = want.map(|(p, c, h)| want_prefill(p, c, h));
            assert_eq!(
                (out.len(), tokens.as_slice(), out[0].prefill_stats.as_ref()),
                (frames, ids, want.as_ref())
            );
            assert!(out[1..].iter().all(|o| o.prefill_stats.is_none()));
            assert_eq!(out.last().and_then(|o| o.finish_reason), Some(finish));
        }
    }

    #[tokio::test]
    async fn scripted_and_canned_ranks_stamp_batches_without_publishing_prefill_throughput() {
        let prompt: Vec<u32> = (1..=32).collect();

        let mut canned_cfg = test_config();
        canned_cfg.realistic = false;
        let mut canned_srv = ServicerRank::start(canned_cfg.clone(), 4_317).await;
        for n in 0..3 {
            canned_srv
                .generate(&format!("can-srv-{n}"), &prompt, 2)
                .await;
        }
        assert_eq!(canned_srv.prefill_throughput().await, None);
        canned_srv.shutdown().await;

        let mut scripted_srv = ServicerRank::start(test_config(), 4_318).await;
        let stalled = || {
            Answer::parse(&serde_json::json!({
                "output_ids": [10, 11], "output_text": "", "stall_ms": 20,
                "finish_reason": "stop",
            }))
            .expect("script")
        };
        script::enqueue("zmq:4318", vec![stalled(), stalled(), stalled()]).expect("rank");
        for n in 0..3 {
            scripted_srv
                .generate(&format!("scr-srv-{n}"), &prompt, 2)
                .await;
        }
        assert_eq!(scripted_srv.prefill_throughput().await, None);
        scripted_srv.shutdown().await;

        let canned = RunningRank::start(canned_cfg, 4_319).await;
        let canned_out = drain_outputs(&mut canned.submit("can-w", &prompt, 2).await).await;
        assert_eq!(canned_out.len(), 3);
        assert_positive_monotonic_stamps(&canned_out, "can-w");
        assert!(canned_out.iter().all(|o| o.events.is_none()));

        let scripted = RunningRank::start(test_config(), 4_321).await;
        script::enqueue("zmq:4321", vec![stalled()]).expect("rank");
        let scr_out = drain_outputs(&mut scripted.submit("scr-w", &prompt, 2).await).await;
        assert_eq!(scr_out.len(), 2);
        assert!(scr_out[0].prefill_stats.is_some());
        assert_positive_monotonic_stamps(&scr_out, "scr-w");
        assert!(scr_out.iter().all(|o| o.events.is_none()));

        let unencodable = Answer::parse(&serde_json::json!({
            "output_text": "needs tokenizer", "finish_reason": "stop",
        }))
        .expect("script");
        script::enqueue("zmq:4321", vec![unencodable]).expect("rank");
        let refused = drain_outputs(&mut scripted.submit("ref-w", &prompt, 2).await).await;
        assert_eq!(refused.len(), 1);
        assert_eq!(
            refused[0].finish_reason,
            Some(EngineCoreFinishReason::Error)
        );
        assert!(refused[0].prefill_stats.is_none());
        assert!(refused[0].events.is_none());
        assert_positive_monotonic_stamps(&refused, "ref-w");

        let mut prefill_role_cfg = test_config();
        prefill_role_cfg.role = Some(Role::Prefill);
        let prefill_rank = RunningRank::start(prefill_role_cfg, 4_322).await;
        let prefill_out = drain_outputs(&mut prefill_rank.submit("pf-w", &prompt, 2).await).await;
        assert_eq!(prefill_out.len(), 1);
        assert_eq!(
            prefill_out[0].finish_reason,
            Some(EngineCoreFinishReason::Stop)
        );
        assert!(prefill_out[0].prefill_stats.is_none());
        assert!(prefill_out[0].events.is_none());
        assert_positive_monotonic_stamps(&prefill_out, "pf-w");
    }

    #[tokio::test]
    async fn a_prefill_rank_declares_its_role_binds_its_bootstrap_port_and_answers_the_prompt_side_alone(
    ) {
        let dir = tempfile::tempdir().unwrap();
        let endpoint = |name: &str| format!("ipc://{}", dir.path().join(name).display());
        let (handshake, input, output) = (
            endpoint("hs.sock"),
            endpoint("in.sock"),
            endpoint("out.sock"),
        );
        let bootstrap_port = kv_zmq::alloc_non_ephemeral_port(1);
        let index: u16 = 219;
        let mut cfg = test_config();
        cfg.role = Some(Role::Prefill);
        cfg.grpc_count = 2;
        cfg.bootstrap_base_port = Some(bootstrap_port - 2 - index);
        let (rank_fut, rank_errs) =
            with_captured_errors(serve(Arc::new(cfg), handshake.clone(), u32::from(index)));
        #[expect(
            clippy::disallowed_methods,
            reason = "serve loops until the test drops its handles"
        )]
        let mut rank = tokio::spawn(rank_fut);

        let transport = handshake_watching_rank(
            &mut rank,
            &rank_errs,
            connect_handshake(&handshake, 1, &input, &output, Duration::from_secs(10)),
            "frontend handshake",
        )
        .await
        .unwrap_or_else(|e| panic!("{e}"));
        let client = EngineCoreClient::new(transport);
        let ready = &client.engines()[0].ready_response;
        assert_eq!(ready.disaggregation_role(), Some("prefill"));
        assert_eq!(
            ready.bootstrap_address(),
            Some(("127.0.0.1", bootstrap_port))
        );
        assert_eq!(ready.request_types, ["add", "abort"]);

        let mut probe = tokio::net::TcpStream::connect(("127.0.0.1", bootstrap_port))
            .await
            .expect("the bootstrap port accepts");
        let mut byte = [0u8; 1];
        assert_eq!(probe.read(&mut byte).await.expect("the acceptor closes"), 0);

        let name = format!("zmq:{index}");
        let scripted = Answer::parse(&serde_json::json!({"output_ids": [7, 8, 9]}))
            .expect("a scripted answer");
        let queued = script::enqueue(&name, vec![scripted]).expect("the rank is known");
        assert_eq!(queued["queued"].as_u64(), Some(1), "{queued}");

        let mut stream = client
            .submit(EngineCoreRequest {
                request_id: "p1".to_string(),
                prompt_token_ids: Some(vec![1, 2, 3]),
                ..Default::default()
            })
            .await
            .expect("submit");
        let first = tokio::time::timeout(Duration::from_secs(10), stream.next())
            .await
            .expect("an answer in ten seconds")
            .expect("an output")
            .expect("output ok");
        assert_eq!(
            first.finish_reason,
            Some(EngineCoreFinishReason::Stop),
            "the prompt side's completion: {first:?}"
        );
        assert!(
            first.new_token_ids.is_empty(),
            "no output tokens: {first:?}"
        );
        let state = script::status(&name).expect("the rank is known");
        assert_eq!(
            (
                state["queued"].as_u64(),
                state["hits"].as_u64(),
                state["misses"].as_u64()
            ),
            (Some(1), Some(0), Some(0)),
            "the answer stays queued and counts as no hit: {state}"
        );

        script::clear(&name).expect("the rank is known");
        let mut second = client
            .submit(EngineCoreRequest {
                request_id: "p2".to_string(),
                prompt_token_ids: Some(vec![4, 5, 6]),
                ..Default::default()
            })
            .await
            .expect("submit");
        let again = tokio::time::timeout(Duration::from_secs(10), second.next())
            .await
            .expect("an answer in ten seconds")
            .expect("an output")
            .expect("output ok");
        assert_eq!(
            again.finish_reason,
            Some(EngineCoreFinishReason::Stop),
            "the prompt side's completion: {again:?}"
        );
        let state = script::status(&name).expect("the rank is known");
        assert_eq!(
            (
                state["queued"].as_u64(),
                state["hits"].as_u64(),
                state["misses"].as_u64()
            ),
            (Some(0), Some(0), Some(0)),
            "an empty queue counts no miss on a prefill rank: {state}"
        );
    }

    fn assert_prefill_stop(out: &[EngineCoreOutput], want: PrefillStats, id: &str) {
        use EngineCoreEventType as E;
        assert_eq!(out.len(), 1, "{id}");
        assert!(out[0].new_token_ids.is_empty(), "{id}");
        assert_eq!(
            out[0].finish_reason,
            Some(EngineCoreFinishReason::Stop),
            "{id}"
        );
        assert_eq!(out[0].prefill_stats, Some(want), "{id}");
        assert_positive_monotonic_stamps(out, id);
        assert_events(&out[0], &[E::Queued, E::Scheduled], id);
    }

    #[tokio::test]
    async fn a_prefill_rank_under_prefill_engine_runs_prompts_on_its_engine_and_skips_scripts() {
        let index = 4_332;
        let name = format!("zmq:{index}");
        let rank = RunningRank::start(prefill_engine_cfg(true, 8_000.0), index).await;
        let scripted =
            Answer::parse(&serde_json::json!({"output_ids": [7, 8, 9]})).expect("script");
        assert_eq!(
            script::enqueue(&name, vec![scripted]).expect("rank")["queued"].as_u64(),
            Some(1)
        );

        let prompt: Vec<u32> = (1..=40).collect();
        let mut prev_load_at = None;
        for (id, want) in [
            ("pe-1", want_prefill(40, 40, 0)),
            ("pe-2", want_prefill(40, 8, 32)),
        ] {
            let out = drain_outputs(&mut rank.submit(id, &prompt, 1).await).await;
            assert_prefill_stop(&out, want, id);
            let (_, observed_at) = rank
                .client
                .engine_load_observation(index)
                .unwrap_or_else(|| panic!("{id}: prefill-engine terminal carries scheduler_stats"));
            if let Some(prev) = prev_load_at {
                assert!(
                    observed_at > prev,
                    "{id}: cached prefill terminal must refresh scheduler_stats"
                );
            }
            prev_load_at = Some(observed_at);
        }
        let mut off_cfg = prefill_engine_cfg(true, 8_000.0);
        off_cfg.prefill_engine = false;
        let off_rank = RunningRank::start(off_cfg, 4_337).await;
        let off = drain_outputs(&mut off_rank.submit("pe-off-load", &prompt, 1).await).await;
        assert_eq!(off.len(), 1);
        assert!(
            off_rank.client.engine_load(4_337).is_none(),
            "the short-circuit terminal carries no scheduler_stats without stated_load"
        );
        let state = script::status(&name).expect("rank");
        assert_eq!(
            (
                state["queued"].as_u64(),
                state["hits"].as_u64(),
                state["misses"].as_u64(),
            ),
            (Some(1), Some(0), Some(0)),
            "queued script untouched: {state}"
        );
        let recorded: Vec<u32> = crate::engine::records_since(0, usize::MAX)
            .into_iter()
            .filter(|record| record.worker == name)
            .map(|record| record.cached_tokens)
            .collect();
        assert_eq!(recorded, [0, 32]);
    }

    #[tokio::test]
    async fn a_prefill_engine_zmq_rank_partitions_prefix_cache_by_cache_salt() {
        let index = 4_342;
        let name = format!("zmq:{index}");
        let rank = RunningRank::start(prefill_engine_cfg(true, 8_000.0), index).await;
        let prompt: Vec<u32> = (1..=40).collect();
        for (id, salt, want) in [
            ("pe-s-a1", Some("tenant-a"), want_prefill(40, 40, 0)),
            ("pe-s-a2", Some("tenant-a"), want_prefill(40, 8, 32)),
            ("pe-s-b1", Some("tenant-b"), want_prefill(40, 40, 0)),
            ("pe-s-u1", None, want_prefill(40, 40, 0)),
            ("pe-s-u2", None, want_prefill(40, 8, 32)),
            ("pe-s-empty", Some(""), want_prefill(40, 8, 32)),
        ] {
            let out = drain_outputs(&mut rank.submit_with_salt(id, &prompt, 1, salt).await).await;
            assert_prefill_stop(&out, want, id);
        }
        let recorded: Vec<u32> = crate::engine::records_since(0, usize::MAX)
            .into_iter()
            .filter(|record| record.worker == name)
            .map(|record| record.cached_tokens)
            .collect();
        assert_eq!(recorded, [0, 32, 0, 0, 32, 32]);
    }

    #[tokio::test]
    async fn prefill_engine_zmq_edges_empty_prompt_canned_guard_and_step_overhead() {
        let empty_rank = RunningRank::start(prefill_engine_cfg(true, 8_000.0), 4_333).await;
        for (id, prompt_token_ids) in [("pe-empty", Some(Vec::new())), ("pe-absent", None)] {
            let mut stream = empty_rank
                .client
                .submit(EngineCoreRequest {
                    request_id: id.to_string(),
                    prompt_token_ids,
                    sampling_params: Some(EngineCoreSamplingParams {
                        max_tokens: 1,
                        ..Default::default()
                    }),
                    ..Default::default()
                })
                .await
                .expect("submit");
            let out = drain_outputs(&mut stream).await;
            assert_prefill_stop(&out, want_prefill(0, 0, 0), id);
        }

        let mut canned_cfg = test_config();
        canned_cfg.realistic = false;
        canned_cfg.role = Some(Role::Prefill);
        canned_cfg.prefill_engine = true;
        canned_cfg.zmq_add_delay_ms = 10_000;
        let canned_rank = RunningRank::start(canned_cfg, 4_334).await;
        let prompt: Vec<u32> = (1..=40).collect();
        let mut canned_stream = canned_rank.submit("pe-canned", &prompt, 1).await;
        let canned =
            tokio::time::timeout(Duration::from_secs(5), drain_outputs(&mut canned_stream))
                .await
                .expect("canned prefill rank short-circuits before zmq_add_delay_ms");
        assert_eq!(
            (
                canned.len(),
                canned[0].new_token_ids.is_empty(),
                canned[0].finish_reason,
                canned[0].prefill_stats.is_none(),
                canned[0].events.is_none(),
            ),
            (1, true, Some(EngineCoreFinishReason::Stop), true, true)
        );
        assert_positive_monotonic_stamps(&canned, "pe-canned");

        let mut step_cfg = prefill_engine_cfg(false, 8_000.0);
        step_cfg.zmq_step_ms = 15;
        step_cfg.engine.request_overhead_ms = 25.0;
        let step_rank = RunningRank::start(step_cfg, 4_335).await;
        let stepped = drain_outputs(&mut step_rank.submit("pe-step-ov", &prompt, 1).await).await;
        assert_prefill_stop(&stepped, want_prefill(40, 40, 0), "pe-step-ov");
    }

    #[tokio::test]
    async fn a_prefill_engine_zmq_request_ends_silently_on_a_frontend_abort_and_with_abort_on_an_engine_abort(
    ) {
        let index = 4_336;
        let dir = tempfile::tempdir().expect("tempdir");
        let ep = |n: &str| format!("ipc://{}", dir.path().join(n).display());
        let (hs, inp, out) = (ep("hs.sock"), ep("in.sock"), ep("out.sock"));
        let mut cfg = prefill_engine_cfg(false, 400.0);
        cfg.engine.max_batched_tokens = 16;
        let (stop, tasks) = spawn_ranks(Arc::new(cfg), &hs, &[index]);
        let mut transport = connect_handshake(&hs, 1, &inp, &out, Duration::from_secs(10))
            .await
            .expect("handshake");
        let engine = find_rank_engine(&format!("zmq:{index}")).await;
        let engine_id = transport.engines[0].engine_id.clone();
        let layout = VllmProtocol::read_layout(&transport.engines[0].ready_response);
        let (tx, mut batches) = mpsc::channel(8);
        #[expect(clippy::disallowed_methods, reason = "aborted before returning")]
        let output_task = tokio::spawn(run_output_loop::<VllmProtocol>(
            transport.output_socket,
            tx,
            layout,
        ));

        async fn wait_drained(engine: &Engine) {
            tokio::time::timeout(Duration::from_secs(5), async {
                while engine.in_flight() > 0
                    || engine.load().num_running_reqs > 0
                    || engine.load().num_waiting_reqs > 0
                {
                    tokio::time::sleep(Duration::from_millis(5)).await;
                }
            })
            .await
            .expect("engine clears aborted request from load");
        }

        let encode_add = |id: &str, prompt: Vec<u32>| {
            VllmProtocol::encode_add(
                &EngineCoreRequest {
                    request_id: id.to_string(),
                    prompt_token_ids: Some(prompt),
                    sampling_params: Some(EngineCoreSamplingParams {
                        max_tokens: 1,
                        ..Default::default()
                    }),
                    ..Default::default()
                },
                &layout,
            )
            .expect("encode add")
        };
        let assert_aborted = |batch: engine_zmq_client::protocol::EngineBatch<EngineCoreOutput>,
                              id: &str,
                              want_stats: Option<PrefillStats>| {
            assert_eq!(batch.outputs.len(), 1, "{id}");
            let o = &batch.outputs[0];
            assert_eq!(
                (
                    o.request_id.as_str(),
                    o.new_token_ids.is_empty(),
                    o.finish_reason,
                    o.prefill_stats.as_ref(),
                    o.events.is_none(),
                ),
                (
                    id,
                    true,
                    Some(EngineCoreFinishReason::Abort),
                    want_stats.as_ref(),
                    true,
                )
            );
        };

        for (id, prompt, running) in [
            ("pe-abort-wait", (1..=40).collect(), false),
            ("pe-abort-run", (1..=3_200).collect(), true),
        ] {
            if !running {
                engine.pause();
            }
            let (payload, aux) = encode_add(id, prompt);
            send_message(
                &mut transport.input_send,
                &engine_id,
                EngineCoreRequestType::Add.to_frame(),
                payload.into(),
                aux,
            )
            .await
            .expect("add");
            if running {
                tokio::time::timeout(Duration::from_secs(5), async {
                    while engine.load().num_running_reqs == 0 {
                        tokio::time::sleep(Duration::from_millis(5)).await;
                    }
                })
                .await
                .expect("running prefill starts");
            } else {
                wait_in_flight(&engine, 1).await;
            }
            send_message(
                &mut transport.input_send,
                &engine_id,
                EngineCoreRequestType::Abort.to_frame(),
                VllmProtocol::encode_abort(id).expect("abort").into(),
                Vec::new(),
            )
            .await
            .expect("abort");
            wait_drained(&engine).await;
            if !running {
                engine.resume();
            }
            let sentinel = format!("{id}-sentinel");
            let (payload, aux) = encode_add(&sentinel, (1..=16).collect());
            send_message(
                &mut transport.input_send,
                &engine_id,
                EngineCoreRequestType::Add.to_frame(),
                payload.into(),
                aux,
            )
            .await
            .expect("sentinel add");
            let batch = tokio::time::timeout(Duration::from_secs(5), batches.recv())
                .await
                .expect("sentinel batch")
                .expect("open")
                .expect("batch");
            assert_eq!(batch.outputs.len(), 1, "{id}: {:?}", batch.outputs);
            assert_eq!(batch.outputs[0].request_id.as_str(), sentinel);
            assert_eq!(
                batch.outputs[0].finish_reason,
                Some(EngineCoreFinishReason::Stop)
            );
            assert!(batch.finished_request_ids.is_empty());
        }

        engine.pause();
        let (payload, aux) = encode_add("pe-engine-abort", (1..=40).collect());
        send_message(
            &mut transport.input_send,
            &engine_id,
            EngineCoreRequestType::Add.to_frame(),
            payload.into(),
            aux,
        )
        .await
        .expect("add engine-aborted");
        wait_in_flight(&engine, 1).await;
        engine.abort("pe-engine-abort".into());
        let eng_batch = tokio::time::timeout(Duration::from_secs(5), batches.recv())
            .await
            .expect("engine abort batch")
            .expect("open")
            .expect("batch");
        engine.resume();
        assert_aborted(eng_batch, "pe-engine-abort", None);
        wait_drained(&engine).await;
        assert!(batches.try_recv().is_err(), "no extra terminal output");

        output_task.abort();
        let _ = stop.send(true);
        tasks.iter().for_each(tokio::task::JoinHandle::abort);
    }

    type RawBatch = engine_zmq_client::protocol::EngineBatch<EngineCoreOutput>;

    async fn within<T>(fut: impl Future<Output = T>, tag: &str) -> T {
        tokio::time::timeout(Duration::from_secs(10), fut)
            .await
            .unwrap_or_else(|_| panic!("{tag}: timed out after 10s"))
    }

    struct RawRank {
        _dir: tempfile::TempDir,
        input: zeromq::RouterSendHalf,
        engine_id: EngineId,
        layout: VllmLayout,
        batches: mpsc::Receiver<engine_zmq_client::Result<RawBatch>>,
        output_task: tokio::task::JoinHandle<()>,
        stop: watch::Sender<bool>,
        tasks: Vec<tokio::task::JoinHandle<()>>,
    }

    impl Drop for RawRank {
        fn drop(&mut self) {
            self.output_task.abort();
            let _ = self.stop.send(true);
            self.tasks.iter().for_each(tokio::task::JoinHandle::abort);
        }
    }

    impl RawRank {
        async fn start(cfg: Config, index: u32) -> Self {
            let dir = tempfile::tempdir().expect("tempdir");
            let ep = |n: &str| format!("ipc://{}", dir.path().join(n).display());
            let (hs, inp, out) = (ep("hs.sock"), ep("in.sock"), ep("out.sock"));
            let (stop, tasks) = spawn_ranks(Arc::new(cfg), &hs, &[index]);
            let transport = connect_handshake(&hs, 1, &inp, &out, Duration::from_secs(10))
                .await
                .expect("handshake");
            let engine_id = transport.engines[0].engine_id.clone();
            let layout = VllmProtocol::read_layout(&transport.engines[0].ready_response);
            let (tx, batches) = mpsc::channel(256);
            #[expect(clippy::disallowed_methods, reason = "aborted on Drop")]
            let output_task = tokio::spawn(run_output_loop::<VllmProtocol>(
                transport.output_socket,
                tx,
                layout,
            ));
            Self {
                _dir: dir,
                input: transport.input_send,
                engine_id,
                layout,
                batches,
                output_task,
                stop,
                tasks,
            }
        }

        async fn start_with_init(
            cfg: Config,
            index: u32,
            coordinator_output: Option<&str>,
            external_lb: Option<bool>,
        ) -> (Self, oneshot::Receiver<()>) {
            use engine_zmq_client::{
                codec::{decode_msgpack, encode_msgpack},
                protocol::handshake::ReadyMessage,
            };
            use zeromq::{
                prelude::{Socket, SocketRecv, SocketSend},
                PullSocket, RouterSocket, ZmqMessage,
            };

            let dir = tempfile::tempdir().expect("tempdir");
            let ep = |n: &str| format!("ipc://{}", dir.path().join(n).display());
            let (mut in_sock, mut out_sock, mut hs_sock) =
                (RouterSocket::new(), PullSocket::new(), RouterSocket::new());
            let in_addr = within(in_sock.bind(&ep("in.sock")), "in")
                .await
                .expect("in")
                .to_string();
            let out_addr = within(out_sock.bind(&ep("out.sock")), "out")
                .await
                .expect("out")
                .to_string();
            let hs = ep("hs.sock");
            within(hs_sock.bind(&hs), "hs").await.expect("hs");

            let (stop, mut stop_rx) = watch::channel(false);
            let (stopping_tx, stopping_rx) = oneshot::channel();
            #[expect(clippy::disallowed_methods, reason = "aborted on Drop")]
            let task = tokio::spawn(serve_until(Arc::new(cfg), hs, index, async move {
                let _ = stop_rx.wait_for(|done| *done).await;
                let _ = stopping_tx.send(());
            }));

            let engine_id = EngineId::from_engine_index(index);
            let status = |f: &[u8]| decode_msgpack::<ReadyMessage>(f).expect("status").status;
            let hello = within(hs_sock.recv(), "HELLO")
                .await
                .expect("HELLO")
                .into_vec();
            assert_eq!(hello[0], engine_id.to_frame());
            assert_eq!(status(&hello[1]).as_deref(), Some("HELLO"));

            let init = init_message(
                vec![in_addr],
                vec![out_addr],
                None,
                coordinator_output,
                external_lb,
            );
            let mut init_msg = ZmqMessage::from(engine_id.to_frame());
            init_msg.push_back(encode_msgpack(&init).expect("INIT").into());
            within(hs_sock.send(init_msg), "INIT").await.expect("INIT");

            let ready = within(hs_sock.recv(), "READY")
                .await
                .expect("READY")
                .into_vec();
            assert_eq!(status(&ready[1]).as_deref(), Some("READY"));
            let reg = within(in_sock.recv(), "reg").await.expect("reg").into_vec();
            let ready_response: EngineCoreReadyResponse = decode_msgpack(&reg[1]).expect("ready");
            let (input, _) = in_sock.split();
            let layout = VllmProtocol::read_layout(&ready_response);
            let (tx, batches) = mpsc::channel(256);
            #[expect(clippy::disallowed_methods, reason = "aborted on Drop")]
            let output_task = tokio::spawn(run_output_loop::<VllmProtocol>(out_sock, tx, layout));
            let rank = Self {
                _dir: dir,
                input,
                engine_id,
                layout,
                batches,
                output_task,
                stop,
                tasks: vec![task],
            };
            (rank, stopping_rx)
        }

        async fn finish_request(&mut self, id: &str, prompt: &[u32], max_tokens: u32) -> RawBatch {
            within(self.add(id, prompt, max_tokens), "add").await;
            loop {
                let batch = self.recv_batch().await;
                if batch
                    .outputs
                    .iter()
                    .any(|o| o.request_id.as_str() == id && o.finished())
                {
                    return batch;
                }
                assert!(
                    batch.finished_request_ids.is_empty(),
                    "{id}: {:?}",
                    batch.finished_request_ids
                );
            }
        }

        async fn add(&mut self, id: &str, prompt: &[u32], max_tokens: u32) {
            self.add_with_logprobs(id, prompt, max_tokens, None).await;
        }

        async fn add_with_logprobs(
            &mut self,
            id: &str,
            prompt: &[u32],
            max_tokens: u32,
            logprobs: Option<i32>,
        ) {
            send_raw_add_with_logprobs(
                &mut self.input,
                &self.engine_id,
                &self.layout,
                id,
                prompt,
                max_tokens,
                logprobs,
            )
            .await;
        }

        async fn abort(&mut self, ids: &[&str]) {
            let payload = rmp_serde::to_vec(ids).expect("encode abort");
            send_message(
                &mut self.input,
                &self.engine_id,
                EngineCoreRequestType::Abort.to_frame(),
                payload.into(),
                Vec::new(),
            )
            .await
            .expect("send abort");
        }

        async fn recv_batch(&mut self) -> RawBatch {
            tokio::time::timeout(Duration::from_secs(10), self.batches.recv())
                .await
                .expect("batch within 10s")
                .expect("output loop open")
                .expect("batch ok")
        }

        async fn probe_utility(&mut self, call_id: i64, method: &str) {
            let (frame, payload) = VllmProtocol::encode_utility(call_id, method, &[])
                .expect("encode utility")
                .expect("vllm utility supported");
            send_message(
                &mut self.input,
                &self.engine_id,
                frame,
                payload.into(),
                Vec::new(),
            )
            .await
            .expect("send utility");
            let batch = self.recv_batch().await;
            assert!(
                batch.outputs.is_empty() && batch.finished_request_ids.is_empty(),
                "{method}: unexpected request output before utility reply: outputs={:?} finished={:?}",
                batch.outputs,
                batch.finished_request_ids
            );
            let reply = batch.utility.expect("utility reply");
            assert_eq!(reply.call_id, call_id, "{method}: mismatched call_id");
            assert!(
                matches!(reply.outcome, Err(ref msg) if msg.contains("no such method")),
                "{method}: unexpected utility outcome: {:?}",
                reply.outcome
            );
        }

        async fn finish_sentinel(&mut self, id: &str, prompt: &[u32]) -> Vec<RawBatch> {
            self.add(id, prompt, 1).await;
            let mut seen = Vec::new();
            loop {
                let batch = self.recv_batch().await;
                let done = batch
                    .outputs
                    .iter()
                    .any(|o| o.request_id.as_str() == id && o.finished())
                    || batch.finished_request_ids.iter().any(|f| f.as_str() == id);
                seen.push(batch);
                if done {
                    return seen;
                }
            }
        }

        async fn drain_shutdown(mut self) {
            let _ = self.stop.send(true);
            for task in self.tasks.drain(..) {
                tokio::time::timeout(Duration::from_secs(5), task)
                    .await
                    .expect("rank drains cancelled forwarders promptly")
                    .expect("rank task ok");
            }
        }
    }

    async fn wait_engine_idle(engine: &Engine) {
        let settled = tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                let load = engine.load();
                if engine.in_flight() == 0
                    && load.num_running_reqs == 0
                    && load.num_waiting_reqs == 0
                    && load.num_used_tokens == 0
                {
                    return;
                }
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await;
        if settled.is_err() {
            let load = engine.load();
            panic!(
                "engine did not clear aborted request: in_flight={} running={} waiting={} used_tokens={}",
                engine.in_flight(),
                load.num_running_reqs,
                load.num_waiting_reqs,
                load.num_used_tokens,
            );
        }
    }

    fn assert_only_id(batches: &[RawBatch], want: &str, tag: &str) {
        for batch in batches {
            for output in &batch.outputs {
                assert_eq!(output.request_id.as_str(), want, "{tag}: {output:?}");
            }
            for finished in &batch.finished_request_ids {
                assert_eq!(
                    finished.as_str(),
                    want,
                    "{tag}: {:?}",
                    batch.finished_request_ids
                );
            }
        }
    }

    fn linear_cfg(prefix_cache: bool, decode_base_ms: f64) -> Config {
        let mut cfg = prefill_cfg(prefix_cache);
        cfg.engine.timing = TimingModel::Linear {
            prefill_tps: 100_000.0,
            decode_base_ms,
            decode_per_req_ms: 0.0,
        };
        cfg
    }

    /// `start` keeps the input's send half and gives the output socket to a task; the rest of the
    /// transport is dropped as it returns. zeromq's own close warns where its unlink finds no file.
    #[cfg(unix)]
    #[tokio::test]
    async fn a_raw_ranks_socket_paths_last_as_long_as_its_sockets_and_go_without_a_warning() {
        use std::{io::Write, os::unix::net::UnixStream, sync::Mutex};

        use tracing_subscriber::util::SubscriberInitExt;
        use zeromq::{prelude::Socket, PullSocket};

        #[derive(Clone, Default)]
        struct Logged(Arc<Mutex<Vec<u8>>>);
        impl Write for Logged {
            fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
                self.0.lock().unwrap().write(bytes)
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        let logged = Logged::default();
        let writer = logged.clone();
        let _default = tracing_subscriber::fmt()
            .with_ansi(false)
            .with_writer(move || writer.clone())
            .set_default();
        let unlink_warnings = || {
            let bytes = logged.0.lock().unwrap();
            let text = String::from_utf8_lossy(&bytes);
            text.matches("Could not delete unix socket").count()
        };

        let mut rank = RawRank::start(linear_cfg(true, 5.0), 4_349).await;
        let dir = rank._dir.path().to_path_buf();
        let visible_and_sides = || {
            let mut visible = Vec::new();
            let mut sides = 0_usize;
            for entry in std::fs::read_dir(&dir).unwrap() {
                let name = entry.unwrap().file_name().into_string().unwrap();
                if name.starts_with(".smg-") {
                    sides += 1;
                } else {
                    visible.push(name);
                }
            }
            visible.sort();
            (visible, sides)
        };
        let become_state = |want: &'static [&'static str], want_sides: usize| async move {
            let want: Vec<String> = want.iter().map(|name| (*name).to_string()).collect();
            while visible_and_sides() != (want.clone(), want_sides) {
                tokio::task::yield_now().await;
            }
        };
        within(become_state(&["in.sock", "out.sock"], 2), "both paths").await;
        for name in ["in.sock", "out.sock"] {
            UnixStream::connect(rank._dir.path().join(name)).expect("a path of a live rank");
        }
        rank.finish_request("after-start", &[1, 2, 3], 1).await;

        rank.output_task.abort();
        within(become_state(&["in.sock"], 1), "the input's path alone").await;
        assert_eq!(unlink_warnings(), 0);

        let plain = rank._dir.path().join("plain.sock");
        let mut socket = PullSocket::new();
        let address = format!("ipc://{}", plain.display());
        socket.bind(&address).await.expect("a plain bind");
        std::fs::remove_file(&plain).unwrap();
        socket.close().await;
        assert_eq!(unlink_warnings(), 1, "the log holds zeromq's warnings");
    }

    #[tokio::test]
    async fn frontend_abort_of_paused_waiting_request_drains_engine_silently() {
        let index = 4_350;
        let mut rank = RawRank::start(linear_cfg(true, 5.0), index).await;
        let engine = find_rank_engine(&format!("zmq:{index}")).await;
        let prompt: Vec<u32> = (1..=40).collect();

        engine.pause();
        rank.add("wait-1", &prompt, 4).await;
        wait_in_flight(&engine, 1).await;
        assert!(engine.output_silence().is_some());

        rank.abort(&["wait-1"]).await;
        wait_engine_idle(&engine).await;
        assert_eq!(engine.load().num_waiting_reqs, 0);
        assert!(engine.output_silence().is_none());
        engine.resume();

        let seen = rank.finish_sentinel("sentinel-wait", &prompt).await;
        assert_only_id(&seen, "sentinel-wait", "paused waiting");
    }

    #[tokio::test]
    async fn frontend_abort_of_paused_running_request_frees_blocks_preserves_cache_and_stays_silent(
    ) {
        let index = 4_351;
        let mut rank = RawRank::start(linear_cfg(true, 400.0), index).await;
        let engine = find_rank_engine(&format!("zmq:{index}")).await;
        let prompt: Vec<u32> = (1..=40).collect();

        rank.add("run-1", &prompt, 20).await;
        let first = rank.recv_batch().await;
        assert_eq!(first.outputs.len(), 1);
        assert_eq!(first.outputs[0].request_id.as_str(), "run-1");
        assert_eq!(first.outputs[0].finish_reason, None);

        engine.pause();
        let before = engine.load();
        assert_eq!(before.num_running_reqs, 1);
        assert!(before.num_used_tokens > 0);

        rank.abort(&["run-1"]).await;
        wait_engine_idle(&engine).await;
        engine.resume();

        let seen = rank.finish_sentinel("sentinel-run", &prompt).await;
        assert_only_id(&seen, "sentinel-run", "paused running");
        let sentinel_first = seen
            .iter()
            .flat_map(|b| &b.outputs)
            .next()
            .expect("sentinel first output");
        assert_eq!(
            sentinel_first.prefill_stats,
            Some(want_prefill(40, 8, 32)),
            "cached prefix blocks stay reusable after abort"
        );
    }

    #[tokio::test]
    async fn frontend_abort_after_normal_finish_is_silent() {
        let index = 4_352;
        let mut rank = RawRank::start(linear_cfg(false, 1.0), index).await;
        let prompt: Vec<u32> = (1..=16).collect();

        rank.add("done-1", &prompt, 2).await;
        let mut terminals = Vec::new();
        loop {
            let batch = rank.recv_batch().await;
            for output in &batch.outputs {
                assert_eq!(output.request_id.as_str(), "done-1");
                if let Some(reason) = output.finish_reason {
                    terminals.push(reason);
                }
            }
            if !terminals.is_empty() {
                break;
            }
        }
        assert_eq!(terminals, [EngineCoreFinishReason::Length]);

        rank.abort(&["done-1"]).await;
        rank.abort(&["done-1"]).await;
        let seen = rank.finish_sentinel("sentinel-done", &prompt).await;
        assert_only_id(&seen, "sentinel-done", "after normal finish");
    }

    #[tokio::test]
    async fn batched_frontend_abort_clears_live_requests_and_ignores_finished_unknown_and_duplicate_ids(
    ) {
        let index = 4_353;
        let mut cfg = linear_cfg(false, 400.0);
        cfg.engine.max_running = 1;
        let mut rank = RawRank::start(cfg, index).await;
        let engine = find_rank_engine(&format!("zmq:{index}")).await;
        let prompt: Vec<u32> = (1..=16).collect();

        let fin = rank.finish_sentinel("fin", &prompt).await;
        assert_only_id(&fin, "fin", "pre-finished request");

        engine.pause();
        rank.add("run", &prompt, 20).await;
        wait_in_flight(&engine, 1).await;
        rank.add("wait", &prompt, 4).await;
        wait_in_flight(&engine, 2).await;
        engine.resume();

        let first = rank.recv_batch().await;
        assert_eq!(first.outputs[0].request_id.as_str(), "run");
        assert_eq!(
            (
                engine.load().num_running_reqs,
                engine.load().num_waiting_reqs
            ),
            (1, 1)
        );

        rank.abort(&["run", "wait", "fin", "unknown", "run"]).await;
        wait_engine_idle(&engine).await;

        let seen = rank.finish_sentinel("sentinel-mix", &prompt).await;
        assert_only_id(&seen, "sentinel-mix", "mixed abort frame");
    }

    #[tokio::test]
    async fn frontend_abort_during_add_delay_never_submits_to_engine() {
        let index = 4_354;
        let name = format!("zmq:{index}");
        let mut cfg = linear_cfg(false, 1.0);
        cfg.zmq_add_delay_ms = 150;
        let mut rank = RawRank::start(cfg, index).await;
        let engine = find_rank_engine(&name).await;
        let prompt: Vec<u32> = (1..=16).collect();

        rank.add("delayed-1", &prompt, 4).await;
        rank.abort(&["delayed-1"]).await;

        let seen = rank.finish_sentinel("sentinel-delay", &prompt).await;
        assert_only_id(&seen, "sentinel-delay", "abort during add delay");
        wait_engine_idle(&engine).await;

        let admitted: Vec<String> = crate::engine::records_since(0, usize::MAX)
            .into_iter()
            .filter(|record| record.worker == name)
            .map(|record| record.request_id)
            .collect();
        assert_eq!(
            admitted,
            ["sentinel-delay"],
            "aborted delayed request must never reach the engine"
        );
    }

    #[tokio::test]
    async fn frontend_abort_in_stepped_mode_drops_queued_tokens_while_peer_completes() {
        let index = 4_355;
        let mut cfg = linear_cfg(false, 1.0);
        cfg.zmq_step_ms = 120;
        let mut rank = RawRank::start(cfg, index).await;
        let engine = find_rank_engine(&format!("zmq:{index}")).await;
        let prompt: Vec<u32> = (1..=16).collect();

        rank.add("step-abort", &prompt, 20).await;
        rank.add("step-keep", &prompt, 6).await;

        let first = rank.recv_batch().await;
        assert!(
            first
                .outputs
                .iter()
                .any(|o| o.request_id.as_str() == "step-abort" && !o.finished()),
            "first step carries an early token of step-abort: {:?}",
            first.outputs
        );
        wait_engine_idle(&engine).await;

        let mut keep_tokens: usize = first
            .outputs
            .iter()
            .filter(|o| o.request_id.as_str() == "step-keep")
            .map(|o| o.new_token_ids.len())
            .sum();
        let mut keep_done = first
            .outputs
            .iter()
            .any(|o| o.request_id.as_str() == "step-keep" && o.finished());

        rank.abort(&["step-abort"]).await;
        rank.add("sentinel-step", &prompt, 1).await;
        let mut sentinel_done = false;
        while !(keep_done && sentinel_done) {
            let batch = rank.recv_batch().await;
            for output in &batch.outputs {
                assert_ne!(
                    output.request_id.as_str(),
                    "step-abort",
                    "queued output of aborted request leaked: {:?}",
                    batch.outputs
                );
                if output.request_id.as_str() == "step-keep" {
                    keep_tokens += output.new_token_ids.len();
                    if output.finish_reason == Some(EngineCoreFinishReason::Length) {
                        keep_done = true;
                    }
                }
                if output.request_id.as_str() == "sentinel-step" && output.finished() {
                    sentinel_done = true;
                }
            }
            assert!(
                !batch
                    .finished_request_ids
                    .iter()
                    .any(|f| f.as_str() == "step-abort"),
                "aborted request appeared in finished_requests: {:?}",
                batch.finished_request_ids
            );
        }
        assert_eq!(keep_tokens, 6, "peer request delivered every token");
    }

    #[tokio::test]
    async fn frontend_abort_of_scripted_and_canned_requests_clears_open_requests_silently() {
        let prompt: Vec<u32> = (1..=16).collect();

        let scr_index = 4_356;
        let scr_name = format!("zmq:{scr_index}");
        let mut scr_rank = RawRank::start(linear_cfg(false, 1.0), scr_index).await;
        let scr_engine = find_rank_engine(&scr_name).await;
        let slow_script = Answer::parse(&serde_json::json!({
            "output_ids": [10, 11, 12],
            "output_text": "",
            "delay_ms": 60_000,
            "finish_reason": "stop",
        }))
        .expect("script");
        script::enqueue(&scr_name, vec![slow_script]).expect("rank");
        scr_rank.add("scr-1", &prompt, 4).await;
        let first = scr_rank.recv_batch().await;
        assert_eq!(first.outputs[0].request_id.as_str(), "scr-1");
        assert_eq!(first.outputs[0].new_token_ids, [10]);
        scr_rank.abort(&["scr-1"]).await;
        let seen = scr_rank.finish_sentinel("sentinel-scr", &prompt).await;
        assert_only_id(&seen, "sentinel-scr", "scripted abort");
        assert_eq!(scr_engine.in_flight(), 0);
        scr_rank.drain_shutdown().await;

        let can_index = 4_357;
        let can_name = format!("zmq:{can_index}");
        let mut can_cfg = test_config();
        can_cfg.realistic = false;
        can_cfg.gen_delay = Duration::from_secs(60);
        let mut can_rank = RawRank::start(can_cfg, can_index).await;
        stated_load::replace(&can_name, Some(serde_json::json!({"token_usage": 0.25})))
            .expect("statement")
            .expect("rank known");

        let canned_script = Answer::parse(&serde_json::json!({
            "output_ids": [20, 21],
            "output_text": "",
            "delay_ms": 60_000,
            "finish_reason": "stop",
        }))
        .expect("script");
        script::enqueue(&can_name, vec![canned_script]).expect("rank");
        can_rank.add("can-scr", &prompt, 4).await;
        let first = can_rank.recv_batch().await;
        assert_eq!(first.outputs[0].request_id.as_str(), "can-scr");
        assert_eq!(first.load.expect("stated load").num_running, 1);
        can_rank.abort(&["can-scr"]).await;

        let sentinel_prompt: Vec<u32> = (435_701..=435_716).collect();
        let instant_sentinel = Answer::parse(&serde_json::json!({
            "input_ids": sentinel_prompt,
            "output_ids": [99],
            "output_text": "",
            "finish_reason": "stop",
        }))
        .expect("script");
        script::enqueue(&can_name, vec![instant_sentinel]).expect("rank");
        can_rank.add("can-gen", &prompt, 4).await;
        can_rank.abort(&["can-gen"]).await;

        let seen = can_rank
            .finish_sentinel("sentinel-can", &sentinel_prompt)
            .await;
        assert_only_id(&seen, "sentinel-can", "canned abort");
        assert_eq!(
            seen[0].load.expect("stated load").num_running,
            1,
            "aborted scripted and canned requests left OpenRequests"
        );
        can_rank.drain_shutdown().await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn frontend_abort_racing_with_completion_emits_at_most_one_normal_terminal() {
        let prompt: Vec<u32> = (1..=16).collect();
        for (index, step_ms, rounds) in [(4_358, 0, 240), (4_359, 2, 60)] {
            let mut cfg = linear_cfg(false, 0.0);
            cfg.engine.timing = TimingModel::Linear {
                prefill_tps: 1e9,
                decode_base_ms: 0.0,
                decode_per_req_ms: 0.0,
            };
            cfg.zmq_step_ms = step_ms;
            let mut rank = RawRank::start(cfg, index).await;
            let engine = find_rank_engine(&format!("zmq:{index}")).await;

            for round in 0..rounds {
                let id = format!("race-{index}-{round}");
                let sentinel = format!("sent-{index}-{round}");
                let mut seen = Vec::new();
                match round % 3 {
                    0 => {
                        rank.add(&id, &prompt, 1).await;
                        seen.push(rank.recv_batch().await);
                        rank.abort(&[&id]).await;
                    }
                    1 => {
                        rank.add(&id, &prompt, 2).await;
                        rank.abort(&[&id]).await;
                    }
                    _ => {
                        rank.add(&id, &prompt, 2).await;
                        seen.push(rank.recv_batch().await);
                        rank.abort(&[&id]).await;
                    }
                }
                seen.extend(rank.finish_sentinel(&sentinel, &prompt).await);

                let mut terminals = Vec::new();
                let mut finished_mentions = 0usize;
                let mut sentinel_started = false;
                for batch in &seen {
                    let has_sentinel = batch
                        .outputs
                        .iter()
                        .any(|o| o.request_id.as_str() == sentinel);
                    if has_sentinel {
                        sentinel_started = true;
                    }
                    let mut batch_has_terminal = false;
                    for output in &batch.outputs {
                        let rid = output.request_id.as_str();
                        assert!(
                            rid == id || rid == sentinel,
                            "round {round} (step={step_ms}): stray output from another round: {:?}",
                            batch.outputs
                        );
                        if rid == id {
                            assert!(
                                !sentinel_started,
                                "round {round} (step={step_ms}): late output after sentinel: {:?}",
                                batch.outputs
                            );
                            if let Some(reason) = output.finish_reason {
                                terminals.push(reason);
                                batch_has_terminal = true;
                            }
                        }
                    }
                    let mut fin_count = 0usize;
                    for finished in &batch.finished_request_ids {
                        let rid = finished.as_str();
                        assert!(
                            rid == id || rid == sentinel,
                            "round {round} (step={step_ms}): stray finished_requests from another round: {:?}",
                            batch.finished_request_ids
                        );
                        if rid == id {
                            fin_count += 1;
                        }
                    }
                    if fin_count > 0 {
                        assert!(
                            !sentinel_started,
                            "round {round} (step={step_ms}): late finished_requests after sentinel: {:?}",
                            batch.finished_request_ids
                        );
                        assert!(
                            batch_has_terminal,
                            "round {round} (step={step_ms}): finished_requests without terminal output: {:?}",
                            batch.finished_request_ids
                        );
                        finished_mentions += fin_count;
                    }
                }
                assert!(
                    terminals.is_empty() || terminals == [EngineCoreFinishReason::Length],
                    "round {round} (step={step_ms}): unexpected terminals {terminals:?}"
                );
                assert_eq!(
                    finished_mentions,
                    0,
                    "round {round} (step={step_ms}): no coordinator in handshake, finished_requests must be empty"
                );
            }
            wait_engine_idle(&engine).await;
            let final_id = format!("final-{index}");
            let final_seen = rank.finish_sentinel(&final_id, &prompt).await;
            assert_only_id(&final_seen, &final_id, "final race drain");
            assert!(
                rank.batches.try_recv().is_err(),
                "no trailing batch after final sentinel drain"
            );
        }
    }

    #[tokio::test]
    async fn frontend_abort_after_delayed_submit_drains_paused_engine_silently() {
        let index = 4_360;
        let mut cfg = linear_cfg(false, 5.0);
        cfg.zmq_add_delay_ms = 30;
        let mut rank = RawRank::start(cfg, index).await;
        let engine = find_rank_engine(&format!("zmq:{index}")).await;
        let prompt: Vec<u32> = (1..=16).collect();

        engine.pause();
        rank.add("delayed-submitted", &prompt, 4).await;
        wait_in_flight(&engine, 1).await;

        rank.abort(&["delayed-submitted"]).await;
        wait_engine_idle(&engine).await;
        engine.resume();

        let seen = rank.finish_sentinel("sentinel-delayed-sub", &prompt).await;
        assert_only_id(&seen, "sentinel-delayed-sub", "post-delay abort");
    }

    #[tokio::test]
    async fn frontend_abort_in_lockstep_group_drops_work_and_parks_with_wave_complete() {
        let dir = tempfile::tempdir().expect("tempdir");
        let client = lockstep_pair(&dir, 4_361, 40, 0).await;
        let engine = find_rank_engine("zmq:4361").await;

        engine.pause();
        let stream = client
            .submit(EngineCoreRequest {
                request_id: "lockstep-abort".to_string(),
                prompt_token_ids: Some(vec![1, 2, 3]),
                data_parallel_rank: Some(4_361),
                ..Default::default()
            })
            .await
            .expect("submit");
        wait_in_flight(&engine, 1).await;

        drop(stream);
        wait_engine_idle(&engine).await;
        engine.resume();

        for name in ["zmq:4361", "zmq:4362"] {
            assert_eq!(
                at_rest(name, 1).await,
                (1, 1, 2),
                "{name} parked after abort"
            );
        }
        assert_eq!(
            rank_output_counts("zmq:4361").expect("counts").read(),
            (0, 0),
            "aborted lockstep request pushed no output batch"
        );
        for index in [4_361, 4_362] {
            client
                .call_utility(
                    &EngineId::from_engine_index(index),
                    "reset_prefix_cache",
                    Vec::new(),
                    Duration::from_secs(5),
                )
                .await
                .expect("utility reply arrives after WaveComplete");
        }

        assert_eq!(prompt(&client, "after-lockstep-abort", 4_361).await, 4);
        for name in ["zmq:4361", "zmq:4362"] {
            assert_eq!(
                at_rest(name, 2).await,
                (2, 2, 4),
                "{name} served and parked after follow-up prompt"
            );
        }
    }

    #[test]
    fn reset_prefix_cache_arg_parser_follows_python_truthiness_and_arity() {
        use OpaqueValue as V;
        let single = [
            (V::Nil, false),
            (false.into(), false),
            (true.into(), true),
            (0i64.into(), false),
            (0u64.into(), false),
            (1i64.into(), true),
            ((-1i64).into(), true),
            (u64::MAX.into(), true),
            (0.0f32.into(), false),
            ((-0.0f32).into(), false),
            (0.5f32.into(), true),
            (f32::NAN.into(), true),
            (0.0f64.into(), false),
            ((-0.0f64).into(), false),
            ((-1.5f64).into(), true),
            (f64::NAN.into(), true),
            ("".into(), false),
            ("false".into(), true),
            (V::Binary(vec![]), false),
            (V::Binary(vec![0]), true),
            (V::Array(vec![]), false),
            (V::Array(vec![false.into()]), true),
            (V::Map(vec![]), false),
            (V::Map(vec![(0.into(), false.into())]), true),
            (V::Ext(1, vec![]), true),
        ];
        assert_eq!(parse_reset_prefix_cache_args(&[]), Ok((false, false)));
        for (v, want) in single {
            assert_eq!(
                parse_reset_prefix_cache_args(std::slice::from_ref(&v)),
                Ok((want, false)),
                "{v:?}"
            );
        }
        assert_eq!(
            parse_reset_prefix_cache_args(&[0.into(), "yes".into()]),
            Ok((false, true))
        );
        assert_eq!(
            parse_reset_prefix_cache_args(&[V::Array(vec![1.into()]), V::Nil]),
            Ok((true, false))
        );
        let err =
            parse_reset_prefix_cache_args(&[false.into(), false.into(), false.into()]).unwrap_err();
        assert!(err.contains("reset_prefix_cache"), "{err}");
    }

    struct ResetRank {
        _dir: tempfile::TempDir,
        client: EngineCoreClient,
        engine: Engine,
        dealer: zeromq::DealerSocket,
        stop: Option<oneshot::Sender<()>>,
        task: Option<tokio::task::JoinHandle<()>>,
        eid: EngineId,
    }

    impl ResetRank {
        async fn start(index: u32, decode_base_ms: f64) -> Self {
            use zeromq::prelude::Socket;
            let dir = tempfile::tempdir().expect("tempdir");
            let ep = |n: &str| format!("ipc://{}", dir.path().join(n).display());
            let (hs, inp, out) = (ep("hs.sock"), ep("in.sock"), ep("out.sock"));
            let bound = kv_zmq::bind_ephemeral(true).await.expect("kv bind");
            let replay_ep = bound.replay_endpoint().expect("replay").to_string();
            let kv_cfg = kv_zmq::KvZmqConfig {
                dp_rank: Some(index as i32),
                wire: kv_zmq::Wire::Vllm,
                ..kv_zmq::KvZmqConfig::default()
            };
            let mut cfg = linear_cfg(true, decode_base_ms);
            (cfg.zmq_count, cfg.engine.block_size) = (1, 16);
            let (stop_tx, stop_rx) = oneshot::channel::<()>();
            #[expect(
                clippy::disallowed_methods,
                reason = "test stops and joins the rank task"
            )]
            let task = tokio::spawn(serve_until_with_kv(
                Arc::new(cfg),
                hs.clone(),
                index,
                Some((kv_cfg, bound)),
                async move {
                    let _ = stop_rx.await;
                },
            ));
            let t = connect_handshake(&hs, 1, &inp, &out, Duration::from_secs(10))
                .await
                .expect("hs");
            let engine = find_rank_engine(&format!("zmq:{index}")).await;
            let mut dealer = zeromq::DealerSocket::new();
            dealer.connect(&replay_ep).await.expect("dealer");
            Self {
                _dir: dir,
                client: EngineCoreClient::new(t),
                engine,
                dealer,
                stop: Some(stop_tx),
                task: Some(task),
                eid: EngineId::from_engine_index(index),
            }
        }

        async fn submit(&self, id: &str, prompt: &[u32], max: u32) -> EngineCoreStream {
            self.client
                .submit(EngineCoreRequest {
                    request_id: id.into(),
                    prompt_token_ids: Some(prompt.to_vec()),
                    sampling_params: Some(EngineCoreSamplingParams {
                        max_tokens: max,
                        ..Default::default()
                    }),
                    ..Default::default()
                })
                .await
                .expect("submit")
        }

        async fn cached_for(&self, id: &str, prompt: &[u32]) -> Option<u32> {
            let mut s = self.submit(id, prompt, 1).await;
            let out = drain_outputs(&mut s).await;
            wait_engine_idle(&self.engine).await;
            out[0].prefill_stats.as_ref().map(|s| s.num_cached_tokens)
        }

        async fn call_reset(
            &self,
            args: Vec<OpaqueValue>,
        ) -> engine_zmq_client::Result<OpaqueValue> {
            self.client
                .call_utility(
                    &self.eid,
                    "reset_prefix_cache",
                    args,
                    Duration::from_secs(5),
                )
                .await
        }

        async fn cleared_seq(&mut self) -> Option<u64> {
            use engine_servicer::kv_wire::{WireBatch, WireEvent};
            use zeromq::{
                prelude::{SocketRecv, SocketSend},
                ZmqMessage,
            };
            let mut req = ZmqMessage::from(Vec::new());
            req.push_back(0u64.to_be_bytes().to_vec().into());
            self.dealer.send(req).await.expect("replay send");
            let mut found = None;
            loop {
                let r = within(self.dealer.recv(), "replay").await.expect("replay");
                let seq_bytes = r.get(2).expect("seq");
                if seq_bytes.as_ref() == [0xff; 8] {
                    break;
                }
                let seq = u64::from_be_bytes(seq_bytes.as_ref().try_into().expect("u64"));
                let wire: WireBatch =
                    rmp_serde::from_slice(r.get(3).expect("payload")).expect("decode");
                if wire
                    .events
                    .iter()
                    .any(|e| matches!(e, WireEvent::AllBlocksCleared { .. }))
                {
                    found = Some(seq);
                }
            }
            found
        }

        async fn wait_cleared(&mut self) -> u64 {
            within(
                async {
                    loop {
                        if let Some(seq) = self.cleared_seq().await {
                            return seq;
                        }
                        tokio::time::sleep(Duration::from_millis(5)).await;
                    }
                },
                "AllBlocksCleared",
            )
            .await
        }

        async fn finish(mut self) {
            if let Some(stop) = self.stop.take() {
                let _ = stop.send(());
            }
            if let Some(task) = self.task.take() {
                within(task, "rank join").await.expect("join");
            }
        }
    }

    fn assert_utility_failed(res: engine_zmq_client::Result<OpaqueValue>, needle: &str) {
        match res {
            Err(Error::UtilityCallFailed { message }) => {
                assert!(
                    message.contains(needle),
                    "expected {needle:?} in {message:?}"
                );
            }
            other => panic!("expected UtilityCallFailed({needle:?}), got {other:?}"),
        }
    }

    #[tokio::test]
    async fn zmq_reset_prefix_cache_clears_idle_rank_publishes_kv_event_and_checks_args() {
        let mut r = ResetRank::start(4_911, 0.0).await;
        let p: Vec<u32> = (1..=64).collect();
        assert_eq!(r.cached_for("warm", &p).await, Some(0));
        assert_eq!(r.cached_for("hit", &p).await, Some(48));

        assert_eq!(
            r.call_reset(vec![false.into(), false.into()])
                .await
                .expect("ok"),
            true.into()
        );
        assert_eq!(r.wait_cleared().await, 1);
        assert_eq!(r.cached_for("cold", &p).await, Some(0));

        assert_eq!(r.call_reset(vec![]).await.expect("0-arg"), true.into());
        assert_eq!(
            r.call_reset(vec![0.into()]).await.expect("1-arg"),
            true.into()
        );
        assert_utility_failed(
            r.call_reset(vec![false.into(), false.into(), false.into()])
                .await,
            "expected at most 2 arguments",
        );
        assert_utility_failed(
            r.client
                .call_utility(&r.eid, "no_such_method", vec![], Duration::from_secs(5))
                .await,
            "the mock engine has no such method",
        );
        r.finish().await;
    }

    #[tokio::test]
    async fn zmq_reset_prefix_cache_refuses_while_running_and_preempts_when_truthy() {
        use EngineCoreEventType as E;
        let mut r = ResetRank::start(4_912, 50.0).await;
        let p: Vec<u32> = (1..=64).collect();
        assert_eq!(r.cached_for("warm", &p).await, Some(0));

        let mut running = r.submit("r1", &(1001..=1032).collect::<Vec<_>>(), 20).await;
        let first = within(running.next(), "first")
            .await
            .expect("item")
            .expect("ok");
        assert!(!first.finished());
        r.engine.pause();

        assert_eq!(
            r.call_reset(vec![false.into(), false.into()])
                .await
                .expect("refuse"),
            false.into()
        );
        assert_eq!(r.engine.load_truth().num_preemptions, 0);
        assert_eq!(r.cleared_seq().await, None);

        assert_eq!(
            r.call_reset(vec![1i64.into(), OpaqueValue::Nil])
                .await
                .expect("force"),
            true.into()
        );
        assert_eq!(r.engine.load_truth().num_preemptions, 1);
        r.wait_cleared().await;

        r.engine.resume();
        let resumed = within(
            async {
                while let Some(item) = running.next().await {
                    let out = item.expect("ok");
                    if out.events.is_some() {
                        return out;
                    }
                }
                panic!("stream ended without Preempted+Scheduled output");
            },
            "resumed",
        )
        .await;
        assert_events(
            &resumed,
            &[E::Preempted, E::Scheduled],
            "forced reset resume",
        );
        drop(running);
        wait_engine_idle(&r.engine).await;
        assert_eq!(r.cached_for("cold", &p).await, Some(0));
        r.finish().await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn zmq_reset_prefix_cache_unblocks_read_loop_during_slow_pass_and_stops_on_engine_dead() {
        let mut r = ResetRank::start(4_913, 0.0).await;
        let (release_pass, holder) = r.engine.hold_kv_replay().await;
        let slow = r.submit("slow", &(1..=16).collect::<Vec<_>>(), 3).await;
        within(
            async {
                while r.engine.cache_keys().len() != 1 {
                    tokio::task::yield_now().await;
                }
            },
            "pass parked at kv_replay barrier",
        )
        .await;

        let reset_fut = r.client.call_utility(
            &r.eid,
            "reset_prefix_cache",
            vec![false.into(), false.into()],
            Duration::from_secs(10),
        );
        tokio::pin!(reset_fut);
        let probe_res = tokio::select! {
            biased;
            res = &mut reset_fut => panic!("reset returned while pass held: {res:?}"),
            res = r.client.call_utility(&r.eid, "probe_unblocked", vec![], Duration::from_secs(2)) => res,
        };
        assert_utility_failed(probe_res, "no such method");

        assert!(send_engine_dead("zmq:4913"));
        let reset_res = within(reset_fut, "dead utility").await;
        assert!(matches!(reset_res, Err(Error::Shared(_))), "{reset_res:?}");
        within(r.task.take().expect("task"), "dead rank join")
            .await
            .expect("join");
        drop(release_pass);
        within(holder, "barrier thread exits")
            .await
            .expect("holder join");
        drop(slow);

        // Raw output socket check: hold pass 1 behind the barrier until ENGINE_CORE_DEAD is
        // received, reject any utility reply before the sentinel, then release during OUTPUT_LINGER
        // (1s) and verify no utility reply follows the dead frame.
        {
            use engine_zmq_client::protocol::vllm::output::decode_engine_core_outputs;
            use zeromq::prelude::SocketRecv;

            let raw_index = 4_917u32;
            let dir = tempfile::tempdir().expect("tempdir");
            let ep = |n: &str| format!("ipc://{}", dir.path().join(n).display());
            let (hs, inp, out) = (ep("hs.sock"), ep("in.sock"), ep("out.sock"));
            let mut raw_cfg = linear_cfg(true, 0.0);
            raw_cfg.engine.block_size = 16;
            let (_stop, mut tasks) = spawn_ranks(Arc::new(raw_cfg), &hs, &[raw_index]);
            let task = tasks.pop().expect("rank task");
            let mut transport = connect_handshake(&hs, 1, &inp, &out, Duration::from_secs(10))
                .await
                .expect("raw hs");
            let raw_engine = find_rank_engine("zmq:4917").await;
            let eid = transport.engines[0].engine_id.clone();
            let layout = VllmProtocol::read_layout(&transport.engines[0].ready_response);
            let mut input_recv = transport.input_recv;
            #[expect(clippy::disallowed_methods, reason = "aborted before test returns")]
            let recv_driver = tokio::spawn(async move { while input_recv.recv().await.is_ok() {} });

            let (release_raw, raw_holder) = raw_engine.hold_kv_replay().await;
            send_raw_add(
                &mut transport.input_send,
                &eid,
                &layout,
                "raw-slow",
                &(1..=16).collect::<Vec<_>>(),
                20,
            )
            .await;
            within(
                async {
                    while raw_engine.cache_keys().len() != 1 {
                        tokio::task::yield_now().await;
                    }
                },
                "raw pass parked at kv_replay barrier",
            )
            .await;
            for (cid, method, args) in [
                (1i64, "reset_prefix_cache", vec![false.into(), false.into()]),
                (2i64, "probe_unblocked", vec![]),
            ] {
                let (frame, payload) = VllmProtocol::encode_utility(cid, method, &args)
                    .expect("encode")
                    .expect("utility");
                send_message(
                    &mut transport.input_send,
                    &eid,
                    frame,
                    payload.into(),
                    vec![],
                )
                .await
                .expect("send utility");
            }
            let probe_frames = within(transport.output_socket.recv(), "raw probe")
                .await
                .expect("recv")
                .into_vec();
            match decode_engine_core_outputs(&probe_frames) {
                Ok(EngineCoreOutputs::Utility(u)) => {
                    assert_eq!(u.output.call_id, 2, "reset reply arrived while pass held");
                }
                other => panic!("expected probe utility reply, got {other:?}"),
            }
            assert!(send_engine_dead("zmq:4917"));
            let dead_frames = within(transport.output_socket.recv(), "dead sentinel")
                .await
                .expect("recv")
                .into_vec();
            assert_eq!(
                dead_frames.len(),
                1,
                "expected single-frame ENGINE_CORE_DEAD sentinel, got {dead_frames:?}"
            );
            assert_eq!(dead_frames[0].as_ref(), ENGINE_CORE_DEAD_SENTINEL);
            drop(release_raw);
            within(raw_holder, "raw barrier thread exits")
                .await
                .expect("raw holder join");
            within(task, "dead-utility rank exit")
                .await
                .expect("dead-utility rank task");
            let stray =
                tokio::time::timeout(Duration::from_millis(150), transport.output_socket.recv())
                    .await;
            assert!(
                stray.is_err(),
                "no message may follow ENGINE_CORE_DEAD, got {stray:?}"
            );
            recv_driver.abort();
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn zmq_reset_prefix_cache_canned_rank_drain_and_servicer_flush_retry() {
        use smg_grpc_client::common_proto::FlushCacheRequest;

        let mut canned_cfg = test_config();
        (canned_cfg.realistic, canned_cfg.gen_delay) = (false, Duration::from_millis(200));
        let canned = RunningRank::start(canned_cfg, 4_914).await;
        let ceid = EngineId::from_engine_index(4_914);
        let open = canned.submit("canned-open", &[1, 2, 3, 4], 4).await;
        assert_eq!(
            canned
                .client
                .call_utility(&ceid, "reset_prefix_cache", vec![], Duration::from_secs(5))
                .await
                .expect("0-arg"),
            true.into()
        );
        assert_eq!(
            canned
                .client
                .call_utility(
                    &ceid,
                    "reset_prefix_cache",
                    vec![false.into(), false.into()],
                    Duration::from_secs(5),
                )
                .await
                .expect("2-arg"),
            true.into()
        );
        assert_utility_failed(
            canned
                .client
                .call_utility(
                    &ceid,
                    "reset_prefix_cache",
                    vec![false.into(); 3],
                    Duration::from_secs(5),
                )
                .await,
            "expected at most 2 arguments",
        );
        drop((open, canned));

        let mut dr = ResetRank::start(4_915, 0.0).await;
        {
            let (release_pass, holder) = dr.engine.hold_kv_replay().await;
            let draining = dr
                .submit("drain-req", &(1..=16).collect::<Vec<_>>(), 20)
                .await;
            within(
                async {
                    while dr.engine.cache_keys().len() != 1 {
                        tokio::task::yield_now().await;
                    }
                },
                "pass parked at kv_replay barrier",
            )
            .await;
            let drain_reset = dr.client.call_utility(
                &dr.eid,
                "reset_prefix_cache",
                vec![false.into(), false.into()],
                Duration::from_secs(5),
            );
            tokio::pin!(drain_reset);
            let probe_res = tokio::select! {
                biased;
                res = &mut drain_reset => panic!("drain reset finished while pass held: {res:?}"),
                res = dr.client.call_utility(&dr.eid, "probe_unblocked", vec![], Duration::from_secs(2)) => res,
            };
            assert_utility_failed(probe_res, "no such method");
            drop(draining);
            let _ = dr.stop.take().expect("stop").send(());
            within(
                async {
                    while LIVE_RANKS
                        .get()
                        .is_some_and(|ranks| ranks.lock().unwrap().contains_key("zmq:4915"))
                    {
                        tokio::time::sleep(Duration::from_millis(5)).await;
                    }
                },
                "rank commits to drain",
            )
            .await;
            drop(release_pass);
            within(holder, "barrier thread exits")
                .await
                .expect("holder join");
            let drain_reply = within(drain_reset, "drained utility")
                .await
                .expect("pending utility reply delivered before rank exits");
            assert_eq!(drain_reply, false.into());
        }
        dr.finish().await;

        let mut srv_cfg = linear_cfg(true, 40.0);
        srv_cfg.engine.block_size = 16;
        let mut srv = ServicerRank::start(srv_cfg, 4_916).await;
        let srv_engine = find_rank_engine("zmq:4916").await;
        srv.generate("srv-warm", &(1..=64).collect::<Vec<_>>(), 1)
            .await;
        wait_engine_idle(&srv_engine).await;

        let mut gen_client = srv.client.clone();
        let req = vllm::GenerateRequest {
            request_id: "srv-run".into(),
            input: Some(vllm::generate_request::Input::Tokenized(
                vllm::TokenizedInput {
                    input_ids: (2001..=2032).collect(),
                    ..Default::default()
                },
            )),
            sampling_params: Some(vllm::SamplingParams {
                max_tokens: Some(20),
                ..Default::default()
            }),
            stream: true,
            ..Default::default()
        };
        let mut stream = gen_client.generate(req).await.expect("gen").into_inner();
        let _ = within(stream.message(), "first chunk")
            .await
            .expect("ok")
            .expect("some");
        srv_engine.pause();
        let refused = srv
            .client
            .flush_cache(FlushCacheRequest { timeout_s: 0.0 })
            .await
            .expect("flush")
            .into_inner();
        assert!(!refused.success);

        let mut retry_client = srv.client.clone();
        let (flushed, ()) = tokio::join!(
            async move {
                retry_client
                    .flush_cache(FlushCacheRequest { timeout_s: 5.0 })
                    .await
                    .expect("retry")
                    .into_inner()
            },
            async move {
                srv_engine.resume();
                let _ = within(stream.message(), "next chunk").await;
                drop(stream);
            }
        );
        assert!(flushed.success);
        assert!(find_rank_engine("zmq:4916").await.cache_keys().is_empty());
        srv.shutdown().await;
    }

    #[tokio::test]
    async fn frontend_abort_drops_queued_short_circuit_prefill_and_script_error_under_step_ms() {
        let prompt: Vec<u32> = (1..=16).collect();

        let pf_index = 4_363;
        let pf_name = format!("zmq:{pf_index}");
        let mut pf_cfg = test_config();
        pf_cfg.realistic = false;
        pf_cfg.role = Some(Role::Prefill);
        pf_cfg.zmq_step_ms = 120;
        let mut pf_rank = RawRank::start(pf_cfg, pf_index).await;
        stated_load::replace(&pf_name, Some(serde_json::json!({"token_usage": 0.5})))
            .expect("statement")
            .expect("rank known");
        pf_rank.add("pf-abort", &prompt, 1).await;
        pf_rank.abort(&["pf-abort"]).await;
        let seen = pf_rank.finish_sentinel("pf-sentinel", &prompt).await;
        assert_only_id(&seen, "pf-sentinel", "short-circuit prefill abort");
        assert_eq!(
            seen[0].load.expect("stated load").num_running,
            1,
            "aborted short-circuit prefill left OpenRequests"
        );

        let pf_retry_index = 4_368;
        let pf_retry_name = format!("zmq:{pf_retry_index}");
        let mut pf_retry_cfg = test_config();
        pf_retry_cfg.realistic = false;
        pf_retry_cfg.role = Some(Role::Prefill);
        pf_retry_cfg.zmq_step_ms = 120;
        let mut pf_retry_rank = RawRank::start(pf_retry_cfg, pf_retry_index).await;
        stated_load::replace(
            &pf_retry_name,
            Some(serde_json::json!({"token_usage": 0.5})),
        )
        .expect("statement")
        .expect("rank known");
        pf_retry_rank.add("pf-retry", &prompt, 1).await;
        pf_retry_rank.abort(&["pf-retry"]).await;
        let retried = pf_retry_rank.finish_sentinel("pf-retry", &prompt).await;
        assert_only_id(&retried, "pf-retry", "same-id retry after abort");
        assert_eq!(
            retried[0].load.expect("stated load").num_running,
            1,
            "prior abort must not erase same-id retry from OpenRequests"
        );
        let after_retry = pf_retry_rank
            .finish_sentinel("pf-after-retry", &prompt)
            .await;
        let mut extra_retry_stops = 0usize;
        for batch in &after_retry {
            for output in &batch.outputs {
                assert_eq!(output.finish_reason, Some(EngineCoreFinishReason::Stop));
                match output.request_id.as_str() {
                    "pf-after-retry" => {}
                    "pf-retry" => extra_retry_stops += 1,
                    other => panic!("unexpected output after pf-retry: {other:?}"),
                }
            }
            assert!(
                batch.finished_request_ids.is_empty(),
                "short-circuit prefill without coordinator omits finished_requests"
            );
        }
        assert!(
            extra_retry_stops <= 1,
            "at most one extra Stop if first pf-retry beat abort before retry: {extra_retry_stops}"
        );

        let err_index = 4_364;
        let err_name = format!("zmq:{err_index}");
        let mut err_cfg = test_config();
        err_cfg.realistic = false;
        err_cfg.zmq_step_ms = 120;
        let mut err_rank = RawRank::start(err_cfg, err_index).await;
        stated_load::replace(&err_name, Some(serde_json::json!({"token_usage": 0.5})))
            .expect("statement")
            .expect("rank known");
        let unencodable = || {
            Answer::parse(&serde_json::json!({
                "output_text": "needs tokenizer",
                "finish_reason": "stop",
            }))
            .expect("script")
        };
        script::enqueue(&err_name, vec![unencodable()]).expect("rank");
        err_rank.add("err-abort", &prompt, 1).await;
        err_rank.abort(&["err-abort"]).await;
        let seen = err_rank.finish_sentinel("err-sentinel", &prompt).await;
        assert_only_id(&seen, "err-sentinel", "script error abort");
        assert_eq!(
            seen[0].load.expect("stated load").num_running,
            1,
            "aborted script error left OpenRequests"
        );

        let err_kept_index = 4_367;
        let err_kept_name = format!("zmq:{err_kept_index}");
        let mut err_kept_cfg = test_config();
        err_kept_cfg.realistic = false;
        err_kept_cfg.zmq_add_delay_ms = 20;
        err_kept_cfg.zmq_step_ms = 120;
        let mut err_kept_rank = RawRank::start(err_kept_cfg, err_kept_index).await;
        stated_load::replace(
            &err_kept_name,
            Some(serde_json::json!({"token_usage": 0.5})),
        )
        .expect("statement")
        .expect("rank known");
        script::enqueue(&err_kept_name, vec![unencodable()]).expect("rank");
        err_kept_rank.add("err-kept", &prompt, 1).await;
        let kept = err_kept_rank.recv_batch().await;
        assert_eq!(kept.outputs.len(), 1);
        assert_eq!(kept.outputs[0].request_id.as_str(), "err-kept");
        assert_eq!(
            kept.outputs[0].finish_reason,
            Some(EngineCoreFinishReason::Error)
        );
        assert_eq!(
            kept.load.expect("stated load").num_running,
            1,
            "unaborted script error counts as open on its Error terminal"
        );
    }

    #[tokio::test]
    async fn canned_rank_counts_delayed_scripted_and_canned_requests_as_open_once_landed() {
        let index = 4_365;
        let name = format!("zmq:{index}");
        let prompt: Vec<u32> = (1..=16).collect();
        let mut cfg = test_config();
        cfg.realistic = false;
        cfg.zmq_add_delay_ms = 20;
        let mut rank = RawRank::start(cfg, index).await;
        stated_load::replace(&name, Some(serde_json::json!({"token_usage": 0.25})))
            .expect("statement")
            .expect("rank known");

        let scripted = Answer::parse(&serde_json::json!({
            "output_ids": [31],
            "output_text": "",
            "finish_reason": "stop",
        }))
        .expect("script");
        script::enqueue(&name, vec![scripted]).expect("rank");
        let scr_seen = rank.finish_sentinel("delayed-scr", &prompt).await;
        assert_only_id(&scr_seen, "delayed-scr", "delayed scripted");
        assert_eq!(
            scr_seen[0].load.expect("stated load").num_running,
            1,
            "delayed scripted answer counts as open once landed"
        );

        let can_seen = rank.finish_sentinel("delayed-can", &prompt).await;
        assert_only_id(&can_seen, "delayed-can", "delayed canned");
        assert!(
            !can_seen.is_empty()
                && can_seen
                    .iter()
                    .all(|b| b.load.expect("stated load").num_running == 1),
            "delayed canned request counts as open on every output once landed"
        );

        let err_index = 4_366;
        let err_name = format!("zmq:{err_index}");
        let mut err_cfg = test_config();
        err_cfg.realistic = false;
        err_cfg.zmq_add_delay_ms = 60_000;
        let mut err_rank = RawRank::start(err_cfg, err_index).await;
        stated_load::replace(&err_name, Some(serde_json::json!({"token_usage": 0.25})))
            .expect("statement")
            .expect("rank known");
        let unencodable = Answer::parse(&serde_json::json!({
            "output_text": "needs tokenizer",
            "finish_reason": "stop",
        }))
        .expect("script");
        script::enqueue(&err_name, vec![unencodable]).expect("rank");
        err_rank.add("delayed-err", &prompt, 1).await;
        let err_batch = err_rank.recv_batch().await;
        assert_eq!(err_batch.outputs.len(), 1);
        assert_eq!(err_batch.outputs[0].request_id.as_str(), "delayed-err");
        assert_eq!(
            err_batch.outputs[0].finish_reason,
            Some(EngineCoreFinishReason::Error)
        );
        assert_eq!(
            err_batch.load.expect("stated load").num_running,
            0,
            "unstepped script error going out ahead of add_delay has not landed yet"
        );
    }

    #[tokio::test]
    async fn scheduler_driven_finishes_state_finished_requests_only_under_an_internal_lb_coordinator(
    ) {
        for (mode, coord, ext_lb, want_set, base) in [
            ("default", None, None, false, 4_401u32),
            (
                "coordinator",
                Some("ipc://coord-out.sock"),
                None,
                true,
                4_405,
            ),
            (
                "external-lb",
                Some("ipc://coord-out.sock"),
                Some(true),
                false,
                4_409,
            ),
        ] {
            let start = |cfg: Config, idx: u32| async move {
                if coord.is_none() && ext_lb.is_none() {
                    within(RawRank::start(cfg, idx), mode).await
                } else {
                    RawRank::start_with_init(cfg, idx, coord, ext_lb).await.0
                }
            };
            let check = |batch: &RawBatch, id: &str, want: EngineCoreFinishReason, kind: &str| {
                let expected: Vec<&str> = if want_set { vec![id] } else { Vec::new() };
                assert_eq!(
                    (
                        batch.outputs.len(),
                        batch.outputs[0].request_id.as_str(),
                        batch.outputs[0].finish_reason
                    ),
                    (1, id, Some(want)),
                    "{mode}/{kind}"
                );
                assert_eq!(batch.finished_request_ids, expected, "{mode}/{kind}");
            };

            let mut real = start(linear_cfg(false, 0.0), base).await;
            let id = format!("real-{mode}");
            let last = real
                .finish_request(&id, &(1..=17).collect::<Vec<_>>(), 2)
                .await;
            check(&last, &id, EngineCoreFinishReason::Length, "realistic");

            let can_cfg = Config {
                realistic: false,
                output_tokens: 3,
                ..test_config()
            };
            let mut canned = start(can_cfg, base + 1).await;
            let id = format!("can-{mode}");
            let last = canned
                .finish_request(&id, &(1..=19).collect::<Vec<_>>(), 0)
                .await;
            check(&last, &id, EngineCoreFinishReason::Stop, "canned");

            let scr_idx = base + 2;
            let mut scripted = start(
                Config {
                    realistic: false,
                    ..test_config()
                },
                scr_idx,
            )
            .await;
            script::enqueue(
                &format!("zmq:{scr_idx}"),
                vec![
                    scripted_answer(&[41, 42], None, 0, "stop"),
                    scripted_answer(&[43], None, 0, "error"),
                ],
            )
            .expect("script rank");
            let id = format!("scr-{mode}");
            let last = scripted
                .finish_request(&id, &(1..=23).collect::<Vec<_>>(), 5)
                .await;
            check(&last, &id, EngineCoreFinishReason::Stop, "scripted");
            let err_id = format!("scr-err-{mode}");
            let last_err = scripted
                .finish_request(&err_id, &(1..=31).collect::<Vec<_>>(), 6)
                .await;
            check(
                &last_err,
                &err_id,
                EngineCoreFinishReason::Error,
                "scripted-error",
            );

            let pf_cfg = Config {
                realistic: false,
                role: Some(Role::Prefill),
                ..test_config()
            };
            let mut prefill = start(pf_cfg, base + 3).await;
            let id = format!("pf-{mode}");
            let last = prefill
                .finish_request(&id, &(1..=29).collect::<Vec<_>>(), 1)
                .await;
            check(&last, &id, EngineCoreFinishReason::Stop, "prefill");
        }
    }

    #[tokio::test]
    async fn engine_decided_finishes_always_state_finished_requests_and_a_frontend_abort_stays_silent(
    ) {
        let check_b = |batch: &RawBatch, id: &str, want: EngineCoreFinishReason, tag: &str| {
            assert_eq!(
                (
                    batch.outputs.len(),
                    batch.outputs[0].request_id.as_str(),
                    batch.outputs[0].finish_reason
                ),
                (1, id, Some(want)),
                "{tag}"
            );
            assert_eq!(batch.finished_request_ids, [id], "{tag}");
        };
        for (mode, coord, ext_lb, base) in [
            ("default", None, None, 4_413u32),
            ("coordinator", Some("ipc://coord-out.sock"), None, 4_416),
            (
                "external-lb",
                Some("ipc://coord-out.sock"),
                Some(true),
                4_419,
            ),
        ] {
            let (mut stopping_rank, stopping_rx) =
                RawRank::start_with_init(linear_cfg(false, 0.0), base, coord, ext_lb).await;
            let stop_engine = within(find_rank_engine(&format!("zmq:{base}")), "engine").await;
            stop_engine.pause();
            within(
                stopping_rank.add("hold", &(1..=13).collect::<Vec<_>>(), 3),
                "hold",
            )
            .await;
            wait_in_flight(&stop_engine, 1).await;
            let _ = stopping_rank.stop.send(true);
            within(stopping_rx, "stopping").await.expect("stopping ack");
            let ref_id = format!("refused-{mode}");
            within(
                stopping_rank.add(&ref_id, &(1..=15).collect::<Vec<_>>(), 2),
                "refused",
            )
            .await;
            check_b(
                &stopping_rank.recv_batch().await,
                &ref_id,
                EngineCoreFinishReason::Abort,
                mode,
            );
            stop_engine.resume();
            drop(stopping_rank);

            let err_idx = base + 1;
            let (mut err_rank, _) = RawRank::start_with_init(
                Config {
                    realistic: false,
                    ..test_config()
                },
                err_idx,
                coord,
                ext_lb,
            )
            .await;
            let bad = Answer::parse(
                &serde_json::json!({"output_text": "needs tokenizer", "finish_reason": "stop"}),
            )
            .expect("script");
            script::enqueue(
                &format!("zmq:{err_idx}"),
                vec![bad, scripted_answer(&[45], None, 0, "abort")],
            )
            .expect("rank");
            let err_id = format!("err-{mode}");
            within(
                err_rank.add(&err_id, &(1..=21).collect::<Vec<_>>(), 4),
                "err",
            )
            .await;
            check_b(
                &err_rank.recv_batch().await,
                &err_id,
                EngineCoreFinishReason::Error,
                mode,
            );
            let scr_abort_id = format!("scr-abort-{mode}");
            let scr_abort_batch = err_rank
                .finish_request(&scr_abort_id, &(1..=23).collect::<Vec<_>>(), 7)
                .await;
            check_b(
                &scr_abort_batch,
                &scr_abort_id,
                EngineCoreFinishReason::Abort,
                mode,
            );

            let eng_idx = base + 2;
            let (mut eng_rank, _) =
                RawRank::start_with_init(linear_cfg(false, 0.0), eng_idx, coord, ext_lb).await;
            let engine = within(find_rank_engine(&format!("zmq:{eng_idx}")), "eng").await;
            engine.pause();
            let ea_id = format!("eng-abort-{mode}");
            within(eng_rank.add(&ea_id, &(1..=27).collect::<Vec<_>>(), 5), "ea").await;
            wait_in_flight(&engine, 1).await;
            engine.abort(ea_id.clone());
            check_b(
                &eng_rank.recv_batch().await,
                &ea_id,
                EngineCoreFinishReason::Abort,
                mode,
            );
            wait_engine_idle(&engine).await;

            let fe_id = format!("fe-abort-{mode}");
            within(eng_rank.add(&fe_id, &(1..=31).collect::<Vec<_>>(), 6), "fe").await;
            wait_in_flight(&engine, 1).await;
            within(eng_rank.abort(&[&fe_id]), "abort").await;
            wait_engine_idle(&engine).await;
            engine.resume();
            let sent_id = format!("fe-sent-{mode}");
            let seen = within(
                eng_rank.finish_sentinel(&sent_id, &(1..=37).collect::<Vec<_>>()),
                "sent",
            )
            .await;
            assert_only_id(&seen, &sent_id, mode);
        }
    }

    #[tokio::test]
    async fn bookkeeping_without_finished_requests_clears_open_and_engine_counts() {
        for (index, step_ms, count, out_tokens, prompt_len, usage) in [
            (4_422u32, 0u64, 8usize, 2u32, 11u32, 0.31f64),
            (4_423, 5, 6, 3, 13, 0.43),
        ] {
            let cfg = Config {
                realistic: false,
                output_tokens: out_tokens,
                zmq_step_ms: step_ms,
                ..test_config()
            };
            let name = format!("zmq:{index}");
            let mut rank = within(RawRank::start(cfg, index), "start canned").await;
            stated_load::replace(&name, Some(serde_json::json!({"token_usage": usage})))
                .expect("ok")
                .expect("known");
            let prompt: Vec<u32> = (1..=prompt_len).collect();
            for n in 0..count {
                let id = format!("canned-{index}-{n}");
                let last = rank.finish_request(&id, &prompt, out_tokens).await;
                assert!(last.finished_request_ids.is_empty(), "{id}");
                assert_eq!(last.load.expect("load").num_running, 1, "{id}");
            }
        }

        let real_idx = 4_424u32;
        let real_name = format!("zmq:{real_idx}");
        let mut real = within(
            RawRank::start(linear_cfg(false, 0.0), real_idx),
            "start real",
        )
        .await;
        let engine = within(find_rank_engine(&real_name), "find real").await;
        stated_load::replace(&real_name, Some(serde_json::json!({"token_usage": 0.67})))
            .expect("ok")
            .expect("known");
        let prompt: Vec<u32> = (1..=19).collect();
        let mut pending_ids: BTreeSet<String> = (0..3).map(|n| format!("conc-{n}")).collect();
        for id in &pending_ids {
            within(real.add(id, &prompt, 7), "add conc").await;
        }
        while !pending_ids.is_empty() {
            let batch = real.recv_batch().await;
            assert!(batch.finished_request_ids.is_empty());
            for out in &batch.outputs {
                if out.finished() {
                    pending_ids.remove(out.request_id.as_str());
                }
            }
        }
        for n in 0..4 {
            let last = real.finish_request(&format!("seq-{n}"), &prompt, 7).await;
            assert!(last.finished_request_ids.is_empty());
        }
        wait_engine_idle(&engine).await;
        let rest =
            stated_stats(&real_name, Some(&engine), &OpenRequests::of(false)).expect("stats");
        assert_eq!((rest.num_running_reqs, rest.num_waiting_reqs), (0, 0));
    }

    #[tokio::test]
    async fn vllm_zmq_rank_reports_stated_num_skipped_waiting_reqs_on_canned_and_realistic() {
        async fn run_generated_one(
            rank: &mut RawRank,
            id: &str,
            prompt: &[u32],
            want_reason: EngineCoreFinishReason,
        ) -> RawBatch {
            within(rank.add(id, prompt, 1), id).await;
            let mut generated = 0usize;
            loop {
                let batch = rank.recv_batch().await;
                let mut done = false;
                for out in &batch.outputs {
                    if out.request_id.as_str() == id {
                        generated += out.new_token_ids.len();
                        if out.finish_reason.is_some() {
                            assert_eq!(
                                out.finish_reason,
                                Some(want_reason),
                                "{id}: expected {want_reason:?} finish"
                            );
                            assert_eq!(generated, 1, "{id}: expected 1 generated token");
                            done = true;
                        }
                    }
                }
                if done {
                    return batch;
                }
                assert!(
                    batch.finished_request_ids.is_empty(),
                    "{id}: {:?}",
                    batch.finished_request_ids
                );
            }
        }

        let prompt: Vec<u32> = (1..=8).collect();

        // 1. Canned vLLM ZMQ rank (`realistic: false`): decoded through `VllmProtocol::decode_batch`.
        let can_idx = 6_001u32;
        let can_name = format!("zmq:{can_idx}");
        let can_cfg = Config {
            realistic: false,
            output_tokens: 1,
            zmq_step_ms: 0,
            ..test_config()
        };
        let mut canned = within(RawRank::start(can_cfg, can_idx), "start canned").await;

        // Only a canned rank emits no scheduler_stats before its first stated load.
        let batch = run_generated_one(
            &mut canned,
            "can-before-stated",
            &prompt,
            EngineCoreFinishReason::Stop,
        )
        .await;
        assert_eq!(
            batch.load, None,
            "canned rank must emit no load before stated_load"
        );

        stated_load::replace(
            &can_name,
            Some(serde_json::json!({"num_waiting_reqs": 3, "token_usage": 0.25})),
        )
        .expect("valid")
        .expect("known");
        let batch = run_generated_one(
            &mut canned,
            "can-omit",
            &prompt,
            EngineCoreFinishReason::Stop,
        )
        .await;
        let load = batch.load.expect("stated load without skipped");
        assert_eq!((load.num_waiting, load.num_skipped_waiting), (3, 0));

        stated_load::replace(
            &can_name,
            Some(serde_json::json!({
                "num_waiting_reqs": 3,
                "num_skipped_waiting_reqs": 4,
                "token_usage": 0.25,
            })),
        )
        .expect("valid")
        .expect("known");
        let batch = run_generated_one(
            &mut canned,
            "can-both",
            &prompt,
            EngineCoreFinishReason::Stop,
        )
        .await;
        let load = batch.load.expect("stated load with skipped");
        assert_eq!((load.num_waiting, load.num_skipped_waiting), (3, 4));

        stated_load::replace(&can_name, None)
            .expect("clear")
            .expect("known");
        let batch = run_generated_one(
            &mut canned,
            "can-cleared",
            &prompt,
            EngineCoreFinishReason::Stop,
        )
        .await;
        let load = batch.load.expect("cleared load");
        // After DELETE, a canned rank falls back to LoadSnapshot::canned(open.count()): the
        // request is open as its terminal batch goes out and canned has no KV block pool.
        assert_eq!(
            (
                load.num_running,
                load.num_waiting,
                load.num_skipped_waiting,
                load.kv_cache_usage
            ),
            (1, 0, 0, 0.0)
        );

        // 2. Realistic vLLM ZMQ rank (`realistic: true`): emits scheduler_stats before any
        //    statement, reports 0 skipped unstated, and reports exact runnable & skipped stated.
        let real_idx = 6_002u32;
        let real_name = format!("zmq:{real_idx}");
        let mut real = within(
            RawRank::start(linear_cfg(false, 0.0), real_idx),
            "start real",
        )
        .await;

        let batch = run_generated_one(
            &mut real,
            "real-unstated",
            &prompt,
            EngineCoreFinishReason::Length,
        )
        .await;
        let load = batch
            .load
            .expect("only a realistic rank emits load before any statement");
        assert_eq!((load.num_waiting, load.num_skipped_waiting), (0, 0));

        // Scripted answer on an unstated realistic rank: every batch carries 0 skipped waiting
        // requests and the engine's runnable count.
        let two_frame_script = || {
            Answer::parse(&serde_json::json!({
                "output_ids": [81, 82],
                "output_text": "",
                "chunk_tokens": 1,
                "finish_reason": "stop",
            }))
            .expect("script")
        };
        script::enqueue(&real_name, vec![two_frame_script()]).expect("scripted rank");
        within(
            real.add("real-scripted-unstated", &prompt, 4),
            "add scripted",
        )
        .await;
        let mut unstated_scripted = Vec::new();
        let mut unstated_tokens = Vec::new();
        loop {
            let batch = real.recv_batch().await;
            let mut done = false;
            for out in &batch.outputs {
                if out.request_id.as_str() == "real-scripted-unstated" {
                    unstated_tokens.extend_from_slice(&out.new_token_ids);
                    if out.finish_reason.is_some() {
                        assert_eq!(out.finish_reason, Some(EngineCoreFinishReason::Stop));
                        done = true;
                    }
                }
            }
            let load = batch.load.expect("scripted unstated load");
            assert_eq!(
                (load.num_running, load.num_waiting, load.num_skipped_waiting),
                (0, 0, 0)
            );
            unstated_scripted.push(batch);
            if done {
                break;
            }
        }
        assert_eq!(unstated_scripted.len(), 2);
        assert_eq!(unstated_tokens, vec![81, 82]);

        stated_load::replace(
            &real_name,
            Some(serde_json::json!({
                "num_waiting_reqs": 2,
                "num_skipped_waiting_reqs": 5,
            })),
        )
        .expect("valid")
        .expect("known");
        let batch = run_generated_one(
            &mut real,
            "real-both",
            &prompt,
            EngineCoreFinishReason::Length,
        )
        .await;
        let load = batch.load.expect("realistic stated both");
        assert_eq!((load.num_waiting, load.num_skipped_waiting), (2, 5));

        // Scripted answer on a stated realistic rank: the writer overlays stated_stats onto every
        // scripted batch.
        script::enqueue(&real_name, vec![two_frame_script()]).expect("scripted rank");
        within(
            real.add("real-scripted-stated", &prompt, 4),
            "add scripted stated",
        )
        .await;
        let mut stated_scripted = Vec::new();
        let mut stated_tokens = Vec::new();
        loop {
            let batch = real.recv_batch().await;
            let mut done = false;
            for out in &batch.outputs {
                if out.request_id.as_str() == "real-scripted-stated" {
                    stated_tokens.extend_from_slice(&out.new_token_ids);
                    if out.finish_reason.is_some() {
                        assert_eq!(out.finish_reason, Some(EngineCoreFinishReason::Stop));
                        done = true;
                    }
                }
            }
            let load = batch.load.expect("scripted stated load");
            assert_eq!((load.num_waiting, load.num_skipped_waiting), (2, 5));
            stated_scripted.push(batch);
            if done {
                break;
            }
        }
        assert_eq!(stated_scripted.len(), 2);
        assert_eq!(stated_tokens, vec![81, 82]);

        stated_load::replace(
            &real_name,
            Some(serde_json::json!({"num_skipped_waiting_reqs": 6})),
        )
        .expect("valid")
        .expect("known");
        let batch = run_generated_one(
            &mut real,
            "real-skipped-only",
            &prompt,
            EngineCoreFinishReason::Length,
        )
        .await;
        let load = batch.load.expect("realistic stated skipped only");
        assert_eq!((load.num_waiting, load.num_skipped_waiting), (0, 6));
    }

    #[test]
    fn writer_gate_drops_late_batches_after_frontend_abort_and_closes_open_requests() {
        let open = OpenRequests::of(true);
        let (control_tx, control_rx) = mpsc::unbounded_channel();
        let mut gate = OutputGate::new(control_rx, None, open.clone());
        let now = Instant::now();
        let _ = control_tx.send(Control::Admit {
            seq: 1,
            request_id: "late".into(),
            lands: Some(now),
        });
        let _ = control_tx.send(Control::Abort {
            request_id: "late".into(),
        });
        assert!(gate
            .accept(
                OutMsg::Forwarded {
                    seq: 1,
                    message: EngineCoreOutputs::RequestBatch(batch("late", vec![1], None, None)),
                    on_push: None,
                },
                None,
            )
            .is_none());
        assert_eq!(open.count(), 0);
        assert!(gate
            .accept(
                OutMsg::Forwarded {
                    seq: 1,
                    message: terminal_batch(
                        0,
                        "late".into(),
                        EngineCoreFinishReason::Length,
                        false
                    ),
                    on_push: None,
                },
                None,
            )
            .is_none());

        let _ = control_tx.send(Control::Admit {
            seq: 2,
            request_id: "done".into(),
            lands: Some(now),
        });
        assert!(gate
            .accept(
                OutMsg::Forwarded {
                    seq: 2,
                    message: terminal_batch(
                        0,
                        "done".into(),
                        EngineCoreFinishReason::Length,
                        false
                    ),
                    on_push: None,
                },
                None,
            )
            .is_some());
        assert!(gate
            .accept(
                OutMsg::Forwarded {
                    seq: 2,
                    message: terminal_batch(0, "done".into(), EngineCoreFinishReason::Abort, true),
                    on_push: None,
                },
                None,
            )
            .is_none());
        open.end([&"done".to_string()]);

        // Add(x) -> Abort(x) -> Add(x) queued before drain keeps the retry's OpenRequests entry
        // intact, and a stale Land from the aborted sequence is ignored.
        let _ = control_tx.send(Control::Admit {
            seq: 3,
            request_id: "retry".into(),
            lands: None,
        });
        let _ = control_tx.send(Control::Abort {
            request_id: "retry".into(),
        });
        let _ = control_tx.send(Control::Admit {
            seq: 4,
            request_id: "retry".into(),
            lands: None,
        });
        let _ = control_tx.send(Control::Land { seq: 3, at: now });
        assert!(
            gate.accept(
                OutMsg::Forwarded {
                    seq: 3,
                    message: terminal_batch(0, "retry".into(), EngineCoreFinishReason::Stop, false),
                    on_push: None,
                },
                None,
            )
            .is_none(),
            "stale terminal from aborted seq 3 is dropped while retry seq 4 is live"
        );
        assert!(gate
            .accept(
                OutMsg::Forwarded {
                    seq: 4,
                    message: EngineCoreOutputs::RequestBatch(batch("retry", vec![5], None, None)),
                    on_push: None,
                },
                None,
            )
            .is_some());
        assert_eq!(open.count(), 0, "stale Land from aborted seq 3 ignored");
        let _ = control_tx.send(Control::Land { seq: 4, at: now });
        assert!(gate
            .accept(
                OutMsg::Forwarded {
                    seq: 4,
                    message: terminal_batch(0, "retry".into(), EngineCoreFinishReason::Stop, false),
                    on_push: None,
                },
                None,
            )
            .is_some());
        assert_eq!(open.count(), 1, "retry landed and stayed in OpenRequests");
        assert!(
            gate.live.by_seq.is_empty() && gate.live.by_id.is_empty(),
            "retry seq 4 retired on its terminal"
        );

        // Manually stepped same-id retry: abort precedes delivery, so take_step emits exactly one
        // Stop terminal with open count 1 and leaves the queue and live maps empty.
        let stepped_open = OpenRequests::of(true);
        let (step_tx, step_rx) = mpsc::unbounded_channel();
        let mut stepped = OutputGate::new(
            step_rx,
            Some(Duration::from_millis(10)),
            stepped_open.clone(),
        );
        let _ = step_tx.send(Control::Admit {
            seq: 1,
            request_id: "pf-retry".into(),
            lands: Some(now),
        });
        assert!(stepped
            .accept(
                OutMsg::Forwarded {
                    seq: 1,
                    message: terminal_batch(
                        0,
                        "pf-retry".into(),
                        EngineCoreFinishReason::Stop,
                        false
                    ),
                    on_push: None,
                },
                None,
            )
            .is_none());
        let _ = step_tx.send(Control::Abort {
            request_id: "pf-retry".into(),
        });
        let _ = step_tx.send(Control::Admit {
            seq: 2,
            request_id: "pf-retry".into(),
            lands: Some(now),
        });
        assert!(stepped
            .accept(
                OutMsg::Forwarded {
                    seq: 2,
                    message: terminal_batch(
                        0,
                        "pf-retry".into(),
                        EngineCoreFinishReason::Stop,
                        false
                    ),
                    on_push: None,
                },
                None,
            )
            .is_none());
        assert!(stepped
            .accept(
                OutMsg::Forwarded {
                    seq: 1,
                    message: terminal_batch(
                        0,
                        "pf-retry".into(),
                        EngineCoreFinishReason::Stop,
                        false
                    ),
                    on_push: None,
                },
                None,
            )
            .is_none());
        let count_on_step = std::cell::Cell::new(0usize);
        let (first, _, _) = stepped
            .take_step(&|msg| {
                count_on_step.set(stepped_open.count());
                state_out(msg, "zmq:stepped-pf-retry", None, &stepped_open, now);
            })
            .expect("retry produces one stepped terminal");
        let first_batch = first.as_request_batch().expect("request batch");
        assert_eq!(requests(first_batch), ["pf-retry"]);
        assert_eq!(
            first_batch.outputs[0].finish_reason,
            Some(EngineCoreFinishReason::Stop)
        );
        assert_eq!(count_on_step.get(), 1, "retry counted as open on its step");
        assert_eq!(stepped_open.count(), 0);
        assert!(stepped.take_step(&|_| {}).is_none(), "no second terminal");
        assert!(stepped.live.by_seq.is_empty() && stepped.live.by_id.is_empty());
    }

    #[test]
    fn writer_gate_retires_finished_requests_in_stepped_and_unstepped_modes() {
        let noop = |_: &mut EngineCoreOutputs| {};
        let (step_tx, step_rx) = mpsc::unbounded_channel();
        let mut stepped = OutputGate::new(
            step_rx,
            Some(Duration::from_millis(10)),
            OpenRequests::of(false),
        );
        for (seq, id) in [(1, "a"), (2, "b")] {
            let _ = step_tx.send(Control::Admit {
                seq,
                request_id: id.into(),
                lands: None,
            });
        }
        let queued = [
            (
                1,
                EngineCoreOutputs::RequestBatch(batch("a", vec![1], None, None)),
            ),
            (
                1,
                terminal_batch(0, "a".into(), EngineCoreFinishReason::Length, false),
            ),
            (
                2,
                EngineCoreOutputs::RequestBatch(batch("b", vec![2], None, None)),
            ),
            (
                2,
                EngineCoreOutputs::RequestBatch(batch("b", vec![3], None, None)),
            ),
            (
                2,
                terminal_batch(0, "b".into(), EngineCoreFinishReason::Length, false),
            ),
        ];
        for (seq, message) in queued {
            assert!(stepped
                .accept(
                    OutMsg::Forwarded {
                        seq,
                        message,
                        on_push: None,
                    },
                    None,
                )
                .is_none());
        }
        assert!(stepped.take_step(&noop).is_some());
        assert_eq!(
            (stepped.live.by_seq.len(), stepped.live.by_id.len()),
            (2, 2)
        );
        assert!(stepped.take_step(&noop).is_some());
        assert_eq!(
            (stepped.live.by_seq.len(), stepped.live.by_id.len()),
            (1, 1)
        );
        assert!(!stepped.live.is_live(1));
        assert!(stepped.take_step(&noop).is_some());
        assert!(stepped.take_step(&noop).is_none());
        assert!(
            stepped.live.by_seq.is_empty() && stepped.live.by_id.is_empty(),
            "stepped terminals retire both maps of LiveRequests"
        );
        for (seq, id) in [(1, "a"), (2, "b")] {
            assert!(stepped
                .accept(
                    OutMsg::Forwarded {
                        seq,
                        message: EngineCoreOutputs::RequestBatch(batch(id, vec![9], None, None)),
                        on_push: None,
                    },
                    None,
                )
                .is_none());
        }
        assert!(
            !stepped.has_queued(),
            "late batches after stepped finish are dropped"
        );

        let (unstep_tx, unstep_rx) = mpsc::unbounded_channel();
        let mut unstepped = OutputGate::new(unstep_rx, None, OpenRequests::of(false));
        let _ = unstep_tx.send(Control::Admit {
            seq: 10,
            request_id: "u".into(),
            lands: None,
        });
        assert!(unstepped
            .accept(
                OutMsg::Forwarded {
                    seq: 10,
                    message: EngineCoreOutputs::RequestBatch(batch("u", vec![7], None, None)),
                    on_push: None,
                },
                None,
            )
            .is_some());
        assert_eq!(
            (unstepped.live.by_seq.len(), unstepped.live.by_id.len()),
            (1, 1)
        );
        assert!(unstepped
            .accept(
                OutMsg::Forwarded {
                    seq: 10,
                    message: terminal_batch(0, "u".into(), EngineCoreFinishReason::Length, false),
                    on_push: None,
                },
                None,
            )
            .is_some());
        assert!(
            unstepped.live.by_seq.is_empty() && unstepped.live.by_id.is_empty(),
            "unstepped terminal retires both maps of LiveRequests"
        );
        assert!(unstepped
            .accept(
                OutMsg::Forwarded {
                    seq: 10,
                    message: EngineCoreOutputs::RequestBatch(batch("u", vec![8], None, None)),
                    on_push: None,
                },
                None,
            )
            .is_none());
    }

    #[test]
    fn writer_gate_and_state_out_retire_without_finished_requests_field() {
        let now = Instant::now();
        let fwd = |seq, message| OutMsg::Forwarded {
            seq,
            message,
            on_push: None,
        };
        let no_set = |id: &str, tok: u32| {
            token_batch(
                0,
                id.into(),
                vec![tok],
                Some(EngineCoreFinishReason::Stop),
                false,
                None,
                None,
                None,
                None,
            )
        };
        let tok =
            |id: &str, t: u32| EngineCoreOutputs::RequestBatch(batch(id, vec![t], None, None));

        let stepped_open = OpenRequests::of(true);
        let (step_tx, step_rx) = mpsc::unbounded_channel();
        let mut stepped = OutputGate::new(
            step_rx,
            Some(Duration::from_millis(15)),
            stepped_open.clone(),
        );
        let _ = step_tx.send(Control::Admit {
            seq: 101,
            request_id: "step-no-set".into(),
            lands: Some(now),
        });
        assert!(stepped
            .accept(fwd(101, tok("step-no-set", 11)), None)
            .is_none());
        assert!(stepped
            .accept(fwd(101, no_set("step-no-set", 22)), None)
            .is_none());
        let go_step =
            |msg: &mut EngineCoreOutputs| state_out(msg, "zmq:gate-step", None, &stepped_open, now);
        assert!(stepped.take_step(&go_step).is_some());
        assert_eq!((stepped_open.count(), stepped.live.is_live(101)), (1, true));
        let (last, _, _) = stepped.take_step(&go_step).expect("terminal step");
        assert_eq!(
            last.as_request_batch().expect("batch").finished_requests,
            None
        );
        assert!(stepped.live.by_seq.is_empty() && stepped.live.by_id.is_empty());
        assert_eq!(stepped_open.count(), 0);
        assert!(stepped
            .accept(fwd(101, tok("step-no-set", 33)), None)
            .is_none());

        let direct_open = OpenRequests::of(true);
        let (dir_tx, dir_rx) = mpsc::unbounded_channel();
        let mut unstepped = OutputGate::new(dir_rx, None, direct_open.clone());
        let _ = dir_tx.send(Control::Admit {
            seq: 202,
            request_id: "direct-no-set".into(),
            lands: Some(now),
        });
        let (mut out, _) = unstepped
            .accept(fwd(202, no_set("direct-no-set", 44)), None)
            .expect("terminal");
        state_out(&mut out, "zmq:gate-direct", None, &direct_open, now);
        assert_eq!(
            out.as_request_batch().expect("batch").finished_requests,
            None
        );
        assert!(unstepped.live.by_seq.is_empty() && unstepped.live.by_id.is_empty());
        assert_eq!(direct_open.count(), 0);

        let _ = step_tx.send(Control::Admit {
            seq: 303,
            request_id: "ack-only".into(),
            lands: Some(now),
        });
        let ack_msg = EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
            engine_index: 0,
            finished_requests: Some(BTreeSet::from(["ack-only".into()])),
            ..Default::default()
        });
        assert!(stepped.accept(fwd(303, ack_msg), None).is_none());
        let (ack, _, _) = stepped.take_step(&go_step).expect("ack step");
        assert_eq!(
            ack.as_request_batch().expect("batch").finished_requests,
            Some(BTreeSet::from(["ack-only".into()]))
        );
        assert!(stepped.live.by_seq.is_empty() && stepped.live.by_id.is_empty());
        assert_eq!(stepped_open.count(), 0);
    }

    #[test]
    fn writer_gate_drains_control_lane_before_has_queued_and_take_step() {
        let noop = |_: &mut EngineCoreOutputs| {};

        let (tx, rx) = mpsc::unbounded_channel();
        let mut gate =
            OutputGate::new(rx, Some(Duration::from_millis(10)), OpenRequests::of(false));
        let _ = tx.send(Control::Admit {
            seq: 1,
            request_id: "only".into(),
            lands: None,
        });
        assert!(gate
            .accept(
                OutMsg::Forwarded {
                    seq: 1,
                    message: EngineCoreOutputs::RequestBatch(batch("only", vec![1], None, None)),
                    on_push: None,
                },
                None,
            )
            .is_none());
        let _ = tx.send(Control::Abort {
            request_id: "only".into(),
        });
        assert!(
            !gate.has_queued(),
            "has_queued drains pending Abort from control_rx before checking StepQueue"
        );

        let (tx, rx) = mpsc::unbounded_channel();
        let mut gate =
            OutputGate::new(rx, Some(Duration::from_millis(10)), OpenRequests::of(false));
        for (seq, id) in [(1, "drop"), (2, "keep")] {
            let _ = tx.send(Control::Admit {
                seq,
                request_id: id.into(),
                lands: None,
            });
            assert!(gate
                .accept(
                    OutMsg::Forwarded {
                        seq,
                        message: EngineCoreOutputs::RequestBatch(batch(
                            id,
                            vec![seq as u32],
                            None,
                            None
                        )),
                        on_push: None,
                    },
                    None,
                )
                .is_none());
        }
        let _ = tx.send(Control::Abort {
            request_id: "drop".into(),
        });
        let (step, _, _) = gate
            .take_step(&noop)
            .expect("peer request still produces a step");
        let batch_out = step.as_request_batch().expect("request batch");
        assert_eq!(
            requests(batch_out),
            ["keep"],
            "take_step drains pending Abort from control_rx before popping StepQueue"
        );
        assert!(gate.take_step(&noop).is_none());
    }

    #[tokio::test]
    async fn delayed_handoff_prevents_submit_after_abort_and_aborts_if_already_submitted() {
        let engine = Engine::spawn(EngineParams::default());
        engine.pause();

        let (hand_off, state) = EngineHandOff::pending(engine.clone());
        hand_off.abort("never-submitted");
        let mut called = false;
        assert!(!EngineHandOff::try_submit(&state, || called = true));
        assert!(!called);
        assert_eq!(engine.in_flight(), 0);

        let (hand_off, state) = EngineHandOff::pending(engine.clone());
        let (tx, _rx) = mpsc::unbounded_channel();
        assert!(EngineHandOff::try_submit(&state, || {
            engine.submit_salted(
                NewRequest {
                    request_id: "late-submit".into(),
                    prompt_token_ids: vec![1, 2, 3],
                    max_new: 4,
                    choice: 0,
                    events: tx,
                },
                None,
            );
        }));
        wait_in_flight(&engine, 1).await;
        hand_off.abort("late-submit");
        wait_engine_idle(&engine).await;
    }

    #[tokio::test]
    async fn a_prefill_ranks_answer_counts_its_request_once_the_add_has_landed() {
        let rows = [(220_u16, 0, 10, 1), (221, 60_000, 10, 0), (222, 1, 100, 1)];
        for (index, add_delay_ms, step_ms, running) in rows {
            let dir = tempfile::tempdir().unwrap();
            let endpoint = |name: &str| format!("ipc://{}", dir.path().join(name).display());
            let (handshake, input, output) = (
                endpoint("hs.sock"),
                endpoint("in.sock"),
                endpoint("out.sock"),
            );
            let mut cfg = test_config();
            cfg.realistic = false;
            cfg.role = Some(Role::Prefill);
            cfg.zmq_step_ms = step_ms;
            cfg.zmq_add_delay_ms = add_delay_ms;
            #[expect(
                clippy::disallowed_methods,
                reason = "serve loops until the test drops its handles"
            )]
            let _engine = tokio::spawn(serve(Arc::new(cfg), handshake.clone(), u32::from(index)));
            let mut transport =
                connect_handshake(&handshake, 1, &input, &output, Duration::from_secs(10))
                    .await
                    .expect("frontend handshake");
            let usage = serde_json::json!({"token_usage": 0.5});
            stated_load::replace(&format!("zmq:{index}"), Some(usage))
                .expect("a statement")
                .expect("the rank is known");

            let engine_id = transport.engines[0].engine_id.clone();
            let layout = VllmProtocol::read_layout(&transport.engines[0].ready_response);
            let request = EngineCoreRequest {
                request_id: "p".to_string(),
                prompt_token_ids: Some(vec![1, 2, 3]),
                ..Default::default()
            };
            let (payload, aux) = VllmProtocol::encode_add(&request, &layout).expect("an add");
            send_message(
                &mut transport.input_send,
                &engine_id,
                EngineCoreRequestType::Add.to_frame(),
                payload.into(),
                aux,
            )
            .await
            .expect("the add is sent");
            let (tx, mut batches) = mpsc::channel(4);
            #[expect(
                clippy::disallowed_methods,
                reason = "the loop ends with the socket, when the test drops the rank"
            )]
            let _outputs = tokio::spawn(run_output_loop::<VllmProtocol>(
                transport.output_socket,
                tx,
                layout,
            ));
            let batch = tokio::time::timeout(Duration::from_secs(10), batches.recv())
                .await
                .expect("an answer in ten seconds")
                .expect("the output loop runs")
                .expect("a batch");
            assert_eq!(batch.outputs.len(), 1, "the one answer");
            assert!(batch.outputs[0].finished(), "the one answer finished");
            assert!(
                batch.finished_request_ids.is_empty(),
                "no coordinator in handshake"
            );
            let load = batch.load.expect("the answer states the rank's load");
            assert_eq!(
                (load.num_running, load.kv_cache_usage),
                (running, 0.5),
                "an add delay of {add_delay_ms} ms, a step of {step_ms} ms"
            );
        }
    }

    #[tokio::test]
    async fn the_rank_an_override_names_runs_its_engine_with_its_own_pool() {
        let dir = tempfile::tempdir().unwrap();
        let endpoint = |name: &str| format!("ipc://{}", dir.path().join(name).display());
        let (handshake, input, output) = (
            endpoint("hs.sock"),
            endpoint("in.sock"),
            endpoint("out.sock"),
        );
        let index = 4_217;
        let name = format!("zmq:{index}");
        let cfg = Config {
            engine: EngineParams {
                kv_capacity_tokens: 131_072,
                ..EngineParams::default()
            },
            worker_kv_tokens: [(name.clone(), 65_536)].into(),
            ..test_config()
        };
        #[expect(
            clippy::disallowed_methods,
            reason = "serve loops until the test drops its handles"
        )]
        let _engine = tokio::spawn(serve(Arc::new(cfg), handshake.clone(), index));
        let _transport = connect_handshake(&handshake, 1, &input, &output, Duration::from_secs(10))
            .await
            .expect("frontend handshake");
        let deadline = Instant::now() + Duration::from_secs(10);
        let engine = loop {
            let found = fleet_engines()
                .into_iter()
                .find(|engine| engine.name() == name);
            if let Some(engine) = found {
                break engine;
            }
            assert!(Instant::now() < deadline, "the rank's engine did not start");
            tokio::time::sleep(Duration::from_millis(10)).await;
        };
        assert_eq!(engine.load().max_total_num_tokens, 65_536);
    }

    #[tokio::test]
    async fn a_load_mute_withholds_a_ranks_scheduler_stats() {
        let dir = tempfile::tempdir().unwrap();
        let endpoint = |name: &str| format!("ipc://{}", dir.path().join(name).display());
        let (handshake, input, output) = (
            endpoint("hs.sock"),
            endpoint("in.sock"),
            endpoint("out.sock"),
        );
        let index = 4_218;
        let name = format!("zmq:{index}");
        #[expect(
            clippy::disallowed_methods,
            reason = "serve loops until the test drops its handles"
        )]
        let _engine = tokio::spawn(serve(Arc::new(test_config()), handshake.clone(), index));
        let transport = connect_handshake(&handshake, 1, &input, &output, Duration::from_secs(10))
            .await
            .expect("frontend handshake");
        let client = EngineCoreClient::new(transport);
        let deadline = Instant::now() + Duration::from_secs(10);
        let engine = loop {
            let found = fleet_engines()
                .into_iter()
                .find(|engine| engine.name() == name);
            if let Some(engine) = found {
                break engine;
            }
            assert!(Instant::now() < deadline, "the rank's engine did not start");
            tokio::time::sleep(Duration::from_millis(10)).await;
        };
        for (on, stated) in [(true, false), (false, true)] {
            engine.fault_load_mute(on);
            prompt(&client, &format!("mute-{on}"), index).await;
            assert_eq!(client.engine_load(index).is_some(), stated, "on: {on}");
        }
    }

    fn batch_event_types(batches: &[RawBatch]) -> Vec<EngineCoreEventType> {
        batches
            .iter()
            .flat_map(|b| &b.outputs)
            .flat_map(|o| o.events.iter().flatten())
            .map(|e| e.r#type)
            .collect()
    }

    fn assert_no_stats_or_events(batches: &[RawBatch], tag: &str) -> Vec<f64> {
        assert!(!batches.is_empty(), "{tag}: expected at least one batch");
        let mut outputs = Vec::new();
        for (i, batch) in batches.iter().enumerate() {
            assert!(
                batch.load.is_none(),
                "{tag} batch {i}: expected no scheduler_stats, got {:?}",
                batch.load
            );
            for out in &batch.outputs {
                assert!(
                    out.events.is_none(),
                    "{tag} batch {i}: expected no events, got {:?}",
                    out.events
                );
                outputs.push(out.clone());
            }
        }
        assert_positive_monotonic_stamps(&outputs, tag)
    }

    #[tokio::test]
    async fn zmq_default_log_stats_emits_stats_and_events_and_load_mute_keeps_events() {
        let prompt_a: Vec<u32> = (1..=16).collect();
        let (mut ctrl_rank, ctrl_engine) = start_rank(linear_cfg(false, 0.0), 4_891, None).await;
        let ctrl_batches = run_req(&mut ctrl_rank, "ctrl-on", &prompt_a, 2).await;
        assert!(ctrl_batches.len() >= 2, "expected token + finish batches");
        assert!(
            ctrl_batches.iter().all(|b| b.load.is_some()),
            "default realistic rank sends scheduler_stats on every batch"
        );
        assert_eq!(
            batch_event_types(&ctrl_batches),
            vec![EngineCoreEventType::Queued, EngineCoreEventType::Scheduled],
            "default realistic rank sends Queued + Scheduled events"
        );
        ctrl_engine.fault_load_mute(true);
        let muted_batches = run_req(&mut ctrl_rank, "ctrl-muted", &prompt_a, 2).await;
        assert!(
            muted_batches.iter().all(|b| b.load.is_none()),
            "load-mute suppresses scheduler_stats"
        );
        assert_eq!(
            batch_event_types(&muted_batches),
            vec![EngineCoreEventType::Queued, EngineCoreEventType::Scheduled],
            "load-mute keeps scheduling events"
        );
        ctrl_rank.drain_shutdown().await;
    }

    #[tokio::test]
    async fn zmq_disable_log_stats_strips_realistic_normal_stated_scripted_and_engine_abort() {
        let prompt_a: Vec<u32> = (1..=16).collect();
        let real_idx = 4_892;
        let real_name = format!("zmq:{real_idx}");
        let mut real_cfg = linear_cfg(false, 0.0);
        real_cfg.zmq_disable_log_stats = true;
        let (mut real_rank, real_engine) = start_rank(real_cfg, real_idx, None).await;

        let real_batches = run_req(&mut real_rank, "real-gen", &prompt_a, 3).await;
        assert!(real_batches.len() >= 2, "expected token + finish batches");
        assert_no_stats_or_events(&real_batches, "realistic normal");
        let real_outs: Vec<&EngineCoreOutput> =
            real_batches.iter().flat_map(|b| &b.outputs).collect();
        let tok_count: usize = real_outs.iter().map(|o| o.new_token_ids.len()).sum();
        assert_eq!(tok_count, 3);
        let first_ps = real_outs[0]
            .prefill_stats
            .as_ref()
            .expect("first output keeps prefill_stats");
        assert_eq!(
            (
                first_ps.num_prompt_tokens,
                first_ps.num_computed_tokens,
                first_ps.num_cached_tokens
            ),
            (16, 16, 0)
        );
        assert!(real_outs[1..].iter().all(|o| o.prefill_stats.is_none()));
        assert_eq!(
            real_outs.last().unwrap().finish_reason,
            Some(EngineCoreFinishReason::Length)
        );

        let stated_body = serde_json::json!({"num_running_reqs": 5, "token_usage": 0.75});
        stated_load::replace(&real_name, Some(stated_body.clone()))
            .expect("valid statement")
            .expect("rank known");
        assert_eq!(
            stated_load::status(&real_name)
                .expect("rank status")
                .get("stated"),
            Some(&stated_body),
            "stated load remains visible via /admin/load/zmq:<index>"
        );
        let after_stated = run_req(&mut real_rank, "real-stated", &prompt_a, 2).await;
        assert_no_stats_or_events(&after_stated, "realistic with stated load");

        let scripted = Answer::parse(&serde_json::json!({
            "output_ids": [41, 42],
            "output_text": "",
            "finish_reason": "stop",
        }))
        .expect("scripted answer");
        script::enqueue(&real_name, vec![scripted]).expect("rank known");
        let scr_batches = run_req(&mut real_rank, "real-scripted", &prompt_a, 4).await;
        assert_no_stats_or_events(&scr_batches, "realistic scripted");
        let scr_outs: Vec<&EngineCoreOutput> =
            scr_batches.iter().flat_map(|b| &b.outputs).collect();
        let scr_ids: Vec<u32> = scr_outs
            .iter()
            .flat_map(|o| o.new_token_ids.iter().copied())
            .collect();
        assert_eq!(scr_ids, vec![41, 42]);
        let scr_ps = scr_outs[0]
            .prefill_stats
            .as_ref()
            .expect("scripted first output keeps prefill_stats");
        assert_eq!(
            (
                scr_ps.num_prompt_tokens,
                scr_ps.num_computed_tokens,
                scr_ps.num_cached_tokens
            ),
            (16, 16, 0)
        );

        real_engine.pause();
        real_rank.add("real-eng-abort", &prompt_a, 4).await;
        wait_in_flight(&real_engine, 1).await;
        real_engine.abort("real-eng-abort".into());
        let abort_batch = real_rank.recv_batch().await;
        assert_no_stats_or_events(std::slice::from_ref(&abort_batch), "realistic engine abort");
        assert_eq!(abort_batch.outputs.len(), 1);
        assert_eq!(abort_batch.outputs[0].request_id.as_str(), "real-eng-abort");
        assert_eq!(
            abort_batch.outputs[0].finish_reason,
            Some(EngineCoreFinishReason::Abort)
        );
        assert!(abort_batch.outputs[0].prefill_stats.is_none());
        wait_engine_idle(&real_engine).await;
        real_engine.resume();
        real_rank.drain_shutdown().await;
    }

    #[tokio::test]
    async fn zmq_disable_log_stats_strips_every_output_in_coalesced_stepped_batch() {
        let prompt_a: Vec<u32> = (1..=16).collect();
        let prompt_b: Vec<u32> = (101..=116).collect();
        let mut step_cfg = linear_cfg(false, 0.0);
        // Period exceeds the fast linear pass so both queued requests land in the same step batch.
        step_cfg.zmq_step_ms = 50;
        step_cfg.zmq_disable_log_stats = true;
        let (mut step_rank, step_engine) = start_rank(step_cfg, 4_893, None).await;
        step_engine.pause();
        step_rank.add("step-a", &prompt_a, 2).await;
        step_rank.add("step-b", &prompt_b, 2).await;
        wait_in_flight(&step_engine, 2).await;
        step_engine.resume();
        let mut step_batches = Vec::new();
        let (mut done_a, mut done_b) = (false, false);
        while !(done_a && done_b) {
            let batch = step_rank.recv_batch().await;
            for out in &batch.outputs {
                if out.request_id.as_str() == "step-a" && out.finished() {
                    done_a = true;
                }
                if out.request_id.as_str() == "step-b" && out.finished() {
                    done_b = true;
                }
            }
            step_batches.push(batch);
        }
        assert!(
            step_batches.iter().any(|b| b.outputs.len() >= 2),
            "expected a coalesced batch with >= 2 outputs: {:?}",
            step_batches
                .iter()
                .map(|b| b.outputs.len())
                .collect::<Vec<_>>()
        );
        let stamps = assert_no_stats_or_events(&step_batches, "realistic stepped multi-output");
        assert!(
            stamps.last().unwrap() > &stamps[0],
            "stepped batch timestamps did not advance: {stamps:?}"
        );
        step_rank.drain_shutdown().await;
    }

    #[tokio::test]
    async fn zmq_disable_log_stats_strips_canned_normal_and_scripted_with_stated_load() {
        let prompt_a: Vec<u32> = (1..=16).collect();
        let can_idx = 4_894;
        let can_name = format!("zmq:{can_idx}");
        let mut can_cfg = test_config();
        can_cfg.realistic = false;
        can_cfg.zmq_disable_log_stats = true;
        let mut can_rank = RawRank::start(can_cfg, can_idx).await;
        let can_stated = serde_json::json!({"num_running_reqs": 3, "token_usage": 0.5});
        stated_load::replace(&can_name, Some(can_stated.clone()))
            .expect("valid canned statement")
            .expect("canned rank known");
        assert_eq!(
            stated_load::status(&can_name)
                .expect("canned status")
                .get("stated"),
            Some(&can_stated)
        );
        let can_batches = run_req(&mut can_rank, "can-gen", &prompt_a, 2).await;
        assert_no_stats_or_events(&can_batches, "canned with stated load");
        assert!(
            can_batches
                .iter()
                .flat_map(|b| &b.outputs)
                .all(|o| o.prefill_stats.is_none()),
            "canned non-scripted request omits prefill_stats"
        );
        let can_script = Answer::parse(&serde_json::json!({
            "output_ids": [51, 52],
            "output_text": "",
            "finish_reason": "stop",
        }))
        .expect("canned script");
        script::enqueue(&can_name, vec![can_script]).expect("canned rank known");
        let can_scr = run_req(&mut can_rank, "can-scr", &prompt_a, 4).await;
        assert_no_stats_or_events(&can_scr, "canned scripted with stated load");
        let can_scr_ps = can_scr[0].outputs[0]
            .prefill_stats
            .as_ref()
            .expect("canned scripted keeps prefill_stats");
        assert_eq!(
            (
                can_scr_ps.num_prompt_tokens,
                can_scr_ps.num_computed_tokens,
                can_scr_ps.num_cached_tokens
            ),
            (16, 16, 0)
        );
        can_rank.drain_shutdown().await;
    }

    async fn start_rank(cfg: Config, index: u32, coord: Option<&str>) -> (RawRank, Engine) {
        let rank = match coord {
            None => within(RawRank::start(cfg, index), "start").await,
            Some(_) => RawRank::start_with_init(cfg, index, coord, None).await.0,
        };
        let engine = within(find_rank_engine(&format!("zmq:{index}")), "engine").await;
        (rank, engine)
    }

    async fn run_req(rank: &mut RawRank, id: &str, prompt: &[u32], max: u32) -> Vec<RawBatch> {
        run_req_with_logprobs(rank, id, prompt, max, None).await
    }

    async fn run_req_with_logprobs(
        rank: &mut RawRank,
        id: &str,
        prompt: &[u32],
        max: u32,
        logprobs: Option<i32>,
    ) -> Vec<RawBatch> {
        rank.add_with_logprobs(id, prompt, max, logprobs).await;
        let mut seen = Vec::new();
        loop {
            let batch = rank.recv_batch().await;
            let done = batch
                .outputs
                .iter()
                .any(|o| o.request_id.as_str() == id && o.finished());
            seen.push(batch);
            if done {
                return seen;
            }
        }
    }

    fn assert_error_terminal(batch: &RawBatch, id: &str, want_set: bool, tag: &str) {
        assert_eq!(batch.outputs.len(), 1, "{tag}: {:?}", batch.outputs);
        let out = &batch.outputs[0];
        assert_eq!(out.request_id.as_str(), id, "{tag}");
        assert!(out.new_token_ids.is_empty(), "{tag}");
        assert_eq!(
            out.finish_reason,
            Some(EngineCoreFinishReason::Error),
            "{tag}"
        );
        assert!(out.error.is_none(), "{tag}: {:?}", out.error);
        let want: Vec<&str> = if want_set { vec![id] } else { Vec::new() };
        assert_eq!(batch.finished_request_ids, want, "{tag}");
    }

    fn arm_fault_with_error(
        engine: &Engine,
        status: u16,
        stall_ms: u64,
        after: Option<u32>,
        err: bool,
        error: Option<ErrorCause>,
        n: u32,
    ) {
        engine
            .fault_fail(Some(RequestFault {
                status,
                stall: Duration::from_millis(stall_ms),
                after_tokens: after,
                finish_error: err,
                error,
                scope: FaultScope::Requests(n),
            }))
            .expect("armed");
    }

    fn arm_fault(
        engine: &Engine,
        status: u16,
        stall_ms: u64,
        after: Option<u32>,
        err: bool,
        n: u32,
    ) {
        arm_fault_with_error(engine, status, stall_ms, after, err, None, n);
    }

    fn want_request_error(code: &str, message: &str, retryable: bool) -> RequestError {
        serde_json::from_value(serde_json::json!({
            "code": code,
            "message": message,
            "retryable": retryable,
        }))
        .expect("RequestError fixture")
    }

    #[tokio::test]
    async fn a_realistic_rank_honors_status_faults_and_scopes() {
        let ids: Vec<u32> = (1..=16).collect();
        for (mode, coord, role, index) in [
            ("default", None, None, 4_500u32),
            (
                "coordinator",
                Some("ipc://coord-out.sock"),
                Some(Role::Decode),
                4_501,
            ),
        ] {
            let mut cfg = linear_cfg(false, 0.0);
            cfg.role = role;
            let (mut rank, engine) = start_rank(cfg, index, coord).await;
            let name = format!("zmq:{index}");

            arm_fault(&engine, 503, 0, None, false, 1);
            let failed = run_req(&mut rank, "st-1", &ids, 4).await;
            assert_eq!(failed.len(), 1, "{mode}: one batch");
            assert_error_terminal(&failed[0], "st-1", true, mode);
            assert!(failed[0].outputs[0].prefill_stats.is_none(), "{mode}");
            assert!(failed[0].outputs[0].events.is_none(), "{mode}");
            let load = engine.load();
            assert_eq!(
                (
                    engine.in_flight(),
                    load.num_running_reqs,
                    load.num_waiting_reqs,
                    load.num_used_tokens
                ),
                (0, 0, 0, 0),
                "{mode}"
            );
            assert!(
                crate::engine::records_since(0, usize::MAX)
                    .iter()
                    .all(|r| r.worker != name),
                "{mode}: engine never saw st-1"
            );
            let st = engine.fault_status();
            assert_eq!((st.failed_total, st.cut_total, st.fail), (1, 0, None));

            let ok = run_req(&mut rank, "st-ok", &ids, 4).await;
            assert_eq!(ok.len(), 5, "{mode}: 4 tokens + terminal");
            assert_eq!(
                ok[4].outputs[0].finish_reason,
                Some(EngineCoreFinishReason::Length)
            );
            let want_ok: Vec<&str> = if coord.is_some() {
                vec!["st-ok"]
            } else {
                Vec::new()
            };
            assert_eq!(ok[4].finished_request_ids, want_ok, "{mode}");
        }

        let (mut rank, engine) = start_rank(linear_cfg(false, 0.0), 4_502, None).await;
        arm_fault(&engine, 429, 0, None, false, 2);
        for id in ["c2-1", "c2-2"] {
            let got = run_req(&mut rank, id, &ids, 3).await;
            assert_eq!(got.len(), 1, "{id}");
            assert_error_terminal(&got[0], id, true, id);
        }
        assert_eq!(engine.fault_status().failed_total, 2);
        let served = run_req(&mut rank, "c2-3", &ids, 3).await;
        assert_eq!(
            served[3].outputs[0].finish_reason,
            Some(EngineCoreFinishReason::Length)
        );

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind");
        let port = listener.local_addr().expect("addr").port();
        let (stop_tx, stop_rx) = oneshot::channel::<()>();
        #[expect(
            clippy::disallowed_methods,
            reason = "stopped and joined before returning"
        )]
        let admin_task = tokio::spawn(admin::serve_with_listener_until(
            Arc::new(test_config()),
            listener,
            async move {
                let _ = stop_rx.await;
            },
        ));
        tls::install_crypto_provider();
        #[expect(clippy::disallowed_methods, reason = "crypto provider installed above")]
        let http = reqwest::Client::builder().no_proxy().build().expect("http");
        let base = format!("http://127.0.0.1:{port}/admin/fault/zmq:4502");
        within(http.post(format!("{base}/fail?status=500")).send(), "arm")
            .await
            .expect("arm")
            .error_for_status()
            .expect("200");
        for id in ["open-1", "open-2"] {
            let got = run_req(&mut rank, id, &ids, 2).await;
            assert_eq!(got.len(), 1, "{id}");
            assert_error_terminal(&got[0], id, true, id);
        }
        let body: serde_json::Value = within(http.get(&base).send(), "status")
            .await
            .expect("get")
            .error_for_status()
            .expect("200")
            .json()
            .await
            .expect("json");
        assert_eq!(
            (
                &body["workers"][0]["failed_total"],
                &body["workers"][0]["fail_status"]
            ),
            (&4.into(), &500.into())
        );
        within(http.post(format!("{base}/fail?status=0")).send(), "clear")
            .await
            .expect("clear")
            .error_for_status()
            .expect("200");
        let cleared = run_req(&mut rank, "open-ok", &ids, 2).await;
        assert_eq!(
            cleared[2].outputs[0].finish_reason,
            Some(EngineCoreFinishReason::Length)
        );
        let _ = stop_tx.send(());
        let _ = within(admin_task, "admin stop").await;
    }

    #[tokio::test]
    async fn a_stalled_request_does_not_block_the_input_loop_and_aborts_silently() {
        let ids: Vec<u32> = (1..=16).collect();
        let (mut rank, engine) = start_rank(linear_cfg(false, 0.0), 4_503, None).await;

        arm_fault(&engine, 0, 60_000, None, false, 1);
        rank.add("stall-abort", &ids, 4).await;
        let peer = run_req(&mut rank, "peer-fast", &ids, 2).await;
        assert_eq!(
            peer.len(),
            3,
            "peer served without waiting for the 60s stall"
        );
        assert_only_id(&peer, "peer-fast", "peer during stall");

        rank.abort(&["stall-abort"]).await;
        let seen = rank.finish_sentinel("after-stall-abort", &ids).await;
        assert_only_id(&seen, "after-stall-abort", "aborted stalled request");
        wait_engine_idle(&engine).await;
        assert!(
            crate::engine::records_since(0, usize::MAX)
                .iter()
                .all(|r| !(r.worker == "zmq:4503" && r.request_id == "stall-abort")),
            "engine never saw aborted stalled request"
        );
        let st = engine.fault_status();
        assert_eq!((st.stalled_total, st.failed_total), (1, 0));

        arm_fault(&engine, 503, 60_000, None, false, 1);
        rank.add("stall-err-abort", &ids, 4).await;
        rank.abort(&["stall-err-abort"]).await;
        let seen = rank.finish_sentinel("after-err-abort", &ids).await;
        assert_only_id(&seen, "after-err-abort", "aborted stalled status");
        let st = engine.fault_status();
        assert_eq!((st.stalled_total, st.failed_total), (2, 0));

        arm_fault(&engine, 0, 30, None, false, 1);
        let served = run_req(&mut rank, "stall-serve", &ids, 3).await;
        assert_eq!(served.len(), 4);
        assert_eq!(
            served[3].outputs[0].finish_reason,
            Some(EngineCoreFinishReason::Length)
        );

        arm_fault(&engine, 503, 20, None, false, 1);
        let failed = run_req(&mut rank, "stall-fail", &ids, 3).await;
        assert_eq!(failed.len(), 1);
        assert_error_terminal(&failed[0], "stall-fail", true, "stall then fail");
        rank.drain_shutdown().await;
        let st = engine.fault_status();
        assert_eq!((st.stalled_total, st.failed_total), (4, 1));
    }

    #[tokio::test]
    async fn a_delayed_add_status_fault_waits_for_landing_and_aborts_silently() {
        let ids: Vec<u32> = (1..=16).collect();
        let mut cfg = linear_cfg(false, 0.0);
        cfg.zmq_add_delay_ms = 50;
        let (mut rank, engine) = start_rank(cfg, 4_516, None).await;

        arm_fault(&engine, 503, 0, None, false, 1);
        let sent_at = Instant::now();
        let failed = run_req(&mut rank, "add-delay-fail", &ids, 4).await;
        assert!(
            sent_at.elapsed() >= Duration::from_millis(50),
            "delayed status must wait for zmq_add_delay_ms"
        );
        assert_eq!(failed.len(), 1);
        assert_error_terminal(&failed[0], "add-delay-fail", true, "delayed status");
        assert_eq!(engine.fault_status().failed_total, 1);

        arm_fault(&engine, 503, 0, None, false, 1);
        rank.add("add-delay-abort", &ids, 4).await;
        rank.abort(&["add-delay-abort"]).await;
        let seen = rank.finish_sentinel("after-add-delay-abort", &ids).await;
        assert_only_id(&seen, "after-add-delay-abort", "aborted delayed status");
        rank.drain_shutdown().await;
        assert_eq!(engine.fault_status().failed_total, 1);

        let mut held_cfg = linear_cfg(false, 0.0);
        held_cfg.zmq_add_delay_ms = 60_000;
        let (mut held_rank, held_engine) = start_rank(held_cfg, 4_518, None).await;
        arm_fault(&held_engine, 503, 0, None, false, 1);
        held_rank.add("held-add-abort", &ids, 4).await;
        within(
            async {
                while held_engine.fault_status().fail.is_some() {
                    tokio::time::sleep(Duration::from_millis(5)).await;
                }
            },
            "delayed status fault taken",
        )
        .await;
        tokio::time::sleep(Duration::from_millis(20)).await;
        assert_eq!(
            held_engine.fault_status().failed_total,
            0,
            "failure must not be recorded before landing"
        );
        assert!(
            held_rank.batches.try_recv().is_err(),
            "error batch must not be sent before landing"
        );
        held_rank.abort(&["held-add-abort"]).await;
        held_rank.drain_shutdown().await;
        assert_eq!(held_engine.fault_status().failed_total, 0);
    }

    #[tokio::test]
    async fn a_cut_ends_with_error_releases_load_and_respects_handshake_and_bounds() {
        let ids: Vec<u32> = (1..=32).collect();
        for (mode, coord, want_set, index) in [
            ("default", None, false, 4_504u32),
            ("coordinator", Some("ipc://coord-out.sock"), true, 4_505),
        ] {
            let (mut rank, engine) = start_rank(linear_cfg(true, 20.0), index, coord).await;

            arm_fault(&engine, 0, 0, Some(0), true, 1);
            let cut0 = run_req(&mut rank, "cut-0", &ids, 200).await;
            engine.pause();
            wait_engine_idle(&engine).await;
            engine.resume();
            assert_eq!(cut0.len(), 1, "{mode}: K=0 sends only terminal Error");
            assert_error_terminal(&cut0[0], "cut-0", want_set, mode);
            let load0 = cut0[0].load.expect("cut-0 load");
            assert_eq!((load0.num_running, load0.num_waiting), (0, 0), "{mode}");
            assert_eq!(load0.kv_cache_usage, 0.0, "{mode}");
            assert_eq!(
                cut0[0].outputs[0].prefill_stats, None,
                "{mode}: {:?}",
                cut0[0].outputs[0]
            );
            let st = engine.fault_status();
            assert_eq!((st.cut_total, st.failed_total), (1, 0));

            for (case, status, err, want_cuts) in [
                ("status-cut-2", 503u16, false, 2u64),
                ("finish-cut-2", 0, true, 3),
            ] {
                arm_fault(&engine, status, 0, Some(2), err, 1);
                let cut2 = run_req(&mut rank, case, &ids, 200).await;
                engine.pause();
                wait_engine_idle(&engine).await;
                engine.resume();
                assert_eq!(cut2.len(), 3, "{mode}/{case}: 2 tokens + terminal Error");
                for b in &cut2[..2] {
                    assert_eq!(
                        (
                            b.outputs.len(),
                            b.outputs[0].new_token_ids.len(),
                            b.outputs[0].finish_reason
                        ),
                        (1, 1, None)
                    );
                    assert!(b.finished_request_ids.is_empty(), "{mode}/{case}");
                }
                assert_error_terminal(&cut2[2], case, want_set, &format!("{mode}/{case}"));
                let load2 = cut2[2].load.expect("cut-2 load");
                assert_eq!(
                    (load2.num_running, load2.num_waiting),
                    (0, 0),
                    "{mode}/{case}"
                );
                assert_eq!(load2.kv_cache_usage, 0.0, "{mode}/{case}");
                assert!(cut2[2].outputs[0].prefill_stats.is_none());
                assert_eq!(engine.fault_status().cut_total, want_cuts);
            }

            let seen = rank.finish_sentinel("after-cut", &ids).await;
            assert_only_id(&seen, "after-cut", mode);

            arm_fault(&engine, 503, 0, Some(2), false, 1);
            let short = run_req(&mut rank, "within-k", &ids, 2).await;
            assert_eq!(short.len(), 3, "{mode}: 2 tokens + normal Length");
            assert_eq!(
                short[2].outputs[0].finish_reason,
                Some(EngineCoreFinishReason::Length)
            );
            assert_eq!(engine.fault_status().cut_total, 3, "{mode}: no cut counted");
        }
    }

    #[tokio::test]
    async fn a_cut_under_request_overhead_computes_no_tokens_past_k_plus_one() {
        let mut cfg = linear_cfg(true, 0.0);
        cfg.engine.block_size = 1;
        cfg.engine.request_overhead_ms = 200.0;
        cfg.engine.output_prefix = (901..=908).collect();
        let (mut rank, engine) = start_rank(cfg, 4_515, None).await;

        arm_fault(&engine, 503, 0, Some(2), false, 1);
        let cut2 = run_req(&mut rank, "ovh-cut-2", &[1, 2, 3, 4], 32).await;
        assert_eq!(cut2.len(), 3);
        assert_eq!(cut2[0].outputs[0].new_token_ids, [901]);
        assert_eq!(cut2[1].outputs[0].new_token_ids, [902]);
        assert_error_terminal(&cut2[2], "ovh-cut-2", false, "overhead K=2");
        let load2 = cut2[2].load.expect("overhead K=2 load");
        assert_eq!((load2.num_running, load2.num_waiting), (0, 0));
        assert_eq!(engine.fault_status().cut_total, 1);
        wait_engine_idle(&engine).await;
        assert_eq!(
            engine
                .cached_tokens_for(&[1, 2, 3, 4, 901, 902, 903, 904, 905, 999])
                .cached_blocks,
            6,
            "4 prompt blocks + 2 decode blocks flushed by pass 3 (exact 3 computed tokens)"
        );

        arm_fault(&engine, 0, 0, Some(0), true, 1);
        let cut0 = run_req(&mut rank, "ovh-cut-0", &[11, 12, 13, 14], 32).await;
        assert_eq!(cut0.len(), 1);
        assert_error_terminal(&cut0[0], "ovh-cut-0", false, "overhead K=0");
        let load0 = cut0[0].load.expect("overhead K=0 load");
        assert_eq!((load0.num_running, load0.num_waiting), (0, 0));
        assert_eq!(engine.fault_status().cut_total, 2);
        wait_engine_idle(&engine).await;
        assert_eq!(
            engine
                .cached_tokens_for(&[11, 12, 13, 14, 901, 902, 903, 999])
                .cached_blocks,
            4,
            "4 prompt blocks + 0 decode blocks (exact 1 computed token)"
        );
    }

    #[tokio::test]
    async fn a_cut_carries_the_swallowed_tokens_scheduling_events_on_its_terminal() {
        let ids: Vec<u32> = (1..=16).collect();
        let want = [EngineCoreEventType::Queued, EngineCoreEventType::Scheduled];
        let (mut rank, engine) = start_rank(linear_cfg(false, 0.0), 4_517, None).await;

        let ok = run_req(&mut rank, "ev-ok", &ids, 2).await;
        assert_eq!(ok.len(), 3);
        assert_events(&ok[0].outputs[0], &want, "no-fault first");

        arm_fault(&engine, 0, 0, Some(0), true, 1);
        let cut0 = run_req(&mut rank, "ev-cut-0", &ids, 4).await;
        assert_eq!(cut0.len(), 1);
        assert_error_terminal(&cut0[0], "ev-cut-0", false, "K=0");
        assert_events(&cut0[0].outputs[0], &want, "K=0 terminal");

        arm_fault(&engine, 503, 0, Some(2), false, 1);
        let cut2 = run_req(&mut rank, "ev-cut-2", &ids, 8).await;
        assert_eq!(cut2.len(), 3);
        assert_events(&cut2[0].outputs[0], &want, "K=2 first");
        assert!(cut2[1].outputs[0].events.is_none(), "K=2 second");
        assert_error_terminal(&cut2[2], "ev-cut-2", false, "K=2 terminal");
        assert!(cut2[2].outputs[0].events.is_none(), "K=2 terminal");
    }

    #[tokio::test]
    async fn a_cut_releases_the_running_slot_for_a_waiter_without_preemption() {
        let mut cfg = linear_cfg(false, 20.0);
        cfg.engine.max_running = 1;
        let (mut rank, engine) = start_rank(cfg, 4_507, None).await;
        let ids: Vec<u32> = (1..=16).collect();

        arm_fault(&engine, 0, 0, Some(2), true, 1);
        engine.pause();
        rank.add("runner", &ids, 200).await;
        wait_in_flight(&engine, 1).await;
        rank.add("waiter", &ids, 3).await;
        wait_in_flight(&engine, 2).await;
        engine.resume();

        let (mut run_t, mut wait_t) = (0usize, 0usize);
        let (mut run_f, mut wait_f) = (None, None);
        while run_f.is_none() || wait_f.is_none() {
            for out in rank.recv_batch().await.outputs {
                let (toks, fin) = match out.request_id.as_str() {
                    "runner" => (&mut run_t, &mut run_f),
                    "waiter" => (&mut wait_t, &mut wait_f),
                    other => panic!("unexpected {other}"),
                };
                *toks += out.new_token_ids.len();
                if out.finish_reason.is_some() {
                    *fin = out.finish_reason;
                }
            }
        }
        wait_engine_idle(&engine).await;
        assert_eq!((run_t, run_f), (2, Some(EngineCoreFinishReason::Error)));
        assert_eq!((wait_t, wait_f), (3, Some(EngineCoreFinishReason::Length)));
        assert_eq!(
            (
                engine.fault_status().cut_total,
                engine.load().num_preemptions
            ),
            (1, 0)
        );
    }

    #[tokio::test]
    async fn scripted_and_canned_ranks_ignore_the_request_fault_hook() {
        let ids: Vec<u32> = (1..=16).collect();

        let (mut scr_rank, scr_engine) = start_rank(linear_cfg(false, 0.0), 4_508, None).await;
        arm_fault(&scr_engine, 503, 0, None, false, 1);
        script::enqueue(
            "zmq:4508",
            vec![scripted_answer(&[71, 72], None, 0, "stop")],
        )
        .expect("enq");
        let scr = run_req(&mut scr_rank, "scr-1", &ids, 4).await;
        assert_eq!(
            (
                scr.len(),
                &scr[0].outputs[0].new_token_ids[..],
                &scr[1].outputs[0].new_token_ids[..]
            ),
            (2, &[71][..], &[72][..])
        );
        assert_eq!(
            scr[1].outputs[0].finish_reason,
            Some(EngineCoreFinishReason::Stop)
        );
        assert_eq!(
            scr_engine.fault_status().fail.map(|f| f.scope),
            Some(FaultScope::Requests(1))
        );
        assert_eq!(scr_engine.fault_status().failed_total, 0);
        let after = run_req(&mut scr_rank, "real-after-scr", &ids, 4).await;
        assert_error_terminal(&after[0], "real-after-scr", true, "after script");
        assert_eq!(scr_engine.fault_status().failed_total, 1);

        let mut can_cfg = test_config();
        can_cfg.realistic = false;
        can_cfg.output_tokens = 3;
        let mut can_rank = within(RawRank::start(can_cfg, 4_509), "canned").await;
        assert!(fleet_engines().iter().all(|e| e.name() != "zmq:4509"));
        let can = run_req(&mut can_rank, "can-1", &ids, 3).await;
        assert_eq!(
            (can.len(), can[3].outputs[0].finish_reason),
            (4, Some(EngineCoreFinishReason::Stop))
        );

        for (pf_idx, on_engine) in [(4_510u32, false), (4_511, true)] {
            let mut pf_cfg = test_config();
            pf_cfg.realistic = false;
            pf_cfg.role = Some(Role::Prefill);
            pf_cfg.prefill_engine = on_engine;
            let name = format!("zmq:{pf_idx}");
            let mut pf_rank = within(RawRank::start(pf_cfg, pf_idx), "canned prefill").await;
            assert!(fleet_engines().iter().all(|e| e.name() != name));
            let pf = run_req(&mut pf_rank, "canned-pf-1", &ids, 4).await;
            assert_eq!(
                (pf.len(), pf[0].outputs[0].finish_reason),
                (1, Some(EngineCoreFinishReason::Stop)),
                "canned prefill_engine={on_engine}"
            );
        }
    }

    async fn wait_fault_total(engine: &Engine, want: u64, tag: &str) {
        within(
            async {
                loop {
                    let st = engine.fault_status();
                    if st.failed_total + st.cut_total >= want {
                        return;
                    }
                    tokio::time::sleep(Duration::from_millis(2)).await;
                }
            },
            tag,
        )
        .await;
    }

    #[tokio::test]
    async fn a_prefill_rank_honors_status_cut_and_finish_error_across_modes_and_handshakes() {
        let want_events = [EngineCoreEventType::Queued, EngineCoreEventType::Scheduled];
        let modes = [
            ("short/default", false, None, false, 4_700u32),
            (
                "short/coordinator",
                false,
                Some("ipc://coord-out.sock"),
                true,
                4_701,
            ),
            ("engine/default", true, None, false, 4_702),
            (
                "engine/coordinator",
                true,
                Some("ipc://coord-out.sock"),
                true,
                4_703,
            ),
        ];

        for (tag, on_engine, coord, want_set, index) in modes {
            let mut cfg = linear_cfg(true, 0.0);
            cfg.role = Some(Role::Prefill);
            cfg.prefill_engine = on_engine;
            let (mut rank, engine) = start_rank(cfg, index, coord).await;
            let name = format!("zmq:{index}");
            let base = 70_000 + index * 1_000;
            let mk_prompt =
                |slot: u32| -> Vec<u32> { (base + slot * 64..base + slot * 64 + 40).collect() };
            let has_record = |id: &str| {
                crate::engine::records_since(0, usize::MAX)
                    .iter()
                    .any(|r| r.worker == name && r.request_id == id)
            };
            let want_ids = |id: &'static str| -> Vec<&'static str> {
                if want_set {
                    vec![id]
                } else {
                    Vec::new()
                }
            };

            let p_ok = mk_prompt(0);
            let ok = run_req(&mut rank, "pf-ok", &p_ok, 4).await;
            assert_eq!(ok.len(), 1, "{tag}: unarmed");
            assert_eq!(
                (
                    ok[0].outputs[0].new_token_ids.is_empty(),
                    ok[0].outputs[0].finish_reason,
                    ok[0].outputs[0].prefill_stats.is_some(),
                ),
                (true, Some(EngineCoreFinishReason::Stop), on_engine),
                "{tag}: unarmed"
            );
            assert_eq!(
                ok[0].finished_request_ids,
                want_ids("pf-ok"),
                "{tag}: unarmed"
            );
            if on_engine {
                assert_events(&ok[0].outputs[0], &want_events, &format!("{tag}: unarmed"));
            } else {
                assert!(ok[0].outputs[0].events.is_none(), "{tag}: unarmed");
            }

            // Queued scripts must remain ignored on prefill ranks even while a fault is armed.
            script::enqueue(&name, vec![scripted_answer(&[81, 82], None, 0, "stop")])
                .expect("enqueue script");
            let p_status = mk_prompt(1);
            arm_fault(&engine, 503, 0, None, false, 1);
            let st_fail = run_req(&mut rank, "pf-status", &p_status, 4).await;
            assert_eq!(st_fail.len(), 1, "{tag}: status");
            assert_error_terminal(&st_fail[0], "pf-status", true, &format!("{tag}: status"));
            assert!(st_fail[0].outputs[0].prefill_stats.is_none(), "{tag}");
            assert!(st_fail[0].outputs[0].events.is_none(), "{tag}");
            wait_engine_idle(&engine).await;
            wait_fault_total(&engine, 1, &format!("{tag}: status count")).await;
            let st = engine.fault_status();
            assert_eq!(
                (st.fail.is_none(), st.failed_total, st.cut_total),
                (true, 1, 0),
                "{tag}"
            );
            assert!(!has_record("pf-status"), "{tag}: status must not record");
            assert_eq!(
                engine.cached_tokens_for(&p_status).cached_blocks,
                0,
                "{tag}: status must not cache"
            );

            // count=1 was consumed by that one prefill request; the next request serves normally.
            let p_after = mk_prompt(2);
            let after_status = run_req(&mut rank, "pf-after-status", &p_after, 4).await;
            assert_eq!(
                (after_status.len(), after_status[0].outputs[0].finish_reason),
                (1, Some(EngineCoreFinishReason::Stop)),
                "{tag}: after count=1 status"
            );

            // A status with after_tokens (without finish=error) is refused before the engine,
            // carries finished_requests unconditionally, counts under cut_total, and leaves no
            // engine record or cached block.
            let p_cut = mk_prompt(3);
            arm_fault(&engine, 502, 0, Some(4), false, 1);
            let cut_fail = run_req(&mut rank, "pf-status-cut", &p_cut, 4).await;
            assert_eq!(cut_fail.len(), 1, "{tag}: status+after_tokens");
            assert_error_terminal(
                &cut_fail[0],
                "pf-status-cut",
                true,
                &format!("{tag}: status+after_tokens"),
            );
            assert!(cut_fail[0].outputs[0].prefill_stats.is_none(), "{tag}");
            assert!(cut_fail[0].outputs[0].events.is_none(), "{tag}");
            wait_engine_idle(&engine).await;
            wait_fault_total(&engine, 2, &format!("{tag}: status+after_tokens count")).await;
            let st = engine.fault_status();
            assert_eq!(
                (st.fail.is_none(), st.failed_total, st.cut_total),
                (true, 1, 1),
                "{tag}: status+after_tokens counters"
            );
            assert!(
                !has_record("pf-status-cut"),
                "{tag}: status+after_tokens must not record"
            );
            assert_eq!(
                engine.cached_tokens_for(&p_cut).cached_blocks,
                0,
                "{tag}: status+after_tokens must not cache"
            );

            // finish=error (both alone and winning over an accompanying status) obeys
            // include_finished_set on both modes, counts under cut_total, and runs the prompt on
            // the engine only when prefill_engine=true.
            for (case, status, slot, want_cuts) in [
                ("pf-fin-err", 0u16, 4u32, 2u64),
                ("pf-fin-err-over-status", 503, 5, 3),
            ] {
                let prompt = mk_prompt(slot);
                arm_fault(&engine, status, 0, Some(0), true, 1);
                let out = run_req(&mut rank, case, &prompt, 4).await;
                assert_eq!(out.len(), 1, "{tag}/{case}");
                assert_error_terminal(&out[0], case, want_set, &format!("{tag}/{case}"));
                assert!(out[0].outputs[0].prefill_stats.is_none(), "{tag}/{case}");
                wait_engine_idle(&engine).await;
                wait_fault_total(&engine, 1 + want_cuts, &format!("{tag}/{case}: count")).await;
                let st = engine.fault_status();
                assert_eq!(
                    (st.fail.is_none(), st.failed_total, st.cut_total),
                    (true, 1, want_cuts),
                    "{tag}/{case}: counters"
                );
                if on_engine {
                    assert_events(&out[0].outputs[0], &want_events, &format!("{tag}/{case}"));
                    assert!(out[0].load.is_some(), "{tag}/{case}: scheduler stats");
                    assert!(has_record(case), "{tag}/{case}: engine recorded prompt");
                    assert_eq!(
                        engine.cached_tokens_for(&prompt).cached_blocks,
                        2,
                        "{tag}/{case}: engine cached 2 full blocks of 40-token prompt"
                    );
                } else {
                    assert!(out[0].outputs[0].events.is_none(), "{tag}/{case}");
                    assert!(
                        !has_record(case),
                        "{tag}/{case}: short-circuit must not record"
                    );
                    assert_eq!(
                        engine.cached_tokens_for(&prompt).cached_blocks,
                        0,
                        "{tag}/{case}: short-circuit must not cache"
                    );
                }
            }

            let after_fin = run_req(&mut rank, "pf-after-fin", &mk_prompt(6), 4).await;
            assert_eq!(
                (after_fin.len(), after_fin[0].outputs[0].finish_reason),
                (1, Some(EngineCoreFinishReason::Stop)),
                "{tag}: after count=1 finish=error"
            );

            // Stall-only completes Stop with include_finished_set and moves no failure/cut count.
            let p_stall = mk_prompt(7);
            arm_fault(&engine, 0, 30, None, false, 1);
            let stalled = run_req(&mut rank, "pf-stall-ok", &p_stall, 4).await;
            assert_eq!(stalled.len(), 1, "{tag}: stall-only");
            assert_eq!(
                (
                    stalled[0].outputs[0].new_token_ids.is_empty(),
                    stalled[0].outputs[0].finish_reason,
                    stalled[0].outputs[0].prefill_stats.is_some(),
                ),
                (true, Some(EngineCoreFinishReason::Stop), on_engine),
                "{tag}: stall-only"
            );
            assert_eq!(
                stalled[0].finished_request_ids,
                want_ids("pf-stall-ok"),
                "{tag}: stall-only"
            );
            wait_engine_idle(&engine).await;
            let st = engine.fault_status();
            assert_eq!(
                (
                    st.fail.is_none(),
                    st.stalled_total,
                    st.failed_total,
                    st.cut_total
                ),
                (true, 1, 1, 3),
                "{tag}: stall-only counters"
            );
            rank.drain_shutdown().await;
        }
    }

    #[tokio::test]
    async fn a_prefill_rank_stall_and_add_delay_do_not_block_peers_and_abort_or_die_silently() {
        use zeromq::prelude::SocketRecv;

        for (tag, on_engine, idx_stall, idx_dead) in [
            ("short", false, 4_704u32, 4_708u32),
            ("engine", true, 4_705, 4_709),
        ] {
            let mut cfg = linear_cfg(true, 0.0);
            cfg.role = Some(Role::Prefill);
            cfg.prefill_engine = on_engine;
            let (mut rank, engine) = start_rank(cfg, idx_stall, None).await;
            let name = format!("zmq:{idx_stall}");
            let prompt: Vec<u32> =
                (80_000 + idx_stall * 100..80_000 + idx_stall * 100 + 40).collect();

            // Stall-only does not block a concurrent peer and cancels silently on frontend Abort.
            arm_fault(&engine, 0, 60_000, None, false, 1);
            rank.add("pf-stall-abort", &prompt, 4).await;
            let peer = run_req(&mut rank, "pf-peer", &prompt, 4).await;
            assert_eq!(
                (peer.len(), peer[0].outputs[0].finish_reason),
                (1, Some(EngineCoreFinishReason::Stop)),
                "{tag}: peer served during 60s prefill stall"
            );
            assert_only_id(&peer, "pf-peer", &format!("{tag}: peer"));

            rank.abort(&["pf-stall-abort"]).await;
            let seen = rank.finish_sentinel("pf-after-stall-abort", &prompt).await;
            assert_only_id(
                &seen,
                "pf-after-stall-abort",
                &format!("{tag}: stall abort"),
            );
            wait_engine_idle(&engine).await;
            assert!(
                crate::engine::records_since(0, usize::MAX)
                    .iter()
                    .all(|r| !(r.worker == name && r.request_id == "pf-stall-abort")),
                "{tag}: engine never saw aborted stalled prefill"
            );

            // Frontend Abort during stall cancels status, status+after_tokens, and finish=error
            // with no output and neither failed_total nor cut_total moved (stalled_total still
            // counts when Engine::inject takes the fault).
            for (case, status, after, err, want_stalled) in [
                ("pf-status-abort", 503u16, None, false, 2u64),
                ("pf-status-cut-abort", 502, Some(4), false, 3),
                ("pf-fin-err-abort", 0, Some(0), true, 4),
            ] {
                arm_fault(&engine, status, 60_000, after, err, 1);
                rank.add(case, &prompt, 4).await;
                within(
                    async {
                        while engine.fault_status().fail.is_some() {
                            tokio::time::sleep(Duration::from_millis(5)).await;
                        }
                    },
                    case,
                )
                .await;
                rank.abort(&[case]).await;
                let sentinel = format!("after-{case}");
                let seen = rank.finish_sentinel(&sentinel, &prompt).await;
                assert_only_id(&seen, &sentinel, &format!("{tag}/{case}"));
                let st = engine.fault_status();
                assert_eq!(
                    (st.stalled_total, st.failed_total, st.cut_total),
                    (want_stalled, 0, 0),
                    "{tag}/{case}: failed_total and cut_total must not move on abort"
                );
            }
            rank.drain_shutdown().await;

            // engine-dead during a prefill stall sends ENGINE_CORE_DEAD with no per-request
            // output and neither failed_total nor cut_total moved.
            let dir = tempfile::tempdir().expect("tempdir");
            let ep = |n: &str| format!("ipc://{}", dir.path().join(n).display());
            let (hs, inp, out) = (ep("hs.sock"), ep("in.sock"), ep("out.sock"));
            let mut dead_cfg = linear_cfg(false, 0.0);
            dead_cfg.role = Some(Role::Prefill);
            dead_cfg.prefill_engine = on_engine;
            let (_stop, mut tasks) = spawn_ranks(Arc::new(dead_cfg), &hs, &[idx_dead]);
            let task = tasks.pop().expect("rank task");
            let mut transport = connect_handshake(&hs, 1, &inp, &out, Duration::from_secs(10))
                .await
                .expect("handshake");
            let engine_id = transport.engines[0].engine_id.clone();
            let layout = VllmProtocol::read_layout(&transport.engines[0].ready_response);
            let mut input_recv = transport.input_recv;
            #[expect(clippy::disallowed_methods, reason = "aborted before test returns")]
            let recv_driver = tokio::spawn(async move { while input_recv.recv().await.is_ok() {} });
            let dead_name = format!("zmq:{idx_dead}");
            let dead_engine = find_rank_engine(&dead_name).await;

            arm_fault(&dead_engine, 503, 60_000, None, false, 1);
            send_raw_add(
                &mut transport.input_send,
                &engine_id,
                &layout,
                "pf-dead-stall",
                &prompt,
                4,
            )
            .await;
            within(
                async {
                    while dead_engine.fault_status().fail.is_some() {
                        tokio::time::sleep(Duration::from_millis(5)).await;
                    }
                },
                "dead stall taken",
            )
            .await;
            assert!(send_engine_dead(&dead_name), "{tag}: engine-dead fired");
            let frames = within(transport.output_socket.recv(), "dead frame")
                .await
                .expect("raw recv")
                .into_vec();
            assert_eq!(
                frames.len(),
                1,
                "{tag}: ENGINE_CORE_DEAD must be the first and only frame"
            );
            assert_eq!(frames[0].as_ref(), ENGINE_CORE_DEAD_SENTINEL, "{tag}");
            within(task, "dead task exit").await.expect("task exit");
            let st = dead_engine.fault_status();
            assert_eq!(
                (st.failed_total, st.cut_total),
                (0, 0),
                "{tag}: dead counters"
            );
            recv_driver.abort();
        }

        // Armed short-circuit prefill waits zmq_add_delay_ms before sending/counting and aborts
        // silently during that wait.
        let prompt: Vec<u32> = (81_000..81_040).collect();
        let mut delay_cfg = linear_cfg(false, 0.0);
        delay_cfg.role = Some(Role::Prefill);
        delay_cfg.prefill_engine = false;
        delay_cfg.zmq_add_delay_ms = 50;
        let (mut delay_rank, delay_engine) = start_rank(delay_cfg, 4_706, None).await;
        arm_fault(&delay_engine, 503, 0, None, false, 1);
        let sent_at = Instant::now();
        let delayed = run_req(&mut delay_rank, "pf-delay-fail", &prompt, 4).await;
        assert!(
            sent_at.elapsed() >= Duration::from_millis(50),
            "armed short-circuit prefill must wait zmq_add_delay_ms"
        );
        assert_error_terminal(&delayed[0], "pf-delay-fail", true, "delayed prefill fail");
        wait_fault_total(&delay_engine, 1, "pf-delay-fail count").await;
        assert_eq!(delay_engine.fault_status().failed_total, 1);
        delay_rank.drain_shutdown().await;

        let mut held_cfg = linear_cfg(false, 0.0);
        held_cfg.role = Some(Role::Prefill);
        held_cfg.prefill_engine = false;
        held_cfg.zmq_add_delay_ms = 60_000;
        let (mut held_rank, held_engine) = start_rank(held_cfg, 4_710, None).await;
        arm_fault(&held_engine, 503, 0, None, false, 1);
        held_rank.add("pf-held-add-abort", &prompt, 4).await;
        within(
            async {
                while held_engine.fault_status().fail.is_some() {
                    tokio::time::sleep(Duration::from_millis(5)).await;
                }
            },
            "held prefill fault taken",
        )
        .await;
        tokio::time::sleep(Duration::from_millis(20)).await;
        assert_eq!(held_engine.fault_status().failed_total, 0);
        assert!(held_rank.batches.try_recv().is_err());
        held_rank.abort(&["pf-held-add-abort"]).await;
        held_rank.drain_shutdown().await;
        assert_eq!(held_engine.fault_status().failed_total, 0);

        // Internal Engine::abort under prefill_engine=true with finish=error armed emits Abort
        // (not Error) and leaves cut_total at 0.
        let mut ab_cfg = linear_cfg(false, 0.0);
        ab_cfg.role = Some(Role::Prefill);
        ab_cfg.prefill_engine = true;
        let (mut ab_rank, ab_engine) = start_rank(ab_cfg, 4_707, None).await;
        ab_engine.pause();
        arm_fault(&ab_engine, 0, 0, Some(0), true, 1);
        ab_rank.add("pf-internal-abort", &prompt, 4).await;
        wait_in_flight(&ab_engine, 1).await;
        ab_engine.abort("pf-internal-abort".to_string());
        ab_engine.resume();
        let ab = ab_rank.recv_batch().await;
        assert_eq!(ab.outputs.len(), 1);
        assert_eq!(
            (
                ab.outputs[0].request_id.as_str(),
                ab.outputs[0].finish_reason,
                ab.outputs[0].prefill_stats.is_none(),
            ),
            (
                "pf-internal-abort",
                Some(EngineCoreFinishReason::Abort),
                true,
            )
        );
        assert_eq!(ab.finished_request_ids, vec!["pf-internal-abort"]);
        wait_engine_idle(&ab_engine).await;
        assert_eq!(ab_engine.fault_status().cut_total, 0);
        ab_rank.drain_shutdown().await;
    }

    #[tokio::test]
    async fn a_prefill_rank_fault_surfaces_internal_through_the_servicer() {
        let prompt: Vec<u32> = (28_000..28_032).collect();
        let gen_req = |id: &str| vllm::GenerateRequest {
            request_id: id.to_string(),
            input: Some(vllm::generate_request::Input::Tokenized(
                vllm::TokenizedInput {
                    input_ids: prompt.clone(),
                    ..Default::default()
                },
            )),
            sampling_params: Some(vllm::SamplingParams {
                max_tokens: Some(4),
                ..Default::default()
            }),
            stream: true,
            ..Default::default()
        };

        for (index, on_engine) in [(4_711u32, false), (4_712, true)] {
            let mut cfg = prefill_engine_cfg(false, 100_000.0);
            cfg.prefill_engine = on_engine;
            let mut srv = ServicerRank::start(cfg, index).await;
            let engine = find_rank_engine(&format!("zmq:{index}")).await;

            for (case, status, after, err, want_failed, want_cut) in [
                ("srv-pf-status", 503u16, None, false, 1u64, 0u64),
                ("srv-pf-fin-err", 0, Some(0), true, 1, 1),
            ] {
                arm_fault(&engine, status, 0, after, err, 1);
                let mut stream = srv
                    .client
                    .generate(gen_req(case))
                    .await
                    .expect("generate rpc")
                    .into_inner();
                let err_status = loop {
                    match within(stream.message(), case).await {
                        Ok(Some(_)) => continue,
                        Ok(None) => panic!("{case} (prefill_engine={on_engine}): expected error"),
                        Err(status) => break status,
                    }
                };
                assert_eq!(
                    err_status.code(),
                    tonic::Code::Internal,
                    "{case} (prefill_engine={on_engine}): {err_status}"
                );
                assert!(
                    err_status
                        .message()
                        .contains("engine finished the request with an error"),
                    "{case} (prefill_engine={on_engine}): {}",
                    err_status.message()
                );
                wait_fault_total(&engine, want_failed + want_cut, case).await;
                let st = engine.fault_status();
                assert_eq!(
                    (st.failed_total, st.cut_total),
                    (want_failed, want_cut),
                    "{case} (prefill_engine={on_engine})"
                );
            }

            let ok = ServicerRank::send(&mut srv.client, "srv-pf-ok", &prompt, 4).await;
            assert_eq!(ok.len(), 1, "prefill_engine={on_engine}");
            match &ok[0].response {
                Some(vllm::generate_response::Response::Complete(c)) => {
                    assert_eq!(c.finish_reason, "stop", "prefill_engine={on_engine}");
                }
                other => panic!("prefill_engine={on_engine}: expected Complete, got {other:?}"),
            }
            srv.shutdown().await;
        }
    }

    #[tokio::test]
    async fn a_stepped_fault_counts_only_when_its_terminal_is_pushed() {
        use zeromq::prelude::SocketRecv;

        let prompt: Vec<u32> = (83_000..83_032).collect();

        // 1. Frontend Abort before the first step drops queued fault terminals without moving
        // failed_total or cut_total across regular and both prefill modes.
        for (tag, role, prefill_engine, index) in [
            ("regular", None, false, 4_713u32),
            ("prefill-short", Some(Role::Prefill), false, 4_714),
            ("prefill-engine", Some(Role::Prefill), true, 4_715),
        ] {
            let dir = tempfile::tempdir().expect("tempdir");
            let ep = |n: &str| format!("ipc://{}", dir.path().join(n).display());
            let (hs, inp, out) = (ep("hs.sock"), ep("in.sock"), ep("out.sock"));
            let mut cfg = linear_cfg(false, 0.0);
            cfg.role = role;
            cfg.prefill_engine = prefill_engine;
            cfg.zmq_step_ms = 60_000;
            let (stop, mut tasks) = spawn_ranks(Arc::new(cfg), &hs, &[index]);
            let task = tasks.pop().expect("rank task");
            let transport = connect_handshake(&hs, 1, &inp, &out, Duration::from_secs(10))
                .await
                .expect("handshake");
            let eid = transport.engines[0].engine_id.clone();
            let client = EngineCoreClient::new(transport);
            let engine = find_rank_engine(&format!("zmq:{index}")).await;

            let mut cases = vec![
                ("step-abort-status", 503u16, None, false),
                ("step-abort-cut", 0, Some(0), true),
            ];
            if role == Some(Role::Prefill) {
                cases.push(("step-abort-status-cut", 502, Some(4), false));
            }
            for (case, status, after, err) in cases {
                arm_fault(&engine, status, 0, after, err, 1);
                let mut stream = within(
                    client.submit(EngineCoreRequest {
                        request_id: case.into(),
                        prompt_token_ids: Some(prompt.clone()),
                        ..Default::default()
                    }),
                    case,
                )
                .await
                .expect("submit");
                within(
                    async {
                        while engine.fault_status().fail.is_some() {
                            tokio::time::sleep(Duration::from_millis(5)).await;
                        }
                    },
                    case,
                )
                .await;
                wait_engine_idle(&engine).await;
                // The reply leaves the writer after everything the input loop sent before it: a
                // refusal (and short-circuit prefill cut) is queued in StepQueue by now, while an
                // engine-backed forwarder's cut may still be on its way.
                assert_utility_failed(
                    client
                        .call_utility(&eid, "probe_queued", vec![], Duration::from_secs(5))
                        .await,
                    "no such method",
                );
                let st = engine.fault_status();
                assert_eq!(
                    (st.failed_total, st.cut_total),
                    (0, 0),
                    "{tag}/{case}: terminal must not count before push"
                );
                client.abort(&eid, case).await.expect("abort");
                // The reply leaves the writer after Abort has been read and Control::Abort drained
                // from StepQueue before shutdown.
                assert_utility_failed(
                    client
                        .call_utility(&eid, "probe_aborted", vec![], Duration::from_secs(5))
                        .await,
                    "no such method",
                );
                assert!(
                    !matches!(within(stream.next(), "aborted stream").await, Some(Ok(_))),
                    "{tag}/{case}: aborted terminal must produce no output"
                );
                assert_eq!(
                    rank_output_counts(&format!("zmq:{index}"))
                        .expect("counts")
                        .read(),
                    (0, 0),
                    "{tag}/{case}: zero output batches or entries pushed on the wire"
                );
                let st = engine.fault_status();
                assert_eq!(
                    (st.failed_total, st.cut_total),
                    (0, 0),
                    "{tag}/{case}: aborted terminal must not count"
                );
            }
            let _ = stop.send(true);
            within(task, "drain stepped abort").await.expect("task ok");
            drop(client);
            let st = engine.fault_status();
            assert_eq!((st.failed_total, st.cut_total), (0, 0), "{tag}: drained");
        }

        // 2. engine-dead before the first step sends ENGINE_CORE_DEAD without moving failed_total
        // or cut_total for queued terminals.
        for (tag, role, prefill_engine, status, after, err, index) in [
            ("regular-status", None, false, 503u16, None, false, 4_716u32),
            (
                "prefill-short-status",
                Some(Role::Prefill),
                false,
                503,
                None,
                false,
                4_717,
            ),
            (
                "prefill-engine-status",
                Some(Role::Prefill),
                true,
                503,
                None,
                false,
                4_718,
            ),
            (
                "prefill-engine-cut",
                Some(Role::Prefill),
                true,
                0,
                Some(0),
                true,
                4_719,
            ),
        ] {
            let dir = tempfile::tempdir().expect("tempdir");
            let ep = |n: &str| format!("ipc://{}", dir.path().join(n).display());
            let (hs, inp, out) = (ep("hs.sock"), ep("in.sock"), ep("out.sock"));
            let mut cfg = linear_cfg(false, 0.0);
            cfg.role = role;
            cfg.prefill_engine = prefill_engine;
            cfg.zmq_step_ms = 60_000;
            let (_stop, mut tasks) = spawn_ranks(Arc::new(cfg), &hs, &[index]);
            let task = tasks.pop().expect("rank task");
            let mut transport = connect_handshake(&hs, 1, &inp, &out, Duration::from_secs(10))
                .await
                .expect("handshake");
            let engine_id = transport.engines[0].engine_id.clone();
            let layout = VllmProtocol::read_layout(&transport.engines[0].ready_response);
            let mut input_recv = transport.input_recv;
            #[expect(clippy::disallowed_methods, reason = "aborted before test returns")]
            let recv_driver = tokio::spawn(async move { while input_recv.recv().await.is_ok() {} });
            let name = format!("zmq:{index}");
            let engine = find_rank_engine(&name).await;

            arm_fault(&engine, status, 0, after, err, 1);
            send_raw_add(
                &mut transport.input_send,
                &engine_id,
                &layout,
                "step-dead",
                &prompt,
                4,
            )
            .await;
            within(
                async {
                    while engine.fault_status().fail.is_some() {
                        tokio::time::sleep(Duration::from_millis(5)).await;
                    }
                },
                tag,
            )
            .await;
            wait_engine_idle(&engine).await;
            tokio::time::sleep(Duration::from_millis(20)).await;
            assert_eq!(
                (
                    engine.fault_status().failed_total,
                    engine.fault_status().cut_total
                ),
                (0, 0),
                "{tag}: queued before engine-dead"
            );
            assert!(send_engine_dead(&name), "{tag}: engine-dead fired");
            let frames = within(transport.output_socket.recv(), tag)
                .await
                .expect("raw recv")
                .into_vec();
            assert_eq!(frames.len(), 1, "{tag}: dead sentinel only");
            assert_eq!(frames[0].as_ref(), ENGINE_CORE_DEAD_SENTINEL, "{tag}");
            within(task, tag).await.expect("rank task exit");
            assert_eq!(
                (
                    engine.fault_status().failed_total,
                    engine.fault_status().cut_total
                ),
                (0, 0),
                "{tag}: engine-dead must not move counters"
            );
            recv_driver.abort();
        }

        // 3. When the step pushes the terminal, failed_total and cut_total each move exactly once.
        for (tag, role, prefill_engine, index) in [
            ("regular", None, false, 4_720u32),
            ("prefill-short", Some(Role::Prefill), false, 4_721),
            ("prefill-engine", Some(Role::Prefill), true, 4_722),
        ] {
            let mut cfg = linear_cfg(false, 0.0);
            cfg.role = role;
            cfg.prefill_engine = prefill_engine;
            cfg.zmq_step_ms = 30;
            let (mut rank, engine) = start_rank(cfg, index, None).await;

            arm_fault(&engine, 503, 0, None, false, 1);
            let failed = run_req(&mut rank, "step-push-status", &prompt, 4).await;
            assert_eq!(failed.len(), 1, "{tag}: status batch");
            assert_error_terminal(&failed[0], "step-push-status", true, tag);
            within(
                async {
                    while engine.fault_status().failed_total != 1 {
                        tokio::time::sleep(Duration::from_millis(2)).await;
                    }
                },
                "failed_total reaches 1",
            )
            .await;

            arm_fault(&engine, 0, 0, Some(0), true, 1);
            let cut = run_req(&mut rank, "step-push-cut", &prompt, 4).await;
            assert_eq!(cut.len(), 1, "{tag}: cut batch");
            assert_error_terminal(&cut[0], "step-push-cut", false, tag);
            within(
                async {
                    while engine.fault_status().cut_total != 1 {
                        tokio::time::sleep(Duration::from_millis(2)).await;
                    }
                },
                "cut_total reaches 1",
            )
            .await;

            tokio::time::sleep(Duration::from_millis(70)).await;
            let st = engine.fault_status();
            assert_eq!(
                (st.failed_total, st.cut_total),
                (1, 1),
                "{tag}: counted once and never repeated"
            );
            rank.drain_shutdown().await;
        }

        // 4. OutputGate::accept drops a pending count when its sequence was aborted before accept.
        let (tx, rx) = mpsc::unbounded_channel();
        let mut gate = OutputGate::new(rx, None, OpenRequests::of(false));
        let _ = tx.send(Control::Admit {
            seq: 1,
            request_id: "aborted-early".into(),
            lands: None,
        });
        let _ = tx.send(Control::Abort {
            request_id: "aborted-early".into(),
        });
        let counter = Arc::new(AtomicU64::new(0));
        assert!(gate
            .accept(
                OutMsg::Forwarded {
                    seq: 1,
                    message: terminal_batch(
                        0,
                        "aborted-early".into(),
                        EngineCoreFinishReason::Error,
                        true,
                    ),
                    on_push: Some(PendingCount::Cut(Arc::clone(&counter))),
                },
                None,
            )
            .is_none());
        assert_eq!(counter.load(Ordering::Relaxed), 0);
    }

    struct HandOverGate {
        engine_index: u32,
        tx: watch::Sender<bool>,
    }

    impl HandOverGate {
        fn hold(engine_index: u32) -> Self {
            let (tx, rx) = watch::channel(false);
            HANDOVER_GATES
                .get_or_init(|| Mutex::new(HashMap::new()))
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .insert(engine_index, rx);
            Self { engine_index, tx }
        }

        fn release(&self) {
            let _ = self.tx.send(true);
        }
    }

    impl Drop for HandOverGate {
        fn drop(&mut self) {
            let _ = self.tx.send(true);
            if let Some(map) = HANDOVER_GATES.get() {
                map.lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .remove(&self.engine_index);
            }
        }
    }

    #[tokio::test]
    async fn a_delayed_prefill_fault_beyond_the_rewake_budget_wakes_a_parked_lockstep_group() {
        for (tag, start, prefill_engine) in [("short", 4_724u32, false), ("engine", 4_726, true)] {
            let dir = tempfile::tempdir().expect("tempdir");
            let ep = |name: &str| format!("ipc://{}", dir.path().join(name).display());
            let (hs, inp, out) = (ep("hs.sock"), ep("in.sock"), ep("out.sock"));
            let mut cfg = linear_cfg(false, 0.0);
            cfg.role = Some(Role::Prefill);
            cfg.prefill_engine = prefill_engine;
            cfg.zmq_count = 2;
            cfg.zmq_start_index = start;
            cfg.zmq_step_ms = 10;
            cfg.zmq_lockstep = true;
            cfg.zmq_add_delay_ms = 1;
            let (stop, stop_rx) = watch::channel(false);
            let mut workers = JoinSet::new();
            for rank in cohort_until(&Arc::new(cfg), &hs, || {
                let mut rx = stop_rx.clone();
                async move {
                    let _ = rx.wait_for(|done| *done).await;
                }
            }) {
                workers.spawn(rank);
            }
            let transport = connect_handshake(&hs, 2, &inp, &out, Duration::from_secs(10))
                .await
                .expect("handshake");
            let client = EngineCoreClient::new(transport);
            let r0 = format!("zmq:{start}");
            let r1 = format!("zmq:{}", start + 1);
            let eng0 = within(find_rank_engine(&r0), "find prefill rank 0").await;
            let records_for = |worker: &str| {
                crate::engine::records_since(0, usize::MAX)
                    .into_iter()
                    .filter(|r| r.worker == worker)
                    .count()
            };
            let parks_of = |name: &str| rank_output_counts(name).map_or(0, |c| c.waves().0);

            let (mut failed_total, mut cut_total, mut stalled_total) = (0u64, 0u64, 0u64);
            let mut engine_records = 0usize;

            struct Case {
                name: &'static str,
                status: u16,
                stall_ms: u64,
                after_tokens: Option<u32>,
                finish_error: bool,
                want_finish: EngineCoreFinishReason,
                d_failed: u64,
                d_cut: u64,
                d_stall: u64,
                runs_engine_when_enabled: bool,
            }
            let cases = [
                Case {
                    name: "status",
                    status: 503,
                    stall_ms: 0,
                    after_tokens: None,
                    finish_error: false,
                    want_finish: EngineCoreFinishReason::Error,
                    d_failed: 1,
                    d_cut: 0,
                    d_stall: 0,
                    runs_engine_when_enabled: false,
                },
                Case {
                    name: "cut",
                    status: 502,
                    stall_ms: 0,
                    after_tokens: Some(4),
                    finish_error: false,
                    want_finish: EngineCoreFinishReason::Error,
                    d_failed: 0,
                    d_cut: 1,
                    d_stall: 0,
                    runs_engine_when_enabled: false,
                },
                Case {
                    name: "ferr",
                    status: 0,
                    stall_ms: 0,
                    after_tokens: Some(0),
                    finish_error: true,
                    want_finish: EngineCoreFinishReason::Error,
                    d_failed: 0,
                    d_cut: 1,
                    d_stall: 0,
                    runs_engine_when_enabled: true,
                },
                Case {
                    name: "stall",
                    status: 0,
                    stall_ms: 30,
                    after_tokens: None,
                    finish_error: false,
                    want_finish: EngineCoreFinishReason::Stop,
                    d_failed: 0,
                    d_cut: 0,
                    d_stall: 1,
                    runs_engine_when_enabled: true,
                },
            ];
            for case in cases {
                let (b0, b1) = (parks_of(&r0), parks_of(&r1));
                let gate = HandOverGate::hold(start);
                arm_fault(
                    &eng0,
                    case.status,
                    case.stall_ms,
                    case.after_tokens,
                    case.finish_error,
                    1,
                );
                let mut stream = within(
                    client.submit(EngineCoreRequest {
                        request_id: format!("pf-ls-{}-{tag}", case.name),
                        prompt_token_ids: Some(vec![1, 2, 3]),
                        data_parallel_rank: Some(start),
                        ..Default::default()
                    }),
                    "submit delayed prefill fault",
                )
                .await
                .expect("submit");
                let (p0_held, _, _) = at_rest(&r0, b0 + 4).await;
                let (p1_held, _, _) = at_rest(&r1, b1 + 4).await;
                assert_eq!(
                    (p0_held - b0, p1_held - b1),
                    (4, 4),
                    "{tag}/{}: expected 4 parks while hand-over held (initial wake + 3 re-wakes), observed ({}, {})",
                    case.name,
                    p0_held - b0,
                    p1_held - b1
                );
                gate.release();
                drop(gate);

                let outs = within(drain_outputs(&mut stream), "drain delayed prefill fault").await;
                assert_eq!(
                    (outs.len(), outs[0].finish_reason),
                    (1, Some(case.want_finish)),
                    "{tag}/{}: unexpected finish",
                    case.name
                );
                failed_total += case.d_failed;
                cut_total += case.d_cut;
                stalled_total += case.d_stall;
                if prefill_engine && case.runs_engine_when_enabled {
                    engine_records += 1;
                }
                let st = eng0.fault_status();
                assert_eq!(
                    (st.failed_total, st.cut_total, st.stalled_total),
                    (failed_total, cut_total, stalled_total),
                    "{tag}/{}: fault counters",
                    case.name
                );
                assert_eq!(
                    records_for(&r0),
                    engine_records,
                    "{tag}/{}: engine records",
                    case.name
                );
                let (p0_done, _, _) = at_rest(&r0, p0_held + 1).await;
                let (p1_done, _, _) = at_rest(&r1, p1_held + 1).await;
                assert_eq!(
                    (p0_done - b0, p1_done - b1),
                    (5, 5),
                    "{tag}/{}: expected 5 parks after StartWave delivery, observed ({}, {})",
                    case.name,
                    p0_done - b0,
                    p1_done - b1
                );
            }

            let (b0, b1) = (parks_of(&r0), parks_of(&r1));
            let mut stream = within(
                client.submit(EngineCoreRequest {
                    request_id: format!("pf-ls-ok-{tag}"),
                    prompt_token_ids: Some(vec![10, 11, 12]),
                    data_parallel_rank: Some(start),
                    ..Default::default()
                }),
                "submit unarmed follow-up",
            )
            .await
            .expect("submit");
            let outs = within(drain_outputs(&mut stream), "drain unarmed follow-up").await;
            assert_eq!(
                (outs.len(), outs[0].finish_reason),
                (1, Some(EngineCoreFinishReason::Stop)),
                "{tag}/ok: unarmed follow-up must complete with Stop"
            );
            let st = eng0.fault_status();
            assert_eq!(
                (st.failed_total, st.cut_total, st.stalled_total),
                (failed_total, cut_total, stalled_total),
                "{tag}/ok: fault counters unchanged"
            );
            let _ = at_rest(&r0, b0 + 1).await;
            let _ = at_rest(&r1, b1 + 1).await;

            drop(client);
            let _ = stop.send(true);
            while let Some(res) = within(workers.join_next(), tag).await {
                res.expect("clean stop");
            }
        }
    }

    #[tokio::test]
    async fn a_realistic_rank_emits_structured_request_error_causes_across_roles_and_handshakes() {
        use zeromq::prelude::SocketRecv;

        let modes = [
            ("regular/default", None, false, None, false, 4_730u32),
            (
                "decode/coordinator",
                Some(Role::Decode),
                false,
                Some("ipc://coord-out.sock"),
                true,
                4_731,
            ),
            (
                "prefill-short/default",
                Some(Role::Prefill),
                false,
                None,
                false,
                4_732,
            ),
            (
                "prefill-short/coordinator",
                Some(Role::Prefill),
                false,
                Some("ipc://coord-out.sock"),
                true,
                4_733,
            ),
            (
                "prefill-engine/default",
                Some(Role::Prefill),
                true,
                None,
                false,
                4_734,
            ),
            (
                "prefill-engine/coordinator",
                Some(Role::Prefill),
                true,
                Some("ipc://coord-out.sock"),
                true,
                4_735,
            ),
        ];

        for (tag, role, prefill_engine, coord, want_set, index) in modes {
            let mut cfg = linear_cfg(false, 0.0);
            cfg.role = role;
            cfg.prefill_engine = prefill_engine;
            let (mut rank, engine) = start_rank(cfg, index, coord).await;
            let ids: Vec<u32> = (1..=32).collect();
            let is_prefill = role == Some(Role::Prefill);
            let want_ids = |id: &'static str| -> Vec<&'static str> {
                if want_set {
                    vec![id]
                } else {
                    Vec::new()
                }
            };

            arm_fault_with_error(
                &engine,
                400,
                0,
                None,
                false,
                Some(ErrorCause {
                    code: "validation_error".to_string(),
                    message: "injected".to_string(),
                    retryable: false,
                }),
                1,
            );
            let val = run_req(&mut rank, "cause-val", &ids, 4).await;
            assert_eq!(val.len(), 1, "{tag}: pre-engine validation_error");
            assert_eq!(
                val[0].outputs[0].finish_reason,
                Some(EngineCoreFinishReason::Error),
                "{tag}"
            );
            assert_eq!(val[0].finished_request_ids, vec!["cause-val"], "{tag}");
            assert_eq!(
                val[0].outputs[0].error.as_deref(),
                Some(&want_request_error("validation_error", "injected", false)),
                "{tag}: pre-engine cause & retryable=false"
            );
            assert_ne!(
                val[0].outputs[0].error.as_deref(),
                Some(&want_request_error("validation_error", "injected", true)),
                "{tag}: PartialEq distinguishes retryable"
            );
            assert!(val[0].outputs[0].prefill_stats.is_none(), "{tag}");
            assert!(val[0].outputs[0].events.is_none(), "{tag}");
            assert_eq!(
                (
                    engine.fault_status().fail.is_none(),
                    engine.fault_status().failed_total
                ),
                (true, 1),
                "{tag}: count=1 spent"
            );

            let ok = run_req(&mut rank, "cause-after-c1", &ids, 2).await;
            assert!(
                ok.iter()
                    .all(|b| b.outputs.iter().all(|o| o.error.is_none())),
                "{tag}: unarmed request carries no error"
            );

            arm_fault_with_error(
                &engine,
                503,
                15,
                None,
                false,
                Some(ErrorCause {
                    code: "engine_paused".to_string(),
                    message: "Generation is paused. Please retry after it resumes.".to_string(),
                    retryable: true,
                }),
                1,
            );
            let paused = run_req(&mut rank, "cause-paused", &ids, 4).await;
            assert_eq!(paused.len(), 1, "{tag}: stalled pre-engine engine_paused");
            assert_eq!(
                paused[0].outputs[0].finish_reason,
                Some(EngineCoreFinishReason::Error),
                "{tag}"
            );
            assert_eq!(
                paused[0].finished_request_ids,
                vec!["cause-paused"],
                "{tag}"
            );
            assert_eq!(
                paused[0].outputs[0].error.as_deref(),
                Some(&want_request_error(
                    "engine_paused",
                    "Generation is paused. Please retry after it resumes.",
                    true,
                )),
                "{tag}: retryable=true through decoder"
            );
            assert_eq!(engine.fault_status().failed_total, 2, "{tag}");

            // Prefill status + after_tokens is a pre-engine refusal counted under cut_total.
            let mut want_cuts = 0u64;
            if is_prefill {
                arm_fault_with_error(
                    &engine,
                    400,
                    0,
                    Some(2),
                    false,
                    Some(ErrorCause {
                        code: "validation_error".to_string(),
                        message: "prefill bad param".to_string(),
                        retryable: false,
                    }),
                    1,
                );
                let pf_cut = run_req(&mut rank, "cause-pf-after", &ids, 4).await;
                assert_eq!(pf_cut.len(), 1, "{tag}: prefill status+after_tokens");
                assert_eq!(
                    pf_cut[0].outputs[0].finish_reason,
                    Some(EngineCoreFinishReason::Error),
                    "{tag}"
                );
                assert_eq!(
                    pf_cut[0].finished_request_ids,
                    vec!["cause-pf-after"],
                    "{tag}"
                );
                assert_eq!(
                    pf_cut[0].outputs[0].error.as_deref(),
                    Some(&want_request_error(
                        "validation_error",
                        "prefill bad param",
                        false,
                    )),
                    "{tag}: prefill status+after_tokens cause"
                );
                want_cuts += 1;
                assert_eq!(engine.fault_status().cut_total, want_cuts, "{tag}");
            }

            // finish=error with grammar compile message; obeys include_finished_set and keeps
            // error off non-terminal token batches.
            let after_k = if is_prefill { 0 } else { 2 };
            arm_fault_with_error(
                &engine,
                0,
                0,
                Some(after_k),
                true,
                Some(ErrorCause {
                    code: "validation_error".to_string(),
                    message: "Invalid structured outputs: bad schema".to_string(),
                    retryable: false,
                }),
                1,
            );
            let cut = run_req(&mut rank, "cause-cut", &ids, 6).await;
            let want_len = if is_prefill { 1 } else { 3 };
            assert_eq!(cut.len(), want_len, "{tag}: finish=error batches");
            for tok_batch in &cut[..want_len - 1] {
                assert_eq!(
                    tok_batch.outputs[0].error, None,
                    "{tag}: non-terminal token must carry no error"
                );
            }
            let term = cut.last().expect("terminal");
            assert_eq!(
                term.outputs[0].finish_reason,
                Some(EngineCoreFinishReason::Error),
                "{tag}"
            );
            assert_eq!(
                term.finished_request_ids,
                want_ids("cause-cut"),
                "{tag}: finish=error obeys include_finished_set"
            );
            assert_eq!(
                term.outputs[0].error.as_deref(),
                Some(&want_request_error(
                    "validation_error",
                    "Invalid structured outputs: bad schema",
                    false,
                )),
                "{tag}: finish=error cause"
            );
            want_cuts += 1;
            assert_eq!(engine.fault_status().cut_total, want_cuts, "{tag}");

            if !is_prefill {
                arm_fault_with_error(
                    &engine,
                    400,
                    0,
                    Some(2),
                    false,
                    Some(ErrorCause {
                        code: "validation_error".to_string(),
                        message: "status cut".to_string(),
                        retryable: false,
                    }),
                    1,
                );
                let status_cut = run_req(&mut rank, "cause-status-cut", &ids, 6).await;
                assert_eq!(status_cut.len(), 3, "{tag}: status cut batches");
                assert!(
                    status_cut[..2].iter().all(|b| b.outputs[0].error.is_none()),
                    "{tag}: non-terminal token must carry no error"
                );
                let term = status_cut.last().expect("terminal");
                assert_eq!(
                    term.outputs[0].finish_reason,
                    Some(EngineCoreFinishReason::Error),
                    "{tag}"
                );
                assert_eq!(
                    term.finished_request_ids,
                    want_ids("cause-status-cut"),
                    "{tag}: status cut obeys include_finished_set"
                );
                assert_eq!(
                    term.outputs[0].error.as_deref(),
                    Some(&want_request_error("validation_error", "status cut", false)),
                    "{tag}: status cut carries cause like finish=error"
                );
                want_cuts += 1;
                assert_eq!(engine.fault_status().cut_total, want_cuts, "{tag}");
            }

            // Non-Error terminals must never carry output.error even when a fault carried a cause.
            let bogus = Some(ErrorCause {
                code: "validation_error".to_string(),
                message: "must not leak".to_string(),
                retryable: false,
            });
            if !is_prefill {
                arm_fault_with_error(&engine, 400, 0, Some(2), false, bogus, 1);
                let within_k = run_req(&mut rank, "cause-within-k", &ids, 2).await;
                let end = within_k.last().expect("end");
                assert_eq!(
                    end.outputs[0].finish_reason,
                    Some(EngineCoreFinishReason::Length),
                    "{tag}: within-k stays Length"
                );
                assert_eq!(
                    end.outputs[0].error, None,
                    "{tag}: Length terminal must not carry error"
                );
                assert_eq!(engine.fault_status().cut_total, want_cuts, "{tag}");
            } else if prefill_engine {
                engine.pause();
                arm_fault_with_error(&engine, 0, 0, Some(0), true, bogus, 1);
                rank.add("cause-pf-abort", &ids, 4).await;
                wait_in_flight(&engine, 1).await;
                engine.abort("cause-pf-abort".to_string());
                engine.resume();
                let ab = rank.recv_batch().await;
                assert_eq!(
                    ab.outputs[0].finish_reason,
                    Some(EngineCoreFinishReason::Abort),
                    "{tag}: engine abort stays Abort"
                );
                assert_eq!(
                    ab.outputs[0].error, None,
                    "{tag}: Abort terminal must not carry error"
                );
                wait_engine_idle(&engine).await;
                assert_eq!(engine.fault_status().cut_total, want_cuts, "{tag}");
            } else {
                let refused = engine
                    .fault_fail(Some(RequestFault {
                        status: 0,
                        stall: Duration::from_millis(10),
                        after_tokens: None,
                        finish_error: false,
                        error: bogus,
                        scope: FaultScope::Requests(1),
                    }))
                    .expect_err("stall-only with error_code refused");
                assert_eq!(refused.kind(), std::io::ErrorKind::InvalidInput, "{tag}");
                arm_fault_with_error(&engine, 0, 10, None, false, None, 1);
                let stop = run_req(&mut rank, "cause-pf-stop", &ids, 4).await;
                assert_eq!(
                    stop[0].outputs[0].finish_reason,
                    Some(EngineCoreFinishReason::Stop),
                    "{tag}: stall-only stays Stop"
                );
                assert_eq!(
                    stop[0].outputs[0].error, None,
                    "{tag}: Stop terminal must not carry error"
                );
            }
            rank.drain_shutdown().await;
        }

        // HTTP admin route round-trip and stepped delivery preserve RequestError through StepQueue.
        let mut step_cfg = linear_cfg(false, 0.0);
        step_cfg.zmq_step_ms = 10;
        let (mut step_rank, step_engine) = start_rank(step_cfg, 4_740, None).await;
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind admin");
        let admin_port = listener.local_addr().expect("addr").port();
        let (stop_tx, stop_rx) = oneshot::channel::<()>();
        #[expect(
            clippy::disallowed_methods,
            reason = "stopped and joined before returning"
        )]
        let admin_task = tokio::spawn(admin::serve_with_listener_until(
            Arc::new(test_config()),
            listener,
            async move {
                let _ = stop_rx.await;
            },
        ));
        tls::install_crypto_provider();
        #[expect(clippy::disallowed_methods, reason = "crypto provider installed above")]
        let http = reqwest::Client::builder().no_proxy().build().expect("http");
        let base = format!("http://127.0.0.1:{admin_port}/admin/fault/zmq:4740");
        let bad_resp = within(
            http.post(format!("{base}/fail?status=400&error_message=orphan"))
                .send(),
            "bad fail query",
        )
        .await
        .expect("bad fail");
        assert_eq!(bad_resp.status(), reqwest::StatusCode::BAD_REQUEST);
        within(
            http.post(format!(
                "{base}/fail?status=400&count=1&error_code=validation_error&error_message=bad%20schema&error_retryable=true"
            ))
            .send(),
            "arm stepped cause",
        )
        .await
        .expect("arm")
        .error_for_status()
        .expect("200");
        let status_body: serde_json::Value = within(http.get(&base).send(), "get fault status")
            .await
            .expect("get")
            .error_for_status()
            .expect("200")
            .json()
            .await
            .expect("json");
        assert_eq!(
            (
                &status_body["workers"][0]["fail_error_code"],
                &status_body["workers"][0]["fail_error_message"],
                &status_body["workers"][0]["fail_error_retryable"],
            ),
            (
                &serde_json::json!("validation_error"),
                &serde_json::json!("bad schema"),
                &serde_json::json!(true),
            )
        );
        let stepped = run_req(&mut step_rank, "cause-stepped", &[1, 2, 3, 4], 4).await;
        assert_eq!(stepped.len(), 1, "stepped error terminal");
        assert_eq!(
            stepped[0].outputs[0].error.as_deref(),
            Some(&want_request_error("validation_error", "bad schema", true)),
            "StepQueue preserves RequestError"
        );
        assert_eq!(step_engine.fault_status().failed_total, 1);
        let _ = stop_tx.send(());
        let _ = within(admin_task, "admin stop").await;
        step_rank.drain_shutdown().await;

        // Raw msgpack frame inspection with rmpv: confirms wire map at output index 18 for
        // omitted cause (Nil), retryable=true, and retryable=false.
        let dir = tempfile::tempdir().expect("tempdir");
        let ep = |n: &str| format!("ipc://{}", dir.path().join(n).display());
        let (hs, inp, out) = (ep("hs.sock"), ep("in.sock"), ep("out.sock"));
        let (stop, mut tasks) = spawn_ranks(Arc::new(linear_cfg(false, 0.0)), &hs, &[4_736]);
        let task = tasks.pop().expect("rank task");
        let mut transport = connect_handshake(&hs, 1, &inp, &out, Duration::from_secs(10))
            .await
            .expect("handshake");
        let engine_id = transport.engines[0].engine_id.clone();
        let layout = VllmProtocol::read_layout(&transport.engines[0].ready_response);
        let mut input_recv = transport.input_recv;
        #[expect(clippy::disallowed_methods, reason = "aborted before test returns")]
        let recv_driver = tokio::spawn(async move { while input_recv.recv().await.is_ok() {} });
        let engine = find_rank_engine("zmq:4736").await;

        let recv_error_col = |frames: &[bytes::Bytes]| -> rmpv::Value {
            let root: rmpv::Value = rmp_serde::from_slice(&frames[0]).expect("msgpack root");
            let outputs = root.as_array().expect("outputs array")[1]
                .as_array()
                .expect("outputs vec");
            let fields = outputs[0].as_array().expect("output tuple");
            fields.get(18).cloned().unwrap_or(rmpv::Value::Nil)
        };

        arm_fault(&engine, 503, 0, None, false, 1);
        send_raw_add(
            &mut transport.input_send,
            &engine_id,
            &layout,
            "raw-bare",
            &[1, 2, 3],
            4,
        )
        .await;
        let bare_frames = within(transport.output_socket.recv(), "raw bare")
            .await
            .expect("recv")
            .into_vec();
        assert_eq!(recv_error_col(&bare_frames), rmpv::Value::Nil);

        for (id, code, msg, retryable) in [
            ("raw-paused", "engine_paused", "Generation is paused.", true),
            ("raw-val", "validation_error", "injected", false),
        ] {
            arm_fault_with_error(
                &engine,
                503,
                0,
                None,
                false,
                Some(ErrorCause {
                    code: code.to_string(),
                    message: msg.to_string(),
                    retryable,
                }),
                1,
            );
            send_raw_add(
                &mut transport.input_send,
                &engine_id,
                &layout,
                id,
                &[1, 2, 3],
                4,
            )
            .await;
            let frames = within(transport.output_socket.recv(), id)
                .await
                .expect("recv")
                .into_vec();
            let err_val = recv_error_col(&frames);
            let entries = err_val.as_map().expect("RequestError msgpack map");
            let find_key = |k: &str| {
                entries
                    .iter()
                    .find(|(key, _)| key.as_str() == Some(k))
                    .map(|(_, v)| v.clone())
                    .unwrap_or_else(|| panic!("{id}: missing key {k} in {entries:?}"))
            };
            assert_eq!(find_key("code").as_str(), Some(code), "{id}");
            assert_eq!(find_key("message").as_str(), Some(msg), "{id}");
            assert_eq!(find_key("retryable").as_bool(), Some(retryable), "{id}");
        }
        recv_driver.abort();
        let _ = stop.send(true);
        drop(transport.input_send);
        drop(transport.output_socket);
        let _ = within(task, "raw rank stop").await;
    }

    #[tokio::test]
    async fn a_zmq_request_error_cause_maps_through_the_servicer() {
        let prompt: Vec<u32> = (28_100..28_132).collect();
        let gen_req = |id: &str| vllm::GenerateRequest {
            request_id: id.to_string(),
            input: Some(vllm::generate_request::Input::Tokenized(
                vllm::TokenizedInput {
                    input_ids: prompt.clone(),
                    ..Default::default()
                },
            )),
            sampling_params: Some(vllm::SamplingParams {
                max_tokens: Some(4),
                ..Default::default()
            }),
            stream: true,
            ..Default::default()
        };

        let configs = [
            ("regular", None, false, 4_737u32),
            ("prefill-short", Some(Role::Prefill), false, 4_738),
            ("prefill-engine", Some(Role::Prefill), true, 4_739),
        ];

        for (tag, role, prefill_engine, index) in configs {
            let mut cfg = linear_cfg(false, 0.0);
            cfg.role = role;
            cfg.prefill_engine = prefill_engine;
            let mut srv = ServicerRank::start(cfg, index).await;
            let engine = find_rank_engine(&format!("zmq:{index}")).await;

            // Capture the bare Error fallback status on this servicer so non-validation causes can
            // assert exact fallback parity without hardcoding adapter text in mock-worker.
            arm_fault_with_error(&engine, 500, 0, None, false, None, 1);
            let mut bare_stream = srv
                .client
                .generate(gen_req("srv-bare"))
                .await
                .expect("bare generate rpc")
                .into_inner();
            let bare_status = loop {
                match within(bare_stream.message(), "srv-bare").await {
                    Ok(Some(_)) => continue,
                    Ok(None) => panic!("{tag}/srv-bare: expected stream error"),
                    Err(status) => break status,
                }
            };
            assert_eq!(
                bare_status.code(),
                tonic::Code::Internal,
                "{tag}/srv-bare: {bare_status}"
            );
            assert!(
                !smg_grpc_client::is_constraint_refusal(&bare_status),
                "{tag}/srv-bare: {bare_status:?}"
            );
            assert!(
                !bare_status.message().is_empty(),
                "{tag}/srv-bare: fallback message must be non-empty"
            );
            let bare_message = bare_status.message().to_string();

            // Validation rows check code, constraint trailer, and our payload words; the two
            // Internal rows verify exact parity with the bare Error fallback (wire fields for
            // engine_paused are pinned by the rank test above).
            let cases = [
                (
                    "srv-val",
                    400u16,
                    None,
                    false,
                    "validation_error",
                    "bad param at /tmp/secret.py",
                    false,
                    tonic::Code::InvalidArgument,
                    false,
                    Some("bad param"),
                ),
                (
                    "srv-grammar",
                    0,
                    Some(0),
                    true,
                    "validation_error",
                    "Invalid structured outputs: /project/schema.cc:12: bad range",
                    false,
                    tonic::Code::InvalidArgument,
                    true,
                    Some("bad range"),
                ),
                (
                    "srv-paused",
                    503,
                    None,
                    false,
                    "engine_paused",
                    "Generation is paused. Please retry after it resumes.",
                    true,
                    tonic::Code::Internal,
                    false,
                    None,
                ),
                (
                    "srv-unknown",
                    500,
                    None,
                    false,
                    "some_unknown_code",
                    "opaque detail",
                    false,
                    tonic::Code::Internal,
                    false,
                    None,
                ),
            ];

            for (
                case,
                status,
                after,
                finish_err,
                code,
                msg,
                retryable,
                want_code,
                want_refusal,
                want_fragment,
            ) in cases
            {
                arm_fault_with_error(
                    &engine,
                    status,
                    0,
                    after,
                    finish_err,
                    Some(ErrorCause {
                        code: code.to_string(),
                        message: msg.to_string(),
                        retryable,
                    }),
                    1,
                );
                let mut stream = srv
                    .client
                    .generate(gen_req(case))
                    .await
                    .expect("generate rpc")
                    .into_inner();
                let err_status = loop {
                    match within(stream.message(), case).await {
                        Ok(Some(_)) => continue,
                        Ok(None) => panic!("{tag}/{case}: expected stream error"),
                        Err(status) => break status,
                    }
                };
                assert_eq!(err_status.code(), want_code, "{tag}/{case}: {err_status}");
                assert_eq!(
                    smg_grpc_client::is_constraint_refusal(&err_status),
                    want_refusal,
                    "{tag}/{case}: {err_status:?}"
                );
                if let Some(fragment) = want_fragment {
                    assert!(
                        err_status.message().contains(fragment),
                        "{tag}/{case}: expected {fragment:?} in {:?}",
                        err_status.message()
                    );
                } else {
                    assert_eq!(
                        err_status.message(),
                        bare_message,
                        "{tag}/{case}: non-validation cause must fall back to the bare Error status message"
                    );
                }
            }

            let ok = ServicerRank::send(&mut srv.client, "srv-cause-ok", &prompt, 4).await;
            let want_finish = if role == Some(Role::Prefill) {
                "stop"
            } else {
                "length"
            };
            match ok.last().and_then(|f| f.response.as_ref()) {
                Some(vllm::generate_response::Response::Complete(c)) => {
                    assert_eq!(c.finish_reason, want_finish, "{tag}");
                }
                other => panic!("{tag}: expected Complete, got {other:?}"),
            }
            srv.shutdown().await;
        }
    }

    #[tokio::test]
    async fn a_multi_request_and_timed_fault_keeps_its_error_cause_across_requests() {
        let (mut rank, engine) = start_rank(linear_cfg(false, 0.0), 4_741, None).await;
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind admin");
        let admin_port = listener.local_addr().expect("addr").port();
        let (stop_tx, stop_rx) = oneshot::channel::<()>();
        #[expect(
            clippy::disallowed_methods,
            reason = "stopped and joined before returning"
        )]
        let admin_task = tokio::spawn(admin::serve_with_listener_until(
            Arc::new(test_config()),
            listener,
            async move {
                let _ = stop_rx.await;
            },
        ));
        tls::install_crypto_provider();
        #[expect(clippy::disallowed_methods, reason = "crypto provider installed above")]
        let http = reqwest::Client::builder().no_proxy().build().expect("http");
        let base = format!("http://127.0.0.1:{admin_port}/admin/fault/zmq:4741");
        let ids: Vec<u32> = (1..=16).collect();

        within(
            http.post(format!(
                "{base}/fail?status=400&count=3&error_code=validation_error&error_message=multi%20count&error_retryable=true"
            ))
            .send(),
            "arm count=3",
        )
        .await
        .expect("arm")
        .error_for_status()
        .expect("200");

        let want_count = want_request_error("validation_error", "multi count", true);
        for (i, id) in ["multi-c1", "multi-c2", "multi-c3"].into_iter().enumerate() {
            let got = run_req(&mut rank, id, &ids, 4).await;
            assert_eq!(got.len(), 1, "{id}");
            assert_eq!(
                got[0].outputs[0].finish_reason,
                Some(EngineCoreFinishReason::Error),
                "{id}"
            );
            assert_eq!(
                got[0].outputs[0].error.as_deref(),
                Some(&want_count),
                "{id}: request {} must carry cause",
                i + 1
            );
            if i == 0 {
                let mid: serde_json::Value = within(http.get(&base).send(), "status after c1")
                    .await
                    .expect("get")
                    .error_for_status()
                    .expect("200")
                    .json()
                    .await
                    .expect("json");
                assert_eq!(
                    (
                        &mid["workers"][0]["fail_pending"],
                        &mid["workers"][0]["fail_error_code"],
                        &mid["workers"][0]["fail_error_message"],
                        &mid["workers"][0]["fail_error_retryable"],
                    ),
                    (
                        &serde_json::json!(2),
                        &serde_json::json!("validation_error"),
                        &serde_json::json!("multi count"),
                        &serde_json::json!(true),
                    )
                );
            }
        }
        let after_count: serde_json::Value = within(http.get(&base).send(), "status after c3")
            .await
            .expect("get")
            .error_for_status()
            .expect("200")
            .json()
            .await
            .expect("json");
        assert_eq!(
            (
                &after_count["workers"][0]["fail_pending"],
                &after_count["workers"][0]["fail_error_code"],
                &after_count["workers"][0]["fail_error_message"],
                &after_count["workers"][0]["fail_error_retryable"],
            ),
            (
                &serde_json::Value::Null,
                &serde_json::Value::Null,
                &serde_json::Value::Null,
                &serde_json::Value::Null,
            )
        );
        assert_eq!(engine.fault_status().failed_total, 3);
        let ok_after_count = run_req(&mut rank, "multi-c4", &ids, 2).await;
        assert!(ok_after_count
            .iter()
            .all(|b| b.outputs.iter().all(|o| o.error.is_none())));

        within(
            http.post(format!(
                "{base}/fail?status=503&secs=30&error_code=engine_paused&error_message=timed%20pause&error_retryable=true"
            ))
            .send(),
            "arm secs=30",
        )
        .await
        .expect("arm")
        .error_for_status()
        .expect("200");

        let want_timed = want_request_error("engine_paused", "timed pause", true);
        for (i, id) in ["multi-t1", "multi-t2", "multi-t3"].into_iter().enumerate() {
            let got = run_req(&mut rank, id, &ids, 4).await;
            assert_eq!(got.len(), 1, "{id}");
            assert_eq!(
                got[0].outputs[0].finish_reason,
                Some(EngineCoreFinishReason::Error),
                "{id}"
            );
            assert_eq!(
                got[0].outputs[0].error.as_deref(),
                Some(&want_timed),
                "{id}: timed request {} must carry cause",
                i + 1
            );
            if i == 0 {
                let mid: serde_json::Value = within(http.get(&base).send(), "status after t1")
                    .await
                    .expect("get")
                    .error_for_status()
                    .expect("200")
                    .json()
                    .await
                    .expect("json");
                assert!(mid["workers"][0]["fail_secs_left"].as_f64().is_some());
                assert_eq!(
                    (
                        &mid["workers"][0]["fail_error_code"],
                        &mid["workers"][0]["fail_error_message"],
                        &mid["workers"][0]["fail_error_retryable"],
                    ),
                    (
                        &serde_json::json!("engine_paused"),
                        &serde_json::json!("timed pause"),
                        &serde_json::json!(true),
                    )
                );
            }
        }
        within(
            http.post(format!("{base}/fail?status=0")).send(),
            "clear timed",
        )
        .await
        .expect("clear")
        .error_for_status()
        .expect("200");
        let after_timed: serde_json::Value = within(http.get(&base).send(), "status after clear")
            .await
            .expect("get")
            .error_for_status()
            .expect("200")
            .json()
            .await
            .expect("json");
        assert_eq!(
            (
                &after_timed["workers"][0]["fail_error_code"],
                &after_timed["workers"][0]["fail_error_message"],
                &after_timed["workers"][0]["fail_error_retryable"],
            ),
            (
                &serde_json::Value::Null,
                &serde_json::Value::Null,
                &serde_json::Value::Null,
            )
        );
        let ok_after_timed = run_req(&mut rank, "multi-t4", &ids, 2).await;
        assert!(ok_after_timed
            .iter()
            .all(|b| b.outputs.iter().all(|o| o.error.is_none())));

        let _ = stop_tx.send(());
        let _ = within(admin_task, "admin stop").await;
        rank.drain_shutdown().await;
    }

    #[tokio::test]
    async fn a_scripted_zmq_answer_carries_structured_request_error_cause_on_final_error_frame_only(
    ) {
        use zeromq::SocketRecv as _;

        let parse_script = |v: serde_json::Value| -> script::Scripted {
            Answer::parse(&v).expect("valid test script")
        };

        for (tag, coord, want_finished, index) in [
            ("default", None, false, 4_801u32),
            ("coordinator", Some("ipc://coord-out.sock"), true, 4_802u32),
        ] {
            let (mut rank, _engine) = start_rank(linear_cfg(false, 0.0), index, coord).await;
            let worker = format!("zmq:{index}");
            let prompt = [29_001u32, 29_002, 29_003];

            // (1) Error-only zero-token answer with default message and retryable=false.
            script::enqueue(
                &worker,
                vec![parse_script(serde_json::json!({
                    "error": {"code": "validation_error"}
                }))],
            )
            .expect("enqueue error-only");
            let got = run_req(&mut rank, "scr-zero", &prompt, 4).await;
            assert_eq!(got.len(), 1, "{tag}/scr-zero");
            assert_eq!(got[0].outputs.len(), 1, "{tag}/scr-zero");
            let out0 = &got[0].outputs[0];
            assert_eq!(out0.new_token_ids, Vec::<u32>::new(), "{tag}/scr-zero");
            assert_eq!(out0.new_logprobs, None, "{tag}/scr-zero");
            assert_eq!(
                out0.finish_reason,
                Some(EngineCoreFinishReason::Error),
                "{tag}/scr-zero"
            );
            assert_eq!(out0.prefill_stats, None, "{tag}/scr-zero");
            assert_eq!(
                out0.error.as_deref(),
                Some(&want_request_error("validation_error", "injected", false)),
                "{tag}/scr-zero"
            );
            let want_ids: Vec<&str> = if want_finished {
                vec!["scr-zero"]
            } else {
                Vec::new()
            };
            let got_ids: Vec<&str> = got[0]
                .finished_request_ids
                .iter()
                .map(|id| id.as_str())
                .collect();
            assert_eq!(
                got_ids, want_ids,
                "{tag}/scr-zero: finished_requests follows include_finished_set"
            );

            // (2) Multi-token answer ending in Error with chunks, logprobs, cached_tokens, and
            // prompt_tokens: every token frame carries its logprobs, frame 0 carries exact
            // prefill_stats, and only the final frame carries Error + cause alongside its tokens.
            script::enqueue(
                &worker,
                vec![parse_script(serde_json::json!({
                    "output_ids": [10, 20, 30],
                    "chunks": [2, 1],
                    "logprobs": [-0.25, -0.5, -0.75],
                    "cached_tokens": 2,
                    "prompt_tokens": 5,
                    "error": {"code": "engine_paused", "message": "paused mid-stream", "retryable": true}
                }))],
            )
            .expect("enqueue multi-token");
            let got = run_req_with_logprobs(&mut rank, "scr-multi", &prompt, 4, Some(1)).await;
            assert_eq!(got.len(), 2, "{tag}/scr-multi");
            assert_eq!(got[0].outputs.len(), 1, "{tag}/scr-multi frame 0");
            assert_eq!(got[1].outputs.len(), 1, "{tag}/scr-multi frame 1");
            assert_eq!(got[0].outputs[0].new_token_ids, vec![10, 20]);
            assert_eq!(got[0].outputs[0].finish_reason, None);
            assert_eq!(got[0].outputs[0].error, None, "{tag}/scr-multi frame 0");
            assert_eq!(
                got[0].outputs[0].prefill_stats,
                Some(prefill_stats(5, 2)),
                "{tag}/scr-multi frame 0 exact prefill_stats"
            );
            let lp0: Vec<(u32, f32, u32)> = got[0].outputs[0]
                .new_logprobs
                .as_ref()
                .expect("frame 0 logprobs")
                .positions
                .iter()
                .map(|pos| {
                    assert_eq!(pos.entries.len(), 2, "{tag}/scr-multi lp0 entries");
                    (
                        pos.entries[0].token_id,
                        pos.entries[0].logprob,
                        pos.entries[0].rank,
                    )
                })
                .collect();
            assert_eq!(
                lp0,
                vec![(10, -0.25, 1), (20, -0.5, 1)],
                "{tag}/scr-multi lp0"
            );
            assert!(got[0].finished_request_ids.is_empty());
            assert_eq!(got[1].outputs[0].new_token_ids, vec![30]);
            assert_eq!(
                got[1].outputs[0].finish_reason,
                Some(EngineCoreFinishReason::Error)
            );
            assert_eq!(
                got[1].outputs[0].error.as_deref(),
                Some(&want_request_error(
                    "engine_paused",
                    "paused mid-stream",
                    true
                )),
                "{tag}/scr-multi final frame"
            );
            let lp1: Vec<(u32, f32, u32)> = got[1].outputs[0]
                .new_logprobs
                .as_ref()
                .expect("frame 1 logprobs")
                .positions
                .iter()
                .map(|pos| {
                    assert_eq!(pos.entries.len(), 2, "{tag}/scr-multi lp1 entries");
                    (
                        pos.entries[0].token_id,
                        pos.entries[0].logprob,
                        pos.entries[0].rank,
                    )
                })
                .collect();
            assert_eq!(lp1, vec![(30, -0.75, 1)], "{tag}/scr-multi lp1");
            assert_eq!(got[1].outputs[0].prefill_stats, None);
            let want_multi_ids: Vec<&str> = if want_finished {
                vec!["scr-multi"]
            } else {
                Vec::new()
            };
            let got_multi_ids: Vec<&str> = got[1]
                .finished_request_ids
                .iter()
                .map(|id| id.as_str())
                .collect();
            assert_eq!(got_multi_ids, want_multi_ids);

            // (2b) chunk_tokens beside "error" groups frames into chunks of chunk_tokens and
            // attaches the cause only to the last frame.
            script::enqueue(
                &worker,
                vec![parse_script(serde_json::json!({
                    "output_ids": [10, 20, 30],
                    "chunk_tokens": 2,
                    "error": {"code": "validation_error", "message": "chunked"}
                }))],
            )
            .expect("enqueue chunk_tokens");
            let got = run_req(&mut rank, "scr-chunk-tokens", &prompt, 4).await;
            assert_eq!(got.len(), 2, "{tag}/scr-chunk-tokens");
            assert_eq!(got[0].outputs.len(), 1);
            assert_eq!(got[1].outputs.len(), 1);
            assert_eq!(got[0].outputs[0].new_token_ids, vec![10, 20]);
            assert_eq!(got[0].outputs[0].new_logprobs, None);
            assert_eq!(got[0].outputs[0].finish_reason, None);
            assert_eq!(got[0].outputs[0].error, None);
            assert_eq!(got[0].outputs[0].prefill_stats, Some(prefill_stats(3, 0)));
            assert!(got[0].finished_request_ids.is_empty());
            assert_eq!(got[1].outputs[0].new_token_ids, vec![30]);
            assert_eq!(got[1].outputs[0].new_logprobs, None);
            assert_eq!(
                got[1].outputs[0].finish_reason,
                Some(EngineCoreFinishReason::Error)
            );
            assert_eq!(
                got[1].outputs[0].error.as_deref(),
                Some(&want_request_error("validation_error", "chunked", false))
            );
            assert_eq!(got[1].outputs[0].prefill_stats, None);
            let want_chunk_ids: Vec<&str> = if want_finished {
                vec!["scr-chunk-tokens"]
            } else {
                Vec::new()
            };
            let got_chunk_ids: Vec<&str> = got[1]
                .finished_request_ids
                .iter()
                .map(|id| id.as_str())
                .collect();
            assert_eq!(got_chunk_ids, want_chunk_ids);

            // (3) Request max_tokens cuts the scripted answer to Length, dropping the error cause.
            script::enqueue(
                &worker,
                vec![parse_script(serde_json::json!({
                    "output_ids": [10, 20],
                    "error": {"code": "validation_error", "message": "never emitted"}
                }))],
            )
            .expect("enqueue cut");
            let got = run_req(&mut rank, "scr-cut", &prompt, 1).await;
            assert_eq!(got.len(), 1, "{tag}/scr-cut");
            assert_eq!(got[0].outputs[0].new_token_ids, vec![10]);
            assert_eq!(
                got[0].outputs[0].finish_reason,
                Some(EngineCoreFinishReason::Length)
            );
            assert_eq!(
                got[0].outputs[0].error, None,
                "{tag}/scr-cut: Length must never carry error cause"
            );

            // (4) Bare finish_reason=error without "error" keeps error == None.
            script::enqueue(
                &worker,
                vec![parse_script(serde_json::json!({
                    "output_text": "",
                    "finish_reason": "error"
                }))],
            )
            .expect("enqueue bare error");
            let got = run_req(&mut rank, "scr-bare", &prompt, 4).await;
            assert_eq!(got.len(), 1, "{tag}/scr-bare");
            assert_eq!(
                got[0].outputs[0].finish_reason,
                Some(EngineCoreFinishReason::Error)
            );
            assert_eq!(got[0].outputs[0].error, None, "{tag}/scr-bare");

            // (5) Even if an Answer carries error alongside a non-Error finish_reason,
            // scripted_request suppresses the cause on non-Error terminals.
            let mut non_error = parse_script(serde_json::json!({
                "output_ids": [15],
                "error": {"code": "validation_error", "message": "suppressed on stop"}
            }));
            non_error.answer.finish_reason = "stop".to_string();
            script::enqueue(&worker, vec![non_error]).expect("enqueue non-error");
            let got = run_req(&mut rank, "scr-stop-guard", &prompt, 4).await;
            assert_eq!(got.len(), 1, "{tag}/scr-stop-guard");
            assert_eq!(got[0].outputs[0].new_token_ids, vec![15]);
            assert_eq!(
                got[0].outputs[0].finish_reason,
                Some(EngineCoreFinishReason::Stop)
            );
            assert_eq!(
                got[0].outputs[0].error, None,
                "{tag}/scr-stop-guard: Stop must never carry error cause"
            );

            // (6) Empty chunks [0, 0] with stall_ms and delay_ms: cause only on the second frame.
            script::enqueue(
                &worker,
                vec![parse_script(serde_json::json!({
                    "chunks": [0, 0],
                    "stall_ms": 10,
                    "delay_ms": 5,
                    "error": {"code": "validation_error", "message": "delayed empty"}
                }))],
            )
            .expect("enqueue empty chunks");
            let delayed_started = Instant::now();
            let got = run_req(&mut rank, "scr-chunks0", &prompt, 4).await;
            assert!(
                delayed_started.elapsed() >= Duration::from_millis(15),
                "{tag}/scr-chunks0: expected stall_ms (10) + delay_ms (5)"
            );
            assert_eq!(got.len(), 2, "{tag}/scr-chunks0");
            assert_eq!(got[0].outputs[0].new_token_ids, Vec::<u32>::new());
            assert_eq!(got[0].outputs[0].finish_reason, None);
            assert_eq!(got[0].outputs[0].error, None);
            assert_eq!(got[1].outputs[0].new_token_ids, Vec::<u32>::new());
            assert_eq!(
                got[1].outputs[0].finish_reason,
                Some(EngineCoreFinishReason::Error)
            );
            assert_eq!(
                got[1].outputs[0].error.as_deref(),
                Some(&want_request_error(
                    "validation_error",
                    "delayed empty",
                    false
                ))
            );

            rank.drain_shutdown().await;
        }

        // Raw msgpack frame check: tuple index 18 is Nil on non-final/bare frames and a 3-key map
        // on the final scripted Error frame.
        let dir = tempfile::tempdir().expect("tempdir");
        let hs = format!("ipc://{}/hs.sock", dir.path().display());
        let inp = format!("ipc://{}/in.sock", dir.path().display());
        let out = format!("ipc://{}/out.sock", dir.path().display());
        let (stop, mut tasks) = spawn_ranks(Arc::new(linear_cfg(false, 0.0)), &hs, &[4_803]);
        let task = tasks.pop().expect("rank task");
        let mut transport = connect_handshake(&hs, 1, &inp, &out, Duration::from_secs(10))
            .await
            .expect("handshake");
        let engine_id = transport.engines[0].engine_id.clone();
        let layout = VllmProtocol::read_layout(&transport.engines[0].ready_response);
        let mut input_recv = transport.input_recv;
        #[expect(clippy::disallowed_methods, reason = "aborted before the test returns")]
        let recv_driver = tokio::spawn(async move { while input_recv.recv().await.is_ok() {} });

        let recv_error_col = |frames: &[bytes::Bytes]| -> rmpv::Value {
            assert_eq!(frames.len(), 1, "expected 1 msgpack wire frame");
            let root: rmpv::Value = rmp_serde::from_slice(&frames[0]).expect("msgpack root");
            let outputs = root.as_array().expect("outputs array")[1]
                .as_array()
                .expect("outputs vec");
            assert_eq!(outputs.len(), 1, "expected 1 EngineCoreOutput in batch");
            let fields = outputs[0].as_array().expect("output tuple");
            assert_eq!(
                fields.len(),
                19,
                "EngineCoreOutput wire tuple must have 19 fields (error at index 18)"
            );
            fields[18].clone()
        };

        script::enqueue(
            "zmq:4803",
            vec![
                parse_script(serde_json::json!({
                    "output_text": "",
                    "finish_reason": "error"
                })),
                parse_script(serde_json::json!({
                    "output_ids": [5, 6],
                    "chunks": [1, 1],
                    "error": {"code": "validation_error", "message": "raw map", "retryable": true}
                })),
            ],
        )
        .expect("enqueue raw");

        send_raw_add(
            &mut transport.input_send,
            &engine_id,
            &layout,
            "raw-scr-bare",
            &[1, 2],
            4,
        )
        .await;
        let bare_frames = within(transport.output_socket.recv(), "raw-scr-bare")
            .await
            .expect("recv")
            .into_vec();
        assert_eq!(recv_error_col(&bare_frames), rmpv::Value::Nil);

        send_raw_add(
            &mut transport.input_send,
            &engine_id,
            &layout,
            "raw-scr-cause",
            &[1, 2],
            4,
        )
        .await;
        let first_frames = within(transport.output_socket.recv(), "raw-scr-cause-0")
            .await
            .expect("recv 0")
            .into_vec();
        assert_eq!(
            recv_error_col(&first_frames),
            rmpv::Value::Nil,
            "non-final frame must keep Nil at index 18"
        );
        let final_frames = within(transport.output_socket.recv(), "raw-scr-cause-1")
            .await
            .expect("recv 1")
            .into_vec();
        let err_val = recv_error_col(&final_frames);
        let entries = err_val.as_map().expect("RequestError msgpack map");
        assert_eq!(entries.len(), 3, "exact 3-key map: {entries:?}");
        let find_key = |k: &str| {
            entries
                .iter()
                .find(|(key, _)| key.as_str() == Some(k))
                .map(|(_, v)| v.clone())
                .unwrap_or_else(|| panic!("missing key {k} in {entries:?}"))
        };
        assert_eq!(find_key("code").as_str(), Some("validation_error"));
        assert_eq!(find_key("message").as_str(), Some("raw map"));
        assert_eq!(find_key("retryable").as_bool(), Some(true));

        recv_driver.abort();
        let _ = stop.send(true);
        drop(transport.input_send);
        drop(transport.output_socket);
        let _ = within(task, "raw rank stop").await;
    }

    #[tokio::test]
    async fn a_scripted_zmq_error_cause_maps_through_the_servicer_including_concurrent_keyed_prompts(
    ) {
        let parse_script = |v: serde_json::Value| -> script::Scripted {
            Answer::parse(&v).expect("valid test script")
        };

        let index = 4_804u32;
        let worker = format!("zmq:{index}");
        let mut srv = ServicerRank::start(linear_cfg(false, 0.0), index).await;
        let prompt = [29_101u32, 29_102, 29_103];

        script::enqueue(
            &worker,
            vec![parse_script(serde_json::json!({
                "output_text": "",
                "finish_reason": "error"
            }))],
        )
        .expect("enqueue bare");
        let (bare_before, bare_status) =
            ServicerRank::send_err(&mut srv.client, "scr-srv-bare", &prompt, 4).await;
        assert!(
            bare_before.is_empty(),
            "scr-srv-bare: tokenless refusal must fail on the first read, saw {bare_before:?}"
        );
        assert_eq!(bare_status.code(), tonic::Code::Internal);
        assert!(!smg_grpc_client::is_constraint_refusal(&bare_status));
        assert!(!bare_status.message().is_empty());
        let bare_message = bare_status.message().to_string();

        for (case, script_json, want_code, want_refusal, want_fragment, masked_path) in [
            (
                "scr-srv-val",
                serde_json::json!({
                    "error": {"code": "validation_error", "message": "bad param at /tmp/secret.py"}
                }),
                tonic::Code::InvalidArgument,
                false,
                Some("bad param"),
                Some("/tmp/secret.py"),
            ),
            (
                "scr-srv-grammar",
                serde_json::json!({
                    "error": {
                        "code": "validation_error",
                        "message": "Invalid structured outputs: /project/schema.cc:12: bad range"
                    }
                }),
                tonic::Code::InvalidArgument,
                true,
                Some("bad range"),
                Some("/project/schema.cc"),
            ),
            (
                "scr-srv-paused",
                serde_json::json!({
                    "error": {
                        "code": "engine_paused",
                        "message": "Generation is paused. Please retry after it resumes.",
                        "retryable": true
                    }
                }),
                tonic::Code::Internal,
                false,
                None,
                None,
            ),
        ] {
            script::enqueue(&worker, vec![parse_script(script_json)]).expect(case);
            let (before, err_status) =
                ServicerRank::send_err(&mut srv.client, case, &prompt, 4).await;
            assert!(
                before.is_empty(),
                "{case}: tokenless refusal must emit no frame before error, saw {before:?}"
            );
            assert_eq!(err_status.code(), want_code, "{case}: {err_status}");
            assert_eq!(
                smg_grpc_client::is_constraint_refusal(&err_status),
                want_refusal,
                "{case}: {err_status:?}"
            );
            if let Some(fragment) = want_fragment {
                assert!(
                    err_status.message().contains(fragment),
                    "{case}: expected {fragment:?} in {:?}",
                    err_status.message()
                );
            } else {
                assert_eq!(
                    err_status.message(),
                    bare_message,
                    "{case}: non-validation cause must fall back to the bare Error status message"
                );
            }
            if let Some(path) = masked_path {
                assert!(
                    !err_status.message().contains(path),
                    "{case}: expected {path:?} to be masked in {:?}",
                    err_status.message()
                );
            }
        }

        script::enqueue(
            &worker,
            vec![parse_script(serde_json::json!({
                "output_ids": [51, 52],
                "chunks": [1, 1],
                "error": {"code": "validation_error", "message": "failed after token"}
            }))],
        )
        .expect("enqueue after-token error");
        let (after_tok_frames, after_tok_status) =
            ServicerRank::send_err(&mut srv.client, "scr-srv-after-tok", &prompt, 4).await;
        assert_eq!(
            after_tok_frames.len(),
            1,
            "expected exactly one streamed chunk before error, saw {after_tok_frames:?}"
        );
        match after_tok_frames[0].response.as_ref() {
            Some(vllm::generate_response::Response::Chunk(ch)) => {
                assert_eq!(ch.token_ids, vec![51]);
            }
            other => panic!("scr-srv-after-tok: expected Chunk([51]), got {other:?}"),
        }
        assert_eq!(after_tok_status.code(), tonic::Code::InvalidArgument);
        assert!(!smg_grpc_client::is_constraint_refusal(&after_tok_status));
        assert!(
            after_tok_status.message().contains("failed after token"),
            "{after_tok_status:?}"
        );

        let prompt_a = [29_201u32, 29_202];
        let prompt_b = [29_301u32, 29_302];
        let prompt_c = [29_401u32, 29_402];
        script::enqueue(
            &worker,
            vec![
                parse_script(serde_json::json!({
                    "input_ids": prompt_a,
                    "stall_ms": 20,
                    "error": {"code": "validation_error", "message": "prompt-a invalid"}
                })),
                parse_script(serde_json::json!({
                    "input_ids": prompt_b,
                    "stall_ms": 10,
                    "error": {
                        "code": "validation_error",
                        "message": "Invalid structured outputs: prompt-b bad schema"
                    }
                })),
                parse_script(serde_json::json!({
                    "input_ids": prompt_c,
                    "output_ids": [41, 42],
                    "finish_reason": "stop"
                })),
            ],
        )
        .expect("enqueue keyed concurrent");

        let mut client_a = srv.client.clone();
        let mut client_b = srv.client.clone();
        let mut client_c = srv.client.clone();
        let ((before_a, status_a), (before_b, status_b), frames_c) = tokio::join!(
            ServicerRank::send_err(&mut client_a, "conc-a", &prompt_a, 4),
            ServicerRank::send_err(&mut client_b, "conc-b", &prompt_b, 4),
            ServicerRank::send(&mut client_c, "conc-c", &prompt_c, 4),
        );
        assert!(
            before_a.is_empty(),
            "conc-a: tokenless refusal must fail on first read, saw {before_a:?}"
        );
        assert_eq!(status_a.code(), tonic::Code::InvalidArgument);
        assert!(!smg_grpc_client::is_constraint_refusal(&status_a));
        assert!(
            status_a.message().contains("prompt-a invalid"),
            "{status_a:?}"
        );

        assert!(
            before_b.is_empty(),
            "conc-b: tokenless refusal must fail on first read, saw {before_b:?}"
        );
        assert_eq!(status_b.code(), tonic::Code::InvalidArgument);
        assert!(smg_grpc_client::is_constraint_refusal(&status_b));
        assert!(
            status_b.message().contains("prompt-b bad schema"),
            "{status_b:?}"
        );

        let (last_c, leading_c) = frames_c.split_last().expect("conc-c must yield frames");
        let chunk_tokens_c: Vec<Vec<u32>> = leading_c
            .iter()
            .map(|frame| match frame.response.as_ref() {
                Some(vllm::generate_response::Response::Chunk(ch)) => ch.token_ids.clone(),
                other => panic!("conc-c: expected leading Chunk, got {other:?}"),
            })
            .collect();
        assert_eq!(
            chunk_tokens_c,
            vec![vec![41], vec![42]],
            "conc-c must stream both chunks independently of Complete"
        );
        match last_c.response.as_ref() {
            Some(vllm::generate_response::Response::Complete(c)) => {
                assert_eq!(c.output_ids, vec![41, 42]);
                assert_eq!(c.finish_reason, "stop");
                assert_eq!(c.completion_tokens, 2);
            }
            other => panic!("conc-c: expected trailing Complete, got {other:?}"),
        }

        srv.shutdown().await;
    }

    async fn send_raw_add(
        input: &mut zeromq::RouterSendHalf,
        engine_id: &EngineId,
        layout: &VllmLayout,
        id: &str,
        prompt: &[u32],
        max_tokens: u32,
    ) {
        send_raw_add_with_logprobs(input, engine_id, layout, id, prompt, max_tokens, None).await;
    }

    async fn send_raw_add_with_logprobs(
        input: &mut zeromq::RouterSendHalf,
        engine_id: &EngineId,
        layout: &VllmLayout,
        id: &str,
        prompt: &[u32],
        max_tokens: u32,
        logprobs: Option<i32>,
    ) {
        let req = EngineCoreRequest {
            request_id: id.to_string(),
            prompt_token_ids: Some(prompt.to_vec()),
            sampling_params: Some(EngineCoreSamplingParams {
                max_tokens,
                logprobs,
                ..Default::default()
            }),
            ..Default::default()
        };
        let (payload, aux) = VllmProtocol::encode_add(&req, layout).expect("encode add");
        send_message(
            input,
            engine_id,
            EngineCoreRequestType::Add.to_frame(),
            payload.into(),
            aux,
        )
        .await
        .expect("send add");
    }

    async fn assert_dead_frame_then_quiet(
        output: &mut zeromq::PullSocket,
        layout: &VllmLayout,
        task: tokio::task::JoinHandle<()>,
        tag: &str,
    ) {
        use engine_zmq_client::protocol::vllm::output::decode_engine_core_outputs;
        use zeromq::prelude::SocketRecv;
        loop {
            let frames = within(output.recv(), tag)
                .await
                .expect("raw recv")
                .into_vec();
            if frames.len() == 1 && frames[0].as_ref() == ENGINE_CORE_DEAD_SENTINEL {
                assert!(
                    decode_engine_core_outputs(&frames).is_err(),
                    "{tag}: sentinel must not be msgpack"
                );
                break;
            }
            let batch = VllmProtocol::decode_batch(&frames, layout).unwrap_or_else(|e| {
                panic!("{tag}: unexpected non-sentinel frames ({frames:?}): {e}")
            });
            assert!(
                batch.finished_request_ids.is_empty(),
                "{tag}: in-flight request must not finish: {:?}",
                batch.finished_request_ids
            );
            for out in &batch.outputs {
                assert!(
                    out.finish_reason.is_none(),
                    "{tag}: in-flight request got finish_reason {:?}",
                    out.finish_reason
                );
            }
        }
        within(task, tag).await.expect("rank task exits cleanly");
        assert!(
            tokio::time::timeout(Duration::from_millis(150), output.recv())
                .await
                .is_err(),
            "{tag}: no message may follow ENGINE_CORE_DEAD"
        );
    }

    #[tokio::test]
    async fn an_engine_dead_rank_sends_one_raw_frame_and_drops_in_flight_work() {
        use zeromq::prelude::SocketRecv;

        let ids: Vec<u32> = (1..=16).collect();
        for (tag, index, realistic, in_flight) in [
            ("realistic-in-flight", 4_600u32, true, true),
            ("canned-in-flight", 4_601, false, true),
            ("idle", 4_602, true, false),
        ] {
            let dir = tempfile::tempdir().expect("tempdir");
            let ep = |n: &str| format!("ipc://{}", dir.path().join(n).display());
            let (hs, inp, out) = (ep("hs.sock"), ep("in.sock"), ep("out.sock"));
            let mut cfg = linear_cfg(false, 20.0);
            cfg.realistic = realistic;
            cfg.output_tokens = 200;
            cfg.gen_delay = Duration::from_millis(40);
            let (_stop, mut tasks) = spawn_ranks(Arc::new(cfg), &hs, &[index]);
            let task = tasks.pop().expect("rank task");
            let mut transport = connect_handshake(&hs, 1, &inp, &out, Duration::from_secs(10))
                .await
                .expect("handshake");
            let engine_id = transport.engines[0].engine_id.clone();
            let layout = VllmProtocol::read_layout(&transport.engines[0].ready_response);
            let name = format!("zmq:{index}");
            let mut input_recv = transport.input_recv;
            #[expect(clippy::disallowed_methods, reason = "aborted before test returns")]
            let recv_driver = tokio::spawn(async move { while input_recv.recv().await.is_ok() {} });

            let engine = if realistic {
                Some(find_rank_engine(&name).await)
            } else {
                None
            };
            if in_flight {
                send_raw_add(
                    &mut transport.input_send,
                    &engine_id,
                    &layout,
                    "r1",
                    &ids,
                    200,
                )
                .await;
                let first = within(transport.output_socket.recv(), tag)
                    .await
                    .expect("token")
                    .into_vec();
                let batch = VllmProtocol::decode_batch(&first, &layout).expect("token batch");
                assert_eq!(batch.outputs.len(), 1, "{tag}");
                assert_eq!(batch.outputs[0].new_token_ids.len(), 1, "{tag}");
                assert!(batch.outputs[0].finish_reason.is_none(), "{tag}");
                assert!(batch.finished_request_ids.is_empty(), "{tag}");
                if let Some(engine) = &engine {
                    engine.pause();
                }
            }

            assert!(send_engine_dead(&name), "{tag}: first call triggers death");
            assert!(!send_engine_dead(&name), "{tag}: second call returns false");
            assert_dead_frame_then_quiet(&mut transport.output_socket, &layout, task, tag).await;

            within(
                async {
                    while let Some(ev) = transport.input_events.next().await {
                        if matches!(ev, zeromq::SocketEvent::Disconnected(peer) if peer[..] == engine_id[..])
                        {
                            return;
                        }
                    }
                    panic!("{tag}: input monitor closed without peer disconnect");
                },
                tag,
            )
            .await;
            recv_driver.abort();
            if let Some(engine) = engine {
                if in_flight {
                    assert!(
                        engine.fault_status().paused,
                        "{tag}: engine stays paused during release check"
                    );
                }
                wait_engine_idle(&engine).await;
                let load = engine.load();
                assert_eq!(
                    (
                        engine.in_flight(),
                        load.num_running_reqs,
                        load.num_waiting_reqs,
                        load.num_used_tokens,
                    ),
                    (0, 0, 0, 0),
                    "{tag}: engine released request and blocks while paused"
                );
            }
        }
    }

    #[tokio::test]
    async fn an_engine_dead_hook_armed_before_handshake_sends_the_frame_first() {
        use engine_zmq_client::protocol::vllm::output::decode_engine_core_outputs;
        use zeromq::prelude::SocketRecv;

        let dir = tempfile::tempdir().expect("tempdir");
        let ep = |n: &str| format!("ipc://{}", dir.path().join(n).display());
        let (hs, inp, out) = (ep("hs.sock"), ep("in.sock"), ep("out.sock"));
        let (_stop, mut tasks) = spawn_ranks(Arc::new(linear_cfg(false, 0.0)), &hs, &[4_608]);
        let task = tasks.pop().expect("rank task");

        within(
            async {
                while !send_engine_dead("zmq:4608") {
                    tokio::time::sleep(Duration::from_millis(5)).await;
                }
            },
            "rank registered before handshake endpoint bound",
        )
        .await;
        assert!(
            !send_engine_dead("zmq:4608"),
            "second call returns false once armed"
        );
        assert!(
            rank_output_counts("zmq:4608").is_none(),
            "output counts stay absent until the rank connects"
        );

        let mut transport = connect_handshake(&hs, 1, &inp, &out, Duration::from_secs(10))
            .await
            .expect("handshake succeeds after pre-handshake arming");
        let engine_id = transport.engines[0].engine_id.clone();
        let layout = VllmProtocol::read_layout(&transport.engines[0].ready_response);

        let frames = within(
            transport.output_socket.recv(),
            "first message is dead frame",
        )
        .await
        .expect("raw recv")
        .into_vec();
        assert_eq!(frames.len(), 1, "one raw frame: {frames:?}");
        assert_eq!(frames[0].as_ref(), ENGINE_CORE_DEAD_SENTINEL);
        assert!(decode_engine_core_outputs(&frames).is_err());

        send_raw_add(
            &mut transport.input_send,
            &engine_id,
            &layout,
            "after-pre-dead",
            &[1, 2, 3],
            4,
        )
        .await;
        within(task, "pre-dead rank exits")
            .await
            .expect("rank task exits cleanly");
        assert!(
            tokio::time::timeout(Duration::from_millis(150), transport.output_socket.recv())
                .await
                .is_err(),
            "no output may follow ENGINE_CORE_DEAD"
        );
        assert!(!send_engine_dead("zmq:4608"));

        let (stop2, mut tasks2) = spawn_ranks(
            Arc::new(linear_cfg(false, 0.0)),
            &ep("hs-never.sock"),
            &[4_609],
        );
        let task2 = tasks2.pop().expect("dialing rank task");
        within(
            async {
                while !send_engine_dead("zmq:4609") {
                    tokio::time::sleep(Duration::from_millis(5)).await;
                }
            },
            "dialing rank registered before bind",
        )
        .await;
        let _ = stop2.send(true);
        within(task2, "armed dialing rank stops on shutdown")
            .await
            .expect("dialing rank exits without panic");
        assert!(!send_engine_dead("zmq:4609"));
    }

    #[tokio::test]
    async fn a_tie_between_engine_dead_and_inbound_add_emits_only_the_dead_frame() {
        use zeromq::prelude::SocketRecv;

        const ROUNDS: u32 = 20;
        let dir = tempfile::tempdir().expect("tempdir");
        let ep = |n: &str| format!("ipc://{}", dir.path().join(n).display());
        let mut pf_cfg = linear_cfg(false, 0.0);
        pf_cfg.realistic = false;
        pf_cfg.role = Some(Role::Prefill);
        let pf_cfg = Arc::new(pf_cfg);

        // Drive each rank future directly so it parks inside `select!` after its warm request,
        // then queue both the inbound Add and the death trigger before polling the rank again.
        let mut parked = Vec::with_capacity(ROUNDS as usize);
        for i in 0..ROUNDS {
            let index = 4_620 + i;
            let (hs, inp, out) = (
                ep(&format!("hs-tie-{i}.sock")),
                ep(&format!("in-tie-{i}.sock")),
                ep(&format!("out-tie-{i}.sock")),
            );
            let mut rank_fut = Box::pin(serve_until(
                Arc::clone(&pf_cfg),
                hs.clone(),
                index,
                pending(),
            ));
            let mut transport = tokio::select! {
                () = &mut rank_fut => panic!("rank {index} exited during handshake"),
                connected = connect_handshake(&hs, 1, &inp, &out, Duration::from_secs(10)) => {
                    connected.expect("handshake")
                }
            };
            let id = transport.engines[0].engine_id.clone();
            let layout = VllmProtocol::read_layout(&transport.engines[0].ready_response);
            let warm = async {
                send_raw_add(&mut transport.input_send, &id, &layout, "warm", &[1, 2], 1).await;
                let frames = within(transport.output_socket.recv(), "warm Stop")
                    .await
                    .expect("recv")
                    .into_vec();
                let batch = VllmProtocol::decode_batch(&frames, &layout).expect("warm decode");
                assert_eq!(
                    batch.outputs[0].finish_reason,
                    Some(EngineCoreFinishReason::Stop)
                );
            };
            tokio::select! {
                () = &mut rank_fut => panic!("rank {index} exited during warm request"),
                () = warm => {}
            }
            send_raw_add(
                &mut transport.input_send,
                &id,
                &layout,
                "tie",
                &[1, 2, 3],
                1,
            )
            .await;
            parked.push((index, rank_fut, transport));
        }

        // Let the socket IO tasks deliver the queued Adds while every rank future stays paused.
        tokio::time::sleep(Duration::from_millis(20)).await;
        for (index, _, _) in &parked {
            assert!(send_engine_dead(&format!("zmq:{index}")));
        }

        let checks = parked
            .into_iter()
            .map(|(index, rank_fut, mut transport)| async move {
                let recv_dead = async {
                    let frames = within(transport.output_socket.recv(), &format!("tie-{index}"))
                        .await
                        .expect("recv")
                        .into_vec();
                    assert_eq!(
                        frames.len(),
                        1,
                        "rank {index} admitted Add instead of dead frame: {frames:?}"
                    );
                    assert_eq!(
                        frames[0].as_ref(),
                        ENGINE_CORE_DEAD_SENTINEL,
                        "rank {index} emitted a batch before ENGINE_CORE_DEAD: {frames:?}"
                    );
                };
                let exit_tag = format!("tie-exit-{index}");
                tokio::join!(within(rank_fut, &exit_tag), recv_dead);
            });
        futures::future::join_all(checks).await;
    }

    #[tokio::test]
    async fn a_draining_rank_retires_its_engine_dead_registration_before_linger() {
        use zeromq::prelude::SocketRecv;

        let dir = tempfile::tempdir().expect("tempdir");
        let ep = |n: &str| format!("ipc://{}", dir.path().join(n).display());
        let (hs, inp, out) = (ep("hs.sock"), ep("in.sock"), ep("out.sock"));
        let (stop, mut tasks) = spawn_ranks(Arc::new(linear_cfg(false, 0.0)), &hs, &[4_615]);
        let task = tasks.pop().expect("rank task");
        let mut transport = connect_handshake(&hs, 1, &inp, &out, Duration::from_secs(10))
            .await
            .expect("handshake");
        let engine_id = transport.engines[0].engine_id.clone();
        let layout = VllmProtocol::read_layout(&transport.engines[0].ready_response);

        // Complete one request so the rank is in the serving loop before shutdown fires.
        send_raw_add(
            &mut transport.input_send,
            &engine_id,
            &layout,
            "warm",
            &[1, 2],
            1,
        )
        .await;
        loop {
            let frames = within(transport.output_socket.recv(), "warm output")
                .await
                .expect("recv")
                .into_vec();
            let batch = VllmProtocol::decode_batch(&frames, &layout).expect("decode");
            if batch.outputs.iter().any(|o| o.finish_reason.is_some()) {
                break;
            }
        }

        let _ = stop.send(true);
        tokio::time::timeout(OUTPUT_LINGER, async {
            while LIVE_RANKS
                .get()
                .is_some_and(|ranks| ranks.lock().unwrap().contains_key("zmq:4615"))
            {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .expect("a draining rank retires its live registration before the writer's linger ends");
        assert!(
            !task.is_finished(),
            "registration must retire while the writer is still lingering"
        );
        assert!(
            !send_engine_dead("zmq:4615"),
            "hook must answer false once the rank commits to drain"
        );
        within(task, "draining rank exits").await.expect("join");
        assert!(
            tokio::time::timeout(Duration::from_millis(150), transport.output_socket.recv())
                .await
                .is_err(),
            "draining rank must not emit ENGINE_CORE_DEAD"
        );
    }

    #[tokio::test]
    async fn an_ended_zmq_rank_leaves_the_arrival_oracle_on_every_exit() {
        use zeromq::prelude::SocketRecv;

        use crate::engine::{records_since, GenEvent, NewRequest};

        let base_cfg = linear_cfg(false, 0.0);
        let probe_params = EngineParams {
            block_size: 16,
            prefix_cache: true,
            kv_capacity_tokens: 4096,
            ..base_cfg.engine.clone()
        };

        async fn probe_oracle(params: &EngineParams, id: &str, prompt: &[u32]) -> u32 {
            let observer = Engine::spawn_named(params.clone(), "oracle-probe".into(), false);
            let (tx, mut rx) = mpsc::unbounded_channel();
            observer.submit(NewRequest {
                request_id: id.to_string(),
                prompt_token_ids: prompt.to_vec(),
                max_new: 1,
                choice: 0,
                events: tx,
            });
            within(
                async {
                    while let Some(ev) = rx.recv().await {
                        if matches!(ev, GenEvent::Done { .. }) {
                            return;
                        }
                    }
                    panic!("observer closed without Done for {id}");
                },
                id,
            )
            .await;
            let rec = records_since(0, usize::MAX)
                .into_iter()
                .rev()
                .find(|r| r.request_id == id)
                .expect("record recorded");
            assert_eq!(rec.cached_tokens, 0, "{id}: fresh observer has empty cache");
            rec.oracle_tokens
        }

        let dir = tempfile::tempdir().expect("tempdir");
        let ep = |n: &str| format!("ipc://{}", dir.path().join(n).display());
        let mut cfg = base_cfg;
        cfg.engine = probe_params.clone();
        cfg.output_tokens = 1;
        let cfg = Arc::new(cfg);

        #[derive(Clone, Copy)]
        enum ExitMode {
            EngineDead,
            Drained,
            InputClosed,
            Live,
        }
        for (mode, tag, index, base_tok) in [
            (ExitMode::EngineDead, "engine-dead", 4_650u32, 910_000u32),
            (ExitMode::Drained, "drained", 4_651, 920_000),
            (ExitMode::InputClosed, "input-closed", 4_652, 930_000),
            (ExitMode::Live, "live", 4_653, 940_000),
        ] {
            let prompt: Vec<u32> = (base_tok + 1..=base_tok + 32).collect();
            let (hs, inp, out) = (
                ep(&format!("hs-{tag}.sock")),
                ep(&format!("in-{tag}.sock")),
                ep(&format!("out-{tag}.sock")),
            );
            let (stop, mut tasks) = spawn_ranks(Arc::clone(&cfg), &hs, &[index]);
            let task = tasks.pop().expect("rank task");
            let mut transport = connect_handshake(&hs, 1, &inp, &out, Duration::from_secs(10))
                .await
                .expect("handshake");
            let engine_id = transport.engines[0].engine_id.clone();
            let layout = VllmProtocol::read_layout(&transport.engines[0].ready_response);
            let name = format!("zmq:{index}");

            send_raw_add(
                &mut transport.input_send,
                &engine_id,
                &layout,
                "warm",
                &prompt,
                1,
            )
            .await;
            loop {
                let frames = within(transport.output_socket.recv(), tag)
                    .await
                    .expect("recv")
                    .into_vec();
                let batch = VllmProtocol::decode_batch(&frames, &layout).expect("decode");
                if batch.outputs.iter().any(|o| o.finish_reason.is_some()) {
                    break;
                }
            }

            assert_eq!(
                probe_oracle(&probe_params, &format!("before-{tag}"), &prompt).await,
                32,
                "{tag}: live rank prefix counted in oracle"
            );

            match mode {
                ExitMode::EngineDead => {
                    assert!(send_engine_dead(&name));
                    assert_dead_frame_then_quiet(&mut transport.output_socket, &layout, task, tag)
                        .await;
                }
                ExitMode::Drained => {
                    let _ = stop.send(true);
                    within(task, "drained exit").await.expect("join");
                }
                ExitMode::InputClosed => {
                    send_message(
                        &mut transport.input_send,
                        &engine_id,
                        bytes::Bytes::from_static(b"\xff"),
                        bytes::Bytes::new(),
                        Vec::new(),
                    )
                    .await
                    .expect("send malformed frame");
                    within(task, "input-closed exit").await.expect("join");
                }
                ExitMode::Live => {
                    assert_eq!(
                        probe_oracle(&probe_params, "still-live", &prompt).await,
                        32,
                        "live rank stays in oracle"
                    );
                    let _ = stop.send(true);
                    within(task, "live clean stop").await.expect("join");
                    continue;
                }
            }

            assert_eq!(
                probe_oracle(&probe_params, &format!("after-{tag}"), &prompt).await,
                0,
                "{tag}: ended rank prefix must drop out of oracle"
            );
            assert!(
                fleet_engines().iter().any(|e| e.name() == name),
                "{tag}: ended rank stays in fleet_engines for admin counters"
            );
        }
    }

    #[tokio::test]
    async fn a_dead_rank_fails_servicer_streams_loads_and_health() {
        use smg_grpc_client::common_proto::SubscribeKvEventsRequest;
        use tonic::Code;
        use tonic_health::pb::{
            health_check_response::ServingStatus, health_client::HealthClient, HealthCheckRequest,
        };

        let mut cfg = linear_cfg(false, 20.0);
        cfg.output_tokens = 200;
        let mut srv = ServicerRank::start(cfg, 4_605).await;
        let engine = find_rank_engine("zmq:4605").await;
        let health_channel = Channel::from_shared(format!("http://{}", srv.address()))
            .expect("uri")
            .connect()
            .await
            .expect("health connect");
        let mut grpc_health = HealthClient::new(health_channel);

        let initial = srv
            .client
            .health_check(vllm::HealthCheckRequest::default())
            .await
            .expect("health")
            .into_inner();
        assert!(initial.healthy);
        assert_eq!(
            grpc_health
                .check(HealthCheckRequest {
                    service: String::new(),
                })
                .await
                .expect("grpc health")
                .into_inner()
                .status,
            ServingStatus::Serving as i32
        );

        let gen_req = |id: &str| vllm::GenerateRequest {
            request_id: id.to_string(),
            input: Some(vllm::generate_request::Input::Tokenized(
                vllm::TokenizedInput {
                    input_ids: vec![1, 2, 3, 4],
                    ..Default::default()
                },
            )),
            sampling_params: Some(vllm::SamplingParams {
                max_tokens: Some(200),
                ..Default::default()
            }),
            stream: true,
            ..Default::default()
        };
        let mut gen_stream = srv
            .client
            .generate(gen_req("in-flight"))
            .await
            .expect("generate")
            .into_inner();
        let first = within(gen_stream.message(), "first chunk")
            .await
            .expect("chunk ok")
            .expect("chunk");
        assert!(matches!(
            first.response,
            Some(vllm::generate_response::Response::Chunk(_))
        ));
        engine.pause();

        let mut load_stream = srv
            .client
            .subscribe_kv_events(SubscribeKvEventsRequest {
                loads_only: true,
                ..Default::default()
            })
            .await
            .expect("loads_only")
            .into_inner();
        let _ = within(load_stream.message(), "initial load")
            .await
            .expect("load ok")
            .expect("load batch");

        assert!(send_engine_dead("zmq:4605"));

        let gen_err = within(
            async {
                loop {
                    match gen_stream.message().await {
                        Ok(Some(msg)) => assert!(
                            matches!(
                                msg.response,
                                Some(vllm::generate_response::Response::Chunk(_))
                            ),
                            "in-flight stream must not receive Complete: {msg:?}"
                        ),
                        Ok(None) => panic!("in-flight stream ended without error"),
                        Err(status) => return status,
                    }
                }
            },
            "in-flight generate fails",
        )
        .await;
        assert_eq!(gen_err.code(), Code::Unavailable, "{gen_err:?}");
        assert_eq!(gen_err.message(), "engine core reported fatal failure");

        let load_err = within(
            async {
                loop {
                    match load_stream.message().await {
                        Ok(Some(_)) => continue,
                        Ok(None) => panic!("loads_only stream ended without error"),
                        Err(status) => return status,
                    }
                }
            },
            "loads_only fails",
        )
        .await;
        assert_eq!(load_err.code(), Code::Unavailable, "{load_err:?}");
        assert_eq!(load_err.message(), "engine is not alive");

        // The gateway takes a status without a source as the engine's own, not its connection's.
        let port = smg_grpc_client::VllmEngineClient::connect(&format!("grpc://{}", srv.address()))
            .await
            .expect("the servicer still takes connections");
        let refused = match port.subscribe_load_records().await {
            Ok(mut stream) => stream.message().await.expect_err("a dead engine's stream"),
            Err(status) => status,
        };
        assert_eq!(refused.code(), Code::Unavailable, "{refused:?}");
        for answered in [&load_err, &refused] {
            assert!(
                std::error::Error::source(answered).is_none(),
                "{answered:?}"
            );
        }

        let later_gen = srv
            .client
            .generate(gen_req("after-dead"))
            .await
            .expect_err("later generate fails");
        assert_eq!(later_gen.code(), Code::Unavailable, "{later_gen:?}");
        assert!(
            later_gen
                .message()
                .contains("engine core reported fatal failure"),
            "{later_gen:?}"
        );

        let later_loads = srv
            .client
            .get_loads(vllm::GetLoadsRequest::default())
            .await
            .expect_err("get_loads fails");
        assert_eq!(later_loads.code(), Code::Unavailable, "{later_loads:?}");
        assert_eq!(later_loads.message(), "engine is not alive");

        let dead_health = srv
            .client
            .health_check(vllm::HealthCheckRequest::default())
            .await
            .expect("health")
            .into_inner();
        assert!(!dead_health.healthy);
        assert_eq!(dead_health.message, "Engine is not alive");
        assert_eq!(
            grpc_health
                .check(HealthCheckRequest {
                    service: String::new(),
                })
                .await
                .expect("grpc health")
                .into_inner()
                .status,
            ServingStatus::NotServing as i32
        );

        let task = srv.tasks.pop().expect("rank task");
        within(task, "rank task exits").await.expect("join");
        assert!(engine.fault_status().paused);
        wait_engine_idle(&engine).await;
        let load = engine.load();
        assert_eq!(
            (
                engine.in_flight(),
                load.num_running_reqs,
                load.num_waiting_reqs,
                load.num_used_tokens,
            ),
            (0, 0, 0, 0),
            "paused engine released request and blocks"
        );
        srv.shutdown().await;
    }

    async fn start_admin_for_test() -> (u16, oneshot::Sender<()>, tokio::task::JoinHandle<()>) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind admin");
        let port = listener.local_addr().expect("addr").port();
        let (stop, stopped) = oneshot::channel::<()>();
        #[expect(clippy::disallowed_methods, reason = "joined before returning")]
        let server = tokio::spawn(admin::serve_with_listener_until(
            Arc::new(Config::default()),
            listener,
            async move {
                let _ = stopped.await;
            },
        ));
        (port, stop, server)
    }

    async fn wait_live_rank_engine(name: &str) -> Engine {
        tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                if let Some(e) = fleet_engines()
                    .into_iter()
                    .find(|e| e.name() == name && e.is_live())
                {
                    return e;
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("live replacement joins fleet")
    }

    #[tokio::test]
    async fn replacing_a_paused_zmq_rank_on_input_close_drains_its_detached_forwarders() {
        use zeromq::SocketRecv;

        let (admin_port, admin_stop, admin_server) = start_admin_for_test().await;
        tls::install_crypto_provider();
        #[expect(clippy::disallowed_methods, reason = "crypto provider installed above")]
        let http = reqwest::Client::builder().no_proxy().build().expect("http");
        let post = async |path: &str| {
            let url = format!("http://127.0.0.1:{admin_port}/admin/{path}");
            let answer = http.post(url).send().await.expect("admin response");
            (answer.status().as_u16(), answer.text().await.expect("text"))
        };
        let get = async |path: &str| {
            let url = format!("http://127.0.0.1:{admin_port}/admin/{path}");
            let answer = http.get(url).send().await.expect("admin response");
            (answer.status().as_u16(), answer.text().await.expect("text"))
        };

        let dir = tempfile::tempdir().expect("tempdir");
        let ep = |name: &str| format!("ipc://{}", dir.path().join(name).display());
        let mut cfg = linear_cfg(false, 20.0);
        cfg.engine.max_running = 1;
        cfg.output_tokens = 20;
        cfg.zmq_add_delay_ms = 200;
        let cfg = Arc::new(cfg);

        let (_stop1, mut tasks1) = spawn_ranks(Arc::clone(&cfg), &ep("hs1.sock"), &[4_693]);
        let rank1 = tasks1.pop().expect("rank1");
        let mut t1 = connect_handshake(
            &ep("hs1.sock"),
            1,
            &ep("in1.sock"),
            &ep("out1.sock"),
            Duration::from_secs(10),
        )
        .await
        .expect("handshake rank1");
        let engine_id1 = t1.engines[0].engine_id.clone();
        let layout1 = VllmProtocol::read_layout(&t1.engines[0].ready_response);
        let old = find_rank_engine("zmq:4693").await;

        send_raw_add(
            &mut t1.input_send,
            &engine_id1,
            &layout1,
            "paused-req",
            &[1, 2, 3, 4],
            20,
        )
        .await;
        loop {
            let frames = within(t1.output_socket.recv(), "first token")
                .await
                .expect("recv")
                .into_vec();
            let batch = VllmProtocol::decode_batch(&frames, &layout1).expect("decode");
            if batch.outputs.iter().any(|o| o.request_id == "paused-req") {
                break;
            }
        }
        old.pause();
        assert!(old.fault_status().paused);
        assert_eq!(old.load().num_running_reqs, 1);
        assert!(old.load().num_used_tokens > 0);
        send_raw_add(
            &mut t1.input_send,
            &engine_id1,
            &layout1,
            "paused-wait",
            &[5, 6, 7, 8],
            2,
        )
        .await;
        within(
            async {
                while old.in_flight() < 2 {
                    tokio::task::yield_now().await;
                }
            },
            "second request queues on paused engine",
        )
        .await;

        send_raw_add(
            &mut t1.input_send,
            &engine_id1,
            &layout1,
            "paused-delayed",
            &[9, 10, 11, 12],
            2,
        )
        .await;
        send_message(
            &mut t1.input_send,
            &engine_id1,
            bytes::Bytes::from_static(b"\xff"),
            bytes::Bytes::new(),
            Vec::new(),
        )
        .await
        .expect("send malformed frame");
        within(rank1, "paused rank1 input-closed exit")
            .await
            .expect("join rank1");
        assert!(!old.is_live());

        let (stop2, mut tasks2) = spawn_ranks(Arc::clone(&cfg), &ep("hs2.sock"), &[4_693]);
        let rank2 = tasks2.pop().expect("rank2");
        let _t2 = connect_handshake(
            &ep("hs2.sock"),
            1,
            &ep("in2.sock"),
            &ep("out2.sock"),
            Duration::from_secs(10),
        )
        .await
        .expect("handshake rank2");
        let live = wait_live_rank_engine("zmq:4693").await;
        assert!(live.is_live());

        // Replacement hides `old` from both single-rank and `all` selectors.
        assert_eq!(post("fault/zmq:4693/pause").await.0, 200);
        let (status, all_body) = get("fault/all").await;
        assert_eq!(status, 200, "{all_body}");
        let all_json: serde_json::Value = serde_json::from_str(&all_body).expect("json");
        let rows: Vec<_> = all_json["workers"]
            .as_array()
            .expect("workers")
            .iter()
            .filter(|w| w["worker"] == "zmq:4693")
            .collect();
        assert_eq!(rows.len(), 1, "{all_body}");
        assert_eq!(rows[0]["paused"], true);
        assert!(live.fault_status().paused);
        assert_eq!(post("fault/zmq:4693/resume").await.0, 200);

        let mut finished = BTreeMap::new();
        while finished.len() < 3 {
            let frames = within(t1.output_socket.recv(), "detached forwarder terminal")
                .await
                .expect("recv")
                .into_vec();
            let batch = VllmProtocol::decode_batch(&frames, &layout1).expect("decode");
            for out in batch.outputs {
                if let Some(reason) = out.finish_reason {
                    finished.insert(out.request_id.to_string(), reason);
                }
            }
        }
        assert_eq!(
            finished,
            BTreeMap::from([
                ("paused-delayed".to_string(), EngineCoreFinishReason::Length),
                ("paused-req".to_string(), EngineCoreFinishReason::Length),
                ("paused-wait".to_string(), EngineCoreFinishReason::Length),
            ])
        );

        wait_engine_idle(&old).await;
        assert!(!old.fault_status().paused);
        let load = old.load();
        assert_eq!(
            (
                old.in_flight(),
                load.num_running_reqs,
                load.num_waiting_reqs,
                load.num_used_tokens,
            ),
            (0, 0, 0, 0),
            "retired paused engine must complete requests and release KV blocks on InputClosed"
        );

        let _ = stop2.send(true);
        within(rank2, "rank2 clean stop").await.expect("join rank2");
        let _ = admin_stop.send(());
        within(admin_server, "admin stop")
            .await
            .expect("join admin");
    }

    #[tokio::test]
    async fn pausing_a_retired_zmq_rank_before_replacement_does_not_strand_detached_forwarders() {
        use zeromq::SocketRecv;

        let (admin_port, admin_stop, admin_server) = start_admin_for_test().await;
        tls::install_crypto_provider();
        #[expect(clippy::disallowed_methods, reason = "crypto provider installed above")]
        let http = reqwest::Client::builder().no_proxy().build().expect("http");
        let post = async |path: &str| {
            let url = format!("http://127.0.0.1:{admin_port}/admin/{path}");
            let answer = http.post(url).send().await.expect("admin response");
            (answer.status().as_u16(), answer.text().await.expect("text"))
        };

        let dir = tempfile::tempdir().expect("tempdir");
        let ep = |name: &str| format!("ipc://{}", dir.path().join(name).display());
        let mut cfg = linear_cfg(false, 20.0);
        cfg.engine.max_running = 1;
        cfg.output_tokens = 20;
        cfg.zmq_add_delay_ms = 1;
        let cfg = Arc::new(cfg);

        let (_stop1, mut tasks1) = spawn_ranks(Arc::clone(&cfg), &ep("hs1.sock"), &[4_695]);
        let rank1 = tasks1.pop().expect("rank1");
        let mut t1 = connect_handshake(
            &ep("hs1.sock"),
            1,
            &ep("in1.sock"),
            &ep("out1.sock"),
            Duration::from_secs(10),
        )
        .await
        .expect("handshake rank1");
        let engine_id1 = t1.engines[0].engine_id.clone();
        let layout1 = VllmProtocol::read_layout(&t1.engines[0].ready_response);
        let old = find_rank_engine("zmq:4695").await;

        send_raw_add(
            &mut t1.input_send,
            &engine_id1,
            &layout1,
            "running-req",
            &[1, 2, 3, 4],
            20,
        )
        .await;
        loop {
            let frames = within(t1.output_socket.recv(), "first token")
                .await
                .expect("recv")
                .into_vec();
            let batch = VllmProtocol::decode_batch(&frames, &layout1).expect("decode");
            if batch.outputs.iter().any(|o| o.request_id == "running-req") {
                break;
            }
        }
        assert_eq!(post("fault/zmq:4695/pause").await.0, 200);
        assert!(old.fault_status().paused);

        let gate = HandOverGate::hold(4_695);
        send_raw_add(
            &mut t1.input_send,
            &engine_id1,
            &layout1,
            "delayed-req",
            &[9, 10, 11, 12],
            2,
        )
        .await;
        send_message(
            &mut t1.input_send,
            &engine_id1,
            bytes::Bytes::from_static(b"\xff"),
            bytes::Bytes::new(),
            Vec::new(),
        )
        .await
        .expect("send malformed frame");
        within(rank1, "paused rank1 input-closed exit")
            .await
            .expect("join rank1");
        assert!(!old.is_live());

        // Intervening pause AFTER Retire::drop and BEFORE replacement registers must not re-pause.
        let (status, pause_body) = post("fault/zmq:4695/pause").await;
        assert_eq!(status, 200, "{pause_body}");
        old.pause();

        let (stop2, mut tasks2) = spawn_ranks(Arc::clone(&cfg), &ep("hs2.sock"), &[4_695]);
        let rank2 = tasks2.pop().expect("rank2");
        let _t2 = connect_handshake(
            &ep("hs2.sock"),
            1,
            &ep("in2.sock"),
            &ep("out2.sock"),
            Duration::from_secs(10),
        )
        .await
        .expect("handshake rank2");
        let live = wait_live_rank_engine("zmq:4695").await;
        assert!(live.is_live());

        // Hold `delayed-req` unsubmitted through retirement, intervening pause, replacement
        // registration, and `running-req` draining to idle, then release it.
        let mut finished = BTreeMap::new();
        while !finished.contains_key("running-req") {
            let frames = tokio::time::timeout(Duration::from_secs(3), t1.output_socket.recv())
                .await
                .expect("detached running forwarder must finish despite intervening pause")
                .expect("recv")
                .into_vec();
            let batch = VllmProtocol::decode_batch(&frames, &layout1).expect("decode");
            for out in batch.outputs {
                if let Some(reason) = out.finish_reason {
                    finished.insert(out.request_id.to_string(), reason);
                }
            }
        }
        assert!(
            !finished.contains_key("delayed-req"),
            "HandOverGate must hold delayed-req unsubmitted until released"
        );
        wait_engine_idle(&old).await;
        gate.release();
        drop(gate);

        while finished.len() < 2 {
            let frames = tokio::time::timeout(Duration::from_secs(3), t1.output_socket.recv())
                .await
                .expect("detached delayed forwarder must finish after gate release")
                .expect("recv")
                .into_vec();
            let batch = VllmProtocol::decode_batch(&frames, &layout1).expect("decode");
            for out in batch.outputs {
                if let Some(reason) = out.finish_reason {
                    finished.insert(out.request_id.to_string(), reason);
                }
            }
        }
        assert_eq!(
            finished,
            BTreeMap::from([
                ("delayed-req".to_string(), EngineCoreFinishReason::Length),
                ("running-req".to_string(), EngineCoreFinishReason::Length),
            ])
        );
        assert!(!old.fault_status().paused);
        wait_engine_idle(&old).await;
        let load = old.load();
        assert_eq!(
            (
                old.in_flight(),
                load.num_running_reqs,
                load.num_waiting_reqs,
                load.num_used_tokens,
            ),
            (0, 0, 0, 0)
        );

        let _ = stop2.send(true);
        within(rank2, "rank2 clean stop").await.expect("join rank2");
        let _ = admin_stop.send(());
        within(admin_server, "admin stop")
            .await
            .expect("join admin");
    }

    async fn spawn_kv_rank_for_admin(
        dir: &tempfile::TempDir,
        tag: &str,
        index: u32,
    ) -> (
        tokio::task::JoinHandle<()>,
        Engine,
        Box<dyn std::any::Any + Send>,
    ) {
        let ep = |n: &str| format!("ipc://{}", dir.path().join(format!("{tag}-{n}")).display());
        let name = format!("zmq:{index}");
        let before = fleet_engines()
            .into_iter()
            .filter(|e| e.name() == name)
            .count();
        let cfg = Arc::new(Config {
            realistic: true,
            ..Config::default()
        });
        let publisher = kv_zmq::bind_ephemeral(true).await.expect("bind publisher");
        #[expect(clippy::disallowed_methods, reason = "joined or aborted by caller")]
        let rank = tokio::spawn(serve_until_with_kv(
            cfg,
            ep("hs.sock"),
            index,
            Some((kv_zmq::KvZmqConfig::default(), publisher)),
            pending(),
        ));
        let transport = connect_handshake(
            &ep("hs.sock"),
            1,
            &ep("in.sock"),
            &ep("out.sock"),
            Duration::from_secs(10),
        )
        .await
        .expect("handshake");
        let engine = tokio::time::timeout(Duration::from_secs(10), async {
            loop {
                let mut found: Vec<_> = fleet_engines()
                    .into_iter()
                    .filter(|e| e.name() == name)
                    .collect();
                if found.len() > before {
                    return found.pop().expect("registered engine");
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("rank engine joins fleet");
        (rank, engine, Box::new(transport))
    }

    #[tokio::test]
    async fn a_restart_of_a_zmq_rank_that_died_or_aborted_is_service_unavailable() {
        let (port, stop, server) = start_admin_for_test().await;
        tls::install_crypto_provider();
        #[expect(clippy::disallowed_methods, reason = "crypto provider installed above")]
        let http = reqwest::Client::builder().no_proxy().build().expect("http");
        let post = async |path: &str| {
            let url = format!("http://127.0.0.1:{port}/admin/{path}");
            let answer = http.post(url).send().await.expect("an answer");
            (answer.status().as_u16(), answer.text().await.expect("text"))
        };
        let dir = tempfile::tempdir().expect("tempdir");

        let (rank, engine, _transport) = spawn_kv_rank_for_admin(&dir, "died", 4_618).await;
        assert_eq!(post("fault/zmq:4618/restart-publisher").await.0, 200);
        assert_eq!(engine.fault_status().generation, 1);
        engine.pause();
        assert_eq!(post("zmq/zmq:4618/engine-dead").await.0, 200);
        within(rank, "rank exits").await.expect("join rank");
        assert!(
            engine.fault_status().paused,
            "engine-dead preserves pause state"
        );
        let (status, why) = post("fault/zmq:4618/restart-publisher").await;
        assert_eq!(status, 503, "{why}");
        assert!(why.starts_with("zmq:4618: "), "{why}");
        assert_eq!(engine.fault_status().generation, 1, "nothing restarted");

        let (rank, engine, _transport) = spawn_kv_rank_for_admin(&dir, "abort", 4_690).await;
        assert_eq!(post("fault/zmq:4690/restart-publisher").await.0, 200);
        assert_eq!(engine.fault_status().generation, 1);
        rank.abort();
        assert!(within(rank, "aborted rank")
            .await
            .expect_err("cancelled")
            .is_cancelled());
        assert!(!engine.is_live());
        let (status, why) = post("fault/zmq:4690/restart-publisher").await;
        assert_eq!(status, 503, "{why}");
        assert!(why.starts_with("zmq:4690: "), "{why}");
        assert_eq!(engine.fault_status().generation, 1, "nothing restarted");

        let get = async |path: &str| {
            let url = format!("http://127.0.0.1:{port}/admin/{path}");
            let answer = http.get(url).send().await.expect("an answer");
            (answer.status().as_u16(), answer.text().await.expect("text"))
        };
        let (rank1, old, _t1) = spawn_kv_rank_for_admin(&dir, "r1", 4_691).await;
        assert_eq!(post("fault/zmq:4691/restart-publisher").await.0, 200);
        assert_eq!(post("zmq/zmq:4691/engine-dead").await.0, 200);
        within(rank1, "rank1 exits").await.expect("join rank1");
        assert_eq!(post("fault/zmq:4691/restart-publisher").await.0, 503);
        let (rank2, live, _t2) = spawn_kv_rank_for_admin(&dir, "r2", 4_691).await;
        let (status, body) = post("fault/zmq:4691/restart-publisher").await;
        assert_eq!(status, 200, "{body}");
        assert_eq!(live.fault_status().generation, 1);
        assert_eq!(old.fault_status().generation, 1);
        let (status, body) = get("fault/all").await;
        assert_eq!(status, 200, "{body}");
        let all_status: serde_json::Value = serde_json::from_str(&body).expect("json");
        let zmq_rows: Vec<_> = all_status["workers"]
            .as_array()
            .expect("workers")
            .iter()
            .filter(|w| w["worker"] == "zmq:4691")
            .collect();
        assert_eq!(zmq_rows.len(), 1, "{body}");
        assert_eq!(zmq_rows[0]["generation"], 1);
        rank2.abort();
        let _ = rank2.await;

        let _ = stop.send(());
        within(server, "admin stops").await.expect("join admin");
    }

    #[tokio::test]
    async fn aborting_a_paused_zmq_rank_reaps_cancelled_requests_and_kv_blocks() {
        use zeromq::SocketRecv;

        let (admin_port, admin_stop, admin_server) = start_admin_for_test().await;
        tls::install_crypto_provider();
        #[expect(clippy::disallowed_methods, reason = "crypto provider installed above")]
        let http = reqwest::Client::builder().no_proxy().build().expect("http");
        let post = async |path: &str| {
            let url = format!("http://127.0.0.1:{admin_port}/admin/{path}");
            let answer = http.post(url).send().await.expect("admin response");
            (answer.status().as_u16(), answer.text().await.expect("text"))
        };
        let get = async |path: &str| {
            let url = format!("http://127.0.0.1:{admin_port}/admin/{path}");
            let answer = http.get(url).send().await.expect("admin response");
            (answer.status().as_u16(), answer.text().await.expect("text"))
        };

        let dir = tempfile::tempdir().expect("tempdir");
        let ep = |name: &str| format!("ipc://{}", dir.path().join(name).display());
        let mut cfg = linear_cfg(false, 20.0);
        cfg.engine.max_running = 1;
        cfg.output_tokens = 200;
        let cfg = Arc::new(cfg);

        let (_stop1, mut tasks1) = spawn_ranks(Arc::clone(&cfg), &ep("hs1.sock"), &[4_694]);
        let rank1 = tasks1.pop().expect("rank1");
        let mut t1 = connect_handshake(
            &ep("hs1.sock"),
            1,
            &ep("in1.sock"),
            &ep("out1.sock"),
            Duration::from_secs(10),
        )
        .await
        .expect("handshake rank1");
        let engine_id1 = t1.engines[0].engine_id.clone();
        let layout1 = VllmProtocol::read_layout(&t1.engines[0].ready_response);
        let old = find_rank_engine("zmq:4694").await;

        send_raw_add(
            &mut t1.input_send,
            &engine_id1,
            &layout1,
            "abort-run",
            &[1, 2, 3, 4],
            200,
        )
        .await;
        loop {
            let frames = within(t1.output_socket.recv(), "first token")
                .await
                .expect("recv")
                .into_vec();
            let batch = VllmProtocol::decode_batch(&frames, &layout1).expect("decode");
            if batch.outputs.iter().any(|o| o.request_id == "abort-run") {
                break;
            }
        }
        old.pause();
        assert!(old.fault_status().paused);
        assert_eq!(old.load().num_running_reqs, 1);
        assert!(old.load().num_used_tokens > 0);
        send_raw_add(
            &mut t1.input_send,
            &engine_id1,
            &layout1,
            "abort-wait",
            &[5, 6, 7, 8],
            200,
        )
        .await;
        within(
            async {
                while old.in_flight() < 2 {
                    tokio::task::yield_now().await;
                }
            },
            "waiting request queues on paused engine",
        )
        .await;

        rank1.abort();
        let err = within(rank1, "aborted paused rank1")
            .await
            .expect_err("rank1 cancelled");
        assert!(err.is_cancelled());
        assert!(!old.is_live());

        let (stop2, mut tasks2) = spawn_ranks(Arc::clone(&cfg), &ep("hs2.sock"), &[4_694]);
        let rank2 = tasks2.pop().expect("rank2");
        let _t2 = connect_handshake(
            &ep("hs2.sock"),
            1,
            &ep("in2.sock"),
            &ep("out2.sock"),
            Duration::from_secs(10),
        )
        .await
        .expect("handshake rank2");
        let live = wait_live_rank_engine("zmq:4694").await;
        assert!(live.is_live());

        assert_eq!(post("fault/zmq:4694/pause").await.0, 200);
        let (status, all_body) = get("fault/all").await;
        assert_eq!(status, 200, "{all_body}");
        let all_json: serde_json::Value = serde_json::from_str(&all_body).expect("json");
        let rows: Vec<_> = all_json["workers"]
            .as_array()
            .expect("workers")
            .iter()
            .filter(|w| w["worker"] == "zmq:4694")
            .collect();
        assert_eq!(rows.len(), 1, "{all_body}");
        assert_eq!(rows[0]["paused"], true);
        assert!(live.fault_status().paused);
        assert_eq!(post("fault/zmq:4694/resume").await.0, 200);

        wait_engine_idle(&old).await;
        assert!(!old.fault_status().paused);
        let load = old.load();
        assert_eq!(
            (
                old.in_flight(),
                load.num_running_reqs,
                load.num_waiting_reqs,
                load.num_used_tokens,
            ),
            (0, 0, 0, 0),
            "aborted paused engine must reap cancelled requests and release KV blocks"
        );

        let _ = stop2.send(true);
        within(rank2, "rank2 clean stop").await.expect("join rank2");
        let _ = admin_stop.send(());
        within(admin_server, "admin stop")
            .await
            .expect("join admin");
    }

    #[tokio::test]
    async fn a_decode_rank_declares_its_role_and_generates() {
        let dir = tempfile::tempdir().unwrap();
        let endpoint = |name: &str| format!("ipc://{}", dir.path().join(name).display());
        let (handshake, input, output) = (
            endpoint("hs.sock"),
            endpoint("in.sock"),
            endpoint("out.sock"),
        );
        let mut cfg = test_config();
        cfg.role = Some(Role::Decode);
        #[expect(
            clippy::disallowed_methods,
            reason = "serve loops until the test drops its handles"
        )]
        let _engine = tokio::spawn(serve(Arc::new(cfg), handshake.clone(), 0));

        let transport = connect_handshake(&handshake, 1, &input, &output, Duration::from_secs(10))
            .await
            .expect("frontend handshake");
        let client = EngineCoreClient::new(transport);
        let ready = &client.engines()[0].ready_response;
        assert_eq!(ready.disaggregation_role(), Some("decode"));
        assert_eq!(ready.bootstrap_address(), None);
        assert_eq!(prompt(&client, "d1", 0).await, 4);
    }

    #[tokio::test]
    async fn a_rank_without_a_role_lists_its_request_types_alone() {
        let dir = tempfile::tempdir().unwrap();
        let endpoint = |name: &str| format!("ipc://{}", dir.path().join(name).display());
        let (handshake, input, output) = (
            endpoint("hs.sock"),
            endpoint("in.sock"),
            endpoint("out.sock"),
        );
        #[expect(
            clippy::disallowed_methods,
            reason = "serve loops until the test drops its handles"
        )]
        let _engine = tokio::spawn(serve(Arc::new(test_config()), handshake.clone(), 0));

        let transport = connect_handshake(&handshake, 1, &input, &output, Duration::from_secs(10))
            .await
            .expect("frontend handshake");
        let client = EngineCoreClient::new(transport);
        let ready = &client.engines()[0].ready_response;
        assert_eq!(ready.request_types, ["add", "abort"]);
        assert_eq!(ready.disaggregation_role(), None);
        assert_eq!(ready.bootstrap_address(), None);
    }

    fn spawn_ranks(
        cfg: Arc<Config>,
        handshake: &str,
        indices: &[u32],
    ) -> (watch::Sender<bool>, Vec<tokio::task::JoinHandle<()>>) {
        let (stop_tx, stop_rx) = watch::channel(false);
        let ranks: Vec<_> = indices
            .iter()
            .map(|&index| {
                let mut stopped = stop_rx.clone();
                serve_until(cfg.clone(), handshake.to_string(), index, async move {
                    let _ = stopped.wait_for(|done| *done).await;
                })
            })
            .collect();
        let tasks = ranks
            .into_iter()
            .map(|rank| {
                #[expect(
                    clippy::disallowed_methods,
                    reason = "callers signal shutdown and abort every rank before returning"
                )]
                tokio::spawn(rank)
            })
            .collect();
        (stop_tx, tasks)
    }

    async fn handshake_ready(
        cfg: Config,
        indices: &[u32],
    ) -> BTreeMap<u32, EngineCoreReadyResponse> {
        let dir = tempfile::tempdir().expect("tempdir");
        let ep = |name: &str| format!("ipc://{}", dir.path().join(name).display());
        let (hs, inp, out) = (ep("hs.sock"), ep("in.sock"), ep("out.sock"));
        let (stop_tx, tasks) = spawn_ranks(Arc::new(cfg), &hs, indices);
        let transport = connect_handshake(&hs, indices.len(), &inp, &out, Duration::from_secs(10))
            .await
            .expect("frontend handshake");
        let ready = transport
            .engines
            .into_iter()
            .map(|e| {
                (
                    e.engine_id.engine_index().expect("indexed rank"),
                    e.ready_response,
                )
            })
            .collect();
        let _ = stop_tx.send(true);
        for task in tasks {
            task.abort();
        }
        ready
    }

    fn ready_limits(r: &EngineCoreReadyResponse) -> (u64, u64, i64, u64, Option<u64>) {
        (
            r.max_num_seqs,
            r.block_size,
            r.max_num_batched_tokens,
            r.num_gpu_blocks,
            r.kv_cache_size_tokens,
        )
    }

    #[tokio::test]
    async fn a_rank_with_default_flags_states_the_mocks_default_limits() {
        let defaults = default_ready_response();
        for (index, realistic) in [(4_220, false), (4_221, true)] {
            let cfg = Config {
                realistic,
                ..Config::default()
            };
            let ready = &handshake_ready(cfg, &[index]).await[&index];
            assert_eq!(
                ready_limits(ready),
                (256, 16, 8192, 32_768, Some(524_288)),
                "realistic={realistic}"
            );
            assert_eq!(ready.max_model_len, 32_768, "realistic={realistic}");
            assert_eq!(ready.vllm_version, defaults.vllm_version);
            assert_eq!(ready.dtype, defaults.dtype);
            assert_eq!(
                ready.kv_cache_max_concurrency,
                defaults.kv_cache_max_concurrency
            );
        }
    }

    #[tokio::test]
    async fn a_rank_with_changed_limits_states_each_in_its_ready_response() {
        for (index, realistic) in [(4_222, false), (4_223, true)] {
            let cfg = Config {
                realistic,
                context_length: 8_192,
                engine: EngineParams {
                    max_running: 160,
                    block_size: 64,
                    max_batched_tokens: 4096,
                    kv_capacity_tokens: 64_001,
                    ..EngineParams::default()
                },
                ..test_config()
            };
            let ready = &handshake_ready(cfg, &[index]).await[&index];
            assert_eq!(
                ready_limits(ready),
                (160, 64, 4096, 1_000, Some(64_001)),
                "realistic={realistic}"
            );
            assert_eq!(ready.max_model_len, 8_192, "realistic={realistic}");
        }
    }

    #[tokio::test]
    async fn a_per_worker_kv_override_changes_only_the_named_ranks_ready_response() {
        let cfg = Config {
            engine: EngineParams {
                block_size: 64,
                kv_capacity_tokens: 131_072,
                ..EngineParams::default()
            },
            worker_kv_tokens: [("zmq:4224".to_string(), 65_536)].into(),
            ..test_config()
        };
        let ready = handshake_ready(cfg, &[4_224, 4_225]).await;
        assert_eq!(
            ready_limits(&ready[&4_224]),
            (256, 64, 8192, 1_024, Some(65_536))
        );
        assert_eq!(
            ready_limits(&ready[&4_225]),
            (256, 64, 8192, 2_048, Some(131_072))
        );
    }

    #[tokio::test]
    async fn a_zero_or_sub_block_kv_pool_matches_the_engines_block_floor() {
        let zero_kv = Config {
            realistic: false,
            engine: EngineParams {
                max_running: 12,
                block_size: 16,
                kv_capacity_tokens: 0,
                ..EngineParams::default()
            },
            ..test_config()
        };
        assert_eq!(
            ready_limits(&handshake_ready(zero_kv, &[4_226]).await[&4_226]),
            (12, 16, 8192, 0, None)
        );
        let sub_block = Config {
            realistic: false,
            engine: EngineParams {
                max_running: 12,
                block_size: 16,
                kv_capacity_tokens: 12,
                ..EngineParams::default()
            },
            ..test_config()
        };
        assert_eq!(
            ready_limits(&handshake_ready(sub_block, &[4_227]).await[&4_227]),
            (12, 16, 8192, 1, Some(12))
        );
    }

    #[tokio::test]
    async fn serve_until_refuses_zero_context_length_or_block_size_before_handshake() {
        let dir = tempfile::tempdir().expect("tempdir");
        let unbound = format!("ipc://{}", dir.path().join("unbound.sock").display());
        let zero_context = Config {
            context_length: 0,
            ..test_config()
        };
        tokio::time::timeout(
            Duration::from_millis(200),
            serve_until(Arc::new(zero_context), unbound.clone(), 4_230, pending()),
        )
        .await
        .expect("zero context_length returns before dialing handshake");

        let zero_block = Config {
            engine: EngineParams {
                block_size: 0,
                kv_capacity_tokens: 65_536,
                ..EngineParams::default()
            },
            ..test_config()
        };
        tokio::time::timeout(
            Duration::from_millis(200),
            serve_until(Arc::new(zero_block), unbound, 4_231, pending()),
        )
        .await
        .expect("zero block_size returns before dialing handshake");
    }

    #[tokio::test]
    async fn serve_until_refuses_overflowing_kv_zmq_ports_before_handshake() {
        let dir = tempfile::tempdir().expect("tempdir");
        let unbound = format!("ipc://{}", dir.path().join("unbound.sock").display());
        for (zmq_count, engine_index) in [(2u16, 0u32), (1, 1), (1, u32::MAX)] {
            let cfg = Config {
                zmq_count,
                kv_events_zmq_base_port: Some(19_100),
                kv_events_zmq_replay_base_port: Some(u16::MAX),
                ..test_config()
            };
            tokio::time::timeout(
                Duration::from_millis(200),
                serve_until(Arc::new(cfg), unbound.clone(), engine_index, pending()),
            )
            .await
            .expect("overflowing KV ZMQ port config returns before dialing handshake");
        }
    }

    #[derive(Clone, Default)]
    struct CapturedRankErrors(Arc<Mutex<Vec<u8>>>);

    impl std::io::Write for CapturedRankErrors {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.0
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .extend_from_slice(buf);
            Ok(buf.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    impl CapturedRankErrors {
        fn text(&self) -> String {
            String::from_utf8_lossy(&self.0.lock().unwrap_or_else(|e| e.into_inner()))
                .trim()
                .to_string()
        }
    }

    fn with_captured_errors<F: Future>(
        fut: F,
    ) -> (impl Future<Output = F::Output>, CapturedRankErrors) {
        use tracing::instrument::WithSubscriber as _;

        // Keep one ERROR-level dispatcher alive for the process so tracing-core does not cache
        // Interest::never() when an unsubscribed parallel test hits a callsite first.
        static KEEP_CALLSITES_ENABLED: OnceLock<tracing::Dispatch> = OnceLock::new();
        KEEP_CALLSITES_ENABLED.get_or_init(|| {
            tracing::Dispatch::new(
                tracing_subscriber::fmt()
                    .with_max_level(tracing::Level::ERROR)
                    .with_writer(std::io::sink)
                    .finish(),
            )
        });

        let captured = CapturedRankErrors::default();
        let writer = captured.clone();
        let dispatch = tracing::Dispatch::new(
            tracing_subscriber::fmt()
                .with_max_level(tracing::Level::ERROR)
                .with_ansi(false)
                .without_time()
                .with_writer(move || writer.clone())
                .finish(),
        );
        tracing::callsite::rebuild_interest_cache();
        (fut.with_subscriber(dispatch), captured)
    }

    async fn handshake_watching_rank<T: std::fmt::Debug, U, E: std::fmt::Debug>(
        rank: &mut tokio::task::JoinHandle<T>,
        errors: &CapturedRankErrors,
        handshake: impl Future<Output = Result<U, E>>,
        label: &str,
    ) -> Result<U, String> {
        handshake_watching_ranks(
            std::slice::from_mut(rank),
            std::slice::from_ref(errors),
            handshake,
            label,
        )
        .await
    }

    async fn handshake_watching_ranks<T: std::fmt::Debug, U, E: std::fmt::Debug>(
        ranks: &mut [tokio::task::JoinHandle<T>],
        errors: &[CapturedRankErrors],
        handshake: impl Future<Output = Result<U, E>>,
        label: &str,
    ) -> Result<U, String> {
        tokio::select! {
            (res, idx, _) = futures::future::select_all(ranks.iter_mut()) => {
                let logged = errors.get(idx).map(CapturedRankErrors::text).unwrap_or_default();
                let detail = if logged.is_empty() {
                    format!("{res:?}")
                } else {
                    format!("{res:?}; rank errors: {logged}")
                };
                Err(format!("{label}: rank {idx} exited before handshake ({detail})"))
            }
            connected = handshake => connected.map_err(|e| format!("{label}: {e:?}")),
        }
    }

    #[tokio::test]
    async fn handshake_watching_rank_fails_immediately_with_rank_error_when_kv_bind_fails() {
        let dir = tempfile::tempdir().expect("tempdir");
        let (hs, input, output) = (
            format!("ipc://{}", dir.path().join("hs.sock").display()),
            format!("ipc://{}", dir.path().join("in.sock").display()),
            format!("ipc://{}", dir.path().join("out.sock").display()),
        );
        let occupied_port = kv_zmq::alloc_non_ephemeral_port(1);
        let _occupied =
            std::net::TcpListener::bind(("127.0.0.1", occupied_port)).expect("occupy kv port");
        let cfg = Config {
            zmq_count: 1,
            kv_events_zmq_base_port: Some(occupied_port),
            kv_events_replay: false,
            ..test_config()
        };
        let (fut, errs) =
            with_captured_errors(serve_until(Arc::new(cfg), hs.clone(), 0, pending()));
        #[expect(
            clippy::disallowed_methods,
            reason = "test awaits the rank task exiting on bind failure"
        )]
        let mut rank = tokio::spawn(fut);
        let err = tokio::time::timeout(
            Duration::from_secs(3),
            handshake_watching_rank(
                &mut rank,
                &errs,
                connect_handshake(&hs, 1, &input, &output, Duration::from_secs(10)),
                "bind collision",
            ),
        )
        .await
        .expect("rank exit must fail immediately without waiting for the 10 s HELLO timeout")
        .err()
        .expect("colliding KV port must fail handshake");
        assert!(err.contains("exited before handshake"), "{err}");
        assert!(
            err.contains("kv-events publisher failed to bind"),
            "missing rank bind error in message: {err}"
        );
        assert!(
            err.contains(&format!("tcp://127.0.0.1:{occupied_port}")),
            "missing bound address in message: {err}"
        );
        assert!(
            err.contains("Address already in use"),
            "missing OS cause in message: {err}"
        );
    }

    #[tokio::test]
    async fn serve_until_refuses_colliding_kv_port_and_multi_group_sglang_before_ready() {
        use engine_servicer::kv_wire::WireBatch;
        use tokio::sync::oneshot;
        use zeromq::{
            prelude::{Socket, SocketRecv, SocketSend},
            DealerSocket, RouterSocket, SubSocket, ZmqMessage,
        };

        use crate::{
            engine::{KvCacheGroup, TimingModel},
            kv_zmq::Wire,
        };

        let dir = tempfile::tempdir().expect("tempdir");
        let handshake = format!("ipc://{}", dir.path().join("hs.sock").display());
        let mut hs_router = RouterSocket::new();
        hs_router.bind(&handshake).await.expect("bind hs router");

        let occupied = std::net::TcpListener::bind("127.0.0.1:0").expect("occupy replay");
        let occupied_port = occupied.local_addr().expect("occupied addr").port();
        let pub_port = kv_zmq::alloc_non_ephemeral_port(1);
        let colliding = Config {
            zmq_count: 1,
            kv_events_zmq_base_port: Some(pub_port),
            kv_events_zmq_replay_base_port: Some(occupied_port),
            ..test_config()
        };
        tokio::time::timeout(
            Duration::from_secs(2),
            serve_until(Arc::new(colliding), handshake.clone(), 0, pending()),
        )
        .await
        .expect("colliding KV port must return before READY");
        std::net::TcpListener::bind(("127.0.0.1", pub_port))
            .expect("PUB port released immediately on replay collision");
        assert!(
            tokio::time::timeout(Duration::from_millis(50), hs_router.recv())
                .await
                .is_err(),
            "colliding KV port must not send HELLO/READY"
        );
        drop(occupied);

        let pub_port = kv_zmq::alloc_non_ephemeral_port(2);
        let replay_port = pub_port + 1;
        let two_group = Config {
            zmq_count: 1,
            kv_events_zmq_base_port: Some(pub_port),
            kv_events_zmq_replay_base_port: Some(replay_port),
            kv_events_wire: Wire::Sglang,
            engine: EngineParams {
                kv_cache_groups: vec![
                    KvCacheGroup::full_attention(),
                    KvCacheGroup {
                        kind: "mamba".to_string(),
                        sliding_window: 0,
                    },
                ],
                ..EngineParams::default()
            },
            ..test_config()
        };
        tokio::time::timeout(
            Duration::from_secs(2),
            serve_until(Arc::new(two_group), handshake.clone(), 0, pending()),
        )
        .await
        .expect("2-group SGLang engine must return before READY");
        assert!(
            tokio::time::timeout(Duration::from_millis(50), hs_router.recv())
                .await
                .is_err(),
            "2-group SGLang engine must not send HELLO/READY"
        );
        drop(hs_router);

        let unbound = format!("ipc://{}", dir.path().join("unbound.sock").display());
        let pre_ready_cfg = Config {
            zmq_count: 1,
            kv_events_zmq_base_port: Some(pub_port),
            kv_events_zmq_replay_base_port: Some(replay_port),
            ..test_config()
        };
        tokio::time::timeout(
            Duration::from_secs(2),
            serve_until(
                Arc::new(pre_ready_cfg.clone()),
                unbound,
                0,
                std::future::ready(()),
            ),
        )
        .await
        .expect("pre-READY shutdown returns immediately");
        std::net::TcpListener::bind(("127.0.0.1", pub_port))
            .expect("PUB port closed synchronously on pre-READY exit");
        std::net::TcpListener::bind(("127.0.0.1", replay_port))
            .expect("ROUTER port closed synchronously on pre-READY exit");

        let pub_base = kv_zmq::alloc_non_ephemeral_port(10);
        let replay_base = pub_base + 5;
        let (expected_pub, expected_replay) = (pub_base + 2, replay_base + 2);
        let rank1_cfg = Config {
            grpc_count: 1,
            zmq_count: 2,
            kv_events_zmq_base_port: Some(pub_base),
            kv_events_zmq_replay_base_port: Some(replay_base),
            kv_events_topic: "kv".to_string(),
            engine: EngineParams {
                timing: TimingModel::Linear {
                    prefill_tps: 1e9,
                    decode_base_ms: 0.0,
                    decode_per_req_ms: 0.0,
                },
                ..EngineParams::default()
            },
            ..test_config()
        };
        let (hs2, input, output) = (
            format!("ipc://{}", dir.path().join("hs2.sock").display()),
            format!("ipc://{}", dir.path().join("in2.sock").display()),
            format!("ipc://{}", dir.path().join("out2.sock").display()),
        );
        let (stop_tx, stop_rx) = oneshot::channel::<()>();
        let (rank_fut, rank_errs) = with_captured_errors(serve_until(
            Arc::new(rank1_cfg),
            hs2.clone(),
            1,
            async move {
                let _ = stop_rx.await;
            },
        ));
        #[expect(
            clippy::disallowed_methods,
            reason = "test stops and joins the worker task"
        )]
        let mut rank = tokio::spawn(rank_fut);
        let transport = handshake_watching_rank(
            &mut rank,
            &rank_errs,
            connect_handshake(&hs2, 1, &input, &output, Duration::from_secs(10)),
            "valid KV config completes handshake",
        )
        .await
        .unwrap_or_else(|e| panic!("{e}"));
        let client = EngineCoreClient::new(transport);
        assert_eq!(client.engines()[0].ready_response.data_parallel_rank, 1);

        // Legacy stride-2 ports for flat slot 2 (pub_base + 4 / pub_base + 5) stay unbound.
        std::net::TcpListener::bind(("127.0.0.1", pub_base + 4))
            .expect("legacy stride-2 PUB port must stay unbound");
        std::net::TcpListener::bind(("127.0.0.1", pub_base + 5))
            .expect("legacy stride-2 replay port must stay unbound");

        let mut dealer = DealerSocket::new();
        dealer
            .connect(&format!("tcp://127.0.0.1:{expected_replay}"))
            .await
            .expect("dealer connects to contiguous replay port");
        let mut req = ZmqMessage::from(Vec::new());
        req.push_back(0u64.to_be_bytes().to_vec().into());
        dealer.send(req.clone()).await.expect("send replay probe");
        let probe = tokio::time::timeout(Duration::from_secs(2), dealer.recv())
            .await
            .expect("replay probe before timeout")
            .expect("replay probe ok");
        assert_eq!(probe.get(2).map(|f| f.as_ref()), Some(&[0xff; 8][..]));

        let mut sub = SubSocket::new();
        sub.subscribe("kv").await.expect("sub subscribes");
        sub.connect(&format!("tcp://127.0.0.1:{expected_pub}"))
            .await
            .expect("sub connects to contiguous PUB port");

        let mut live_batch = None;
        for i in 0..200u32 {
            let base = 50_000 + i * 32;
            let mut stream = client
                .submit(EngineCoreRequest {
                    request_id: format!("r1-{i}"),
                    prompt_token_ids: Some((base..base + 32).collect()),
                    ..Default::default()
                })
                .await
                .expect("submit to rank 1");
            while let Some(item) = stream.next().await {
                if item.expect("output ok").finished() {
                    break;
                }
            }
            if let Ok(Ok(msg)) = tokio::time::timeout(Duration::from_millis(25), sub.recv()).await {
                assert_eq!(msg.len(), 3, "[topic, seq, payload]");
                assert_eq!(msg.get(0).map(|f| f.as_ref()), Some(&b"kv"[..]));
                let wire: WireBatch =
                    rmp_serde::from_slice(msg.get(2).expect("live payload")).expect("decodes");
                live_batch = Some(wire);
                break;
            }
        }
        let live_wire = live_batch.expect("SUB must receive live KV batch on pub_base + 2");
        assert_eq!(live_wire.dp_rank, Some(1));
        assert!(!live_wire.events.is_empty());

        dealer.send(req).await.expect("send replay request");
        let replayed = tokio::time::timeout(Duration::from_secs(2), dealer.recv())
            .await
            .expect("replay batch before timeout")
            .expect("replay batch ok");
        assert_eq!(replayed.len(), 4, "[empty, topic, seq, payload]");
        assert_eq!(replayed.get(1).map(|f| f.as_ref()), Some(&b"kv"[..]));
        assert_eq!(
            replayed.get(2).map(|f| f.as_ref()),
            Some(&0u64.to_be_bytes()[..])
        );
        let replay_wire: WireBatch =
            rmp_serde::from_slice(replayed.get(3).expect("replay payload")).expect("decodes");
        assert_eq!(replay_wire.dp_rank, Some(1));
        assert!(!replay_wire.events.is_empty());
        loop {
            let next = tokio::time::timeout(Duration::from_secs(2), dealer.recv())
                .await
                .expect("replay end before timeout")
                .expect("replay end ok");
            if next.get(2).map(|f| f.as_ref()) == Some(&[0xff; 8][..]) {
                break;
            }
        }

        let _ = stop_tx.send(());
        tokio::time::timeout(Duration::from_secs(5), rank)
            .await
            .expect("rank exits within timeout")
            .expect("rank did not panic");
    }

    #[tokio::test]
    async fn handshake_advertises_non_default_kv_events_config_and_none_by_default() {
        use tokio::sync::oneshot;
        use zeromq::{
            prelude::{Socket, SocketRecv},
            RouterSocket,
        };

        use crate::{engine::KvCacheGroup, kv_zmq::Wire};

        let dir = tempfile::tempdir().expect("tempdir");
        let mut seq = 0u32;
        let mut handshake_kv_on =
            |hs_override: Option<String>,
             cfg: Config,
             engine_index: u32,
             kv: Option<(kv_zmq::KvZmqConfig, kv_zmq::BoundPublisher)>| {
                let id = seq;
                seq += 1;
                let base = dir.path().to_path_buf();
                async move {
                    let (hs, input, output) = (
                        hs_override.unwrap_or_else(|| {
                            format!("ipc://{}", base.join(format!("hs-{id}.sock")).display())
                        }),
                        format!("ipc://{}", base.join(format!("in-{id}.sock")).display()),
                        format!("ipc://{}", base.join(format!("out-{id}.sock")).display()),
                    );
                    let (stop_tx, stop_rx) = oneshot::channel::<()>();
                    let (rank_fut, rank_errs) = with_captured_errors(serve_until_with_kv(
                        Arc::new(cfg),
                        hs.clone(),
                        engine_index,
                        kv,
                        async move {
                            let _ = stop_rx.await;
                        },
                    ));
                    #[expect(
                        clippy::disallowed_methods,
                        reason = "test stops and joins the rank task"
                    )]
                    let mut rank = tokio::spawn(rank_fut);
                    let transport = handshake_watching_rank(
                        &mut rank,
                        &rank_errs,
                        connect_handshake(&hs, 1, &input, &output, Duration::from_secs(10)),
                        "handshake succeeds",
                    )
                    .await
                    .unwrap_or_else(|e| panic!("{e}"));
                    let advertised = transport.engines[0].ready_response.kv_events_config.clone();
                    let _ = stop_tx.send(());
                    tokio::time::timeout(Duration::from_secs(5), rank)
                        .await
                        .expect("rank exits")
                        .expect("rank ok");
                    drop(transport);
                    advertised
                }
            };

        assert!(
            handshake_kv_on(None, test_config(), 0, None)
                .await
                .is_none(),
            "default realistic rank omits kv_events_config"
        );
        let pub_canned = kv_zmq::alloc_non_ephemeral_port(2);
        let canned = Config {
            realistic: false,
            zmq_count: 1,
            kv_events_zmq_base_port: Some(pub_canned),
            ..test_config()
        };
        assert!(
            handshake_kv_on(None, canned, 0, None).await.is_none(),
            "canned rank omits kv_events_config"
        );

        let pub_base = kv_zmq::alloc_non_ephemeral_port(10);
        let replay_base = pub_base + 5;
        let mixed_explicit = Config {
            host: "127.0.0.1".to_string(),
            grpc_count: 1,
            grpc_dp_size: 2,
            zmq_count: 2,
            kv_events_zmq_base_port: Some(pub_base),
            kv_events_zmq_replay_base_port: Some(replay_base),
            kv_events_topic: "custom".to_string(),
            kv_events_buffer_steps: 64,
            ..test_config()
        };
        let hs = handshake_kv_on(None, mixed_explicit.clone(), 0, None)
            .await
            .expect("explicit 127.0.0.1 KV config advertised in handshake");
        assert!(hs.enable_kv_cache_events);
        assert_eq!(hs.publisher, "zmq");
        assert_eq!(hs.endpoint, format!("tcp://127.0.0.1:{}", pub_base + 2));
        assert_eq!(
            hs.replay_endpoint.as_deref(),
            Some(format!("tcp://127.0.0.1:{}", replay_base + 2).as_str())
        );
        assert_eq!(hs.topic, "custom");
        assert_eq!(hs.buffer_steps, 64);

        let mixed_wildcard_v4 = Config {
            host: "0.0.0.0".to_string(),
            ..mixed_explicit.clone()
        };
        let hs_ipc_v4 = handshake_kv_on(None, mixed_wildcard_v4.clone(), 0, None)
            .await
            .expect("IPC handshake rewrites wildcard 0.0.0.0 to 127.0.0.1");
        assert_eq!(
            hs_ipc_v4.endpoint,
            format!("tcp://127.0.0.1:{}", pub_base + 2)
        );
        assert_eq!(
            hs_ipc_v4.replay_endpoint.as_deref(),
            Some(format!("tcp://127.0.0.1:{}", replay_base + 2).as_str())
        );

        let lo_hs = format!("tcp://127.0.0.1:{}", kv_zmq::alloc_non_ephemeral_port(1));
        let (mix_in, mix_out) = (
            format!("ipc://{}", dir.path().join("mix-in.sock").display()),
            format!("ipc://{}", dir.path().join("mix-out.sock").display()),
        );
        let mut mix_stops = Vec::new();
        let mut mix_ranks = Vec::new();
        let mut mix_errs = Vec::new();
        for (rank_idx, cfg) in [
            (0u32, mixed_wildcard_v4.clone()),
            (1u32, mixed_explicit.clone()),
        ] {
            let (stop_tx, stop_rx) = oneshot::channel::<()>();
            mix_stops.push(stop_tx);
            let hs_rank = lo_hs.clone();
            let (rank_fut, rank_errs) =
                with_captured_errors(serve_until(Arc::new(cfg), hs_rank, rank_idx, async move {
                    let _ = stop_rx.await;
                }));
            mix_errs.push(rank_errs);
            #[expect(
                clippy::disallowed_methods,
                reason = "test stops and joins both sibling rank tasks"
            )]
            let task = tokio::spawn(rank_fut);
            mix_ranks.push(task);
        }
        let mix_transport = handshake_watching_ranks(
            &mut mix_ranks,
            &mix_errs,
            connect_handshake(&lo_hs, 2, &mix_in, &mix_out, Duration::from_secs(10)),
            "mixed wildcard + concrete loopback sibling handshake succeeds",
        )
        .await
        .unwrap_or_else(|e| panic!("{e}"));
        let mix_advertised: BTreeMap<u32, (String, Option<String>)> = mix_transport
            .engines
            .iter()
            .map(|e| {
                let kv =
                    e.ready_response.kv_events_config.as_ref().expect(
                        "both mixed loopback sibling ranks report concrete kv_events_config",
                    );
                (
                    e.ready_response.data_parallel_rank,
                    (kv.endpoint.clone(), kv.replay_endpoint.clone()),
                )
            })
            .collect();
        assert_eq!(
            mix_advertised,
            BTreeMap::from([
                (
                    0u32,
                    (
                        format!("tcp://127.0.0.1:{}", pub_base + 2),
                        Some(format!("tcp://127.0.0.1:{}", replay_base + 2)),
                    ),
                ),
                (
                    1u32,
                    (
                        format!("tcp://127.0.0.1:{}", pub_base + 3),
                        Some(format!("tcp://127.0.0.1:{}", replay_base + 3)),
                    ),
                ),
            ])
        );
        for stop_tx in mix_stops {
            let _ = stop_tx.send(());
        }
        for task in mix_ranks {
            tokio::time::timeout(Duration::from_secs(5), task)
                .await
                .expect("mixed sibling rank exits")
                .expect("mixed sibling rank ok");
        }
        drop(mix_transport);

        let non_lo_hs_wildcard = format!("tcp://0.0.0.0:{}", kv_zmq::alloc_non_ephemeral_port(1));
        assert!(
            handshake_kv_on(Some(non_lo_hs_wildcard), mixed_wildcard_v4, 0, None)
                .await
                .is_none(),
            "wildcard TCP handshake omits wildcard 0.0.0.0 kv_events_config"
        );
        let non_lo_hs_concrete = format!("tcp://0.0.0.0:{}", kv_zmq::alloc_non_ephemeral_port(1));
        let hs_non_lo_concrete =
            handshake_kv_on(Some(non_lo_hs_concrete), mixed_explicit.clone(), 0, None)
                .await
                .expect("wildcard TCP handshake still advertises concrete endpoint");
        assert_eq!(
            hs_non_lo_concrete.endpoint,
            format!("tcp://127.0.0.1:{}", pub_base + 2)
        );

        if std::net::TcpListener::bind("[::]:0").is_ok() {
            let mixed_wildcard_v6 = Config {
                host: "::".to_string(),
                ..mixed_explicit
            };
            let hs_ipc_v6 = handshake_kv_on(None, mixed_wildcard_v6, 0, None)
                .await
                .expect("IPC handshake rewrites wildcard :: to [::1]");
            assert_eq!(hs_ipc_v6.endpoint, format!("tcp://[::1]:{}", pub_base + 2));
            assert_eq!(
                hs_ipc_v6.replay_endpoint.as_deref(),
                Some(format!("tcp://[::1]:{}", replay_base + 2).as_str())
            );
        }

        let no_replay_port = kv_zmq::alloc_non_ephemeral_port(1);
        let no_replay = Config {
            zmq_count: 1,
            kv_events_zmq_base_port: Some(no_replay_port),
            kv_events_replay: false,
            kv_events_buffer_steps: 0,
            ..test_config()
        };
        let hs = handshake_kv_on(None, no_replay, 0, None)
            .await
            .expect("no-replay KV config advertised");
        assert_eq!(hs.endpoint, format!("tcp://127.0.0.1:{no_replay_port}"));
        assert_eq!(hs.replay_endpoint, None);
        assert_eq!(hs.buffer_steps, 1);

        let reject_hs = format!("ipc://{}", dir.path().join("reject.sock").display());
        let mut hs_router = RouterSocket::new();
        hs_router.bind(&reject_hs).await.expect("bind router");
        let missing_script = dir.path().join("does-not-exist.jsonl");
        let mut bad_script_cfg = test_config();
        bad_script_cfg.replay.script = Some(missing_script);
        let reject_cases = [
            (
                "context_length=0",
                Config {
                    context_length: 0,
                    ..test_config()
                },
                Wire::Vllm,
            ),
            (
                "block_size=0",
                Config {
                    engine: EngineParams {
                        block_size: 0,
                        ..EngineParams::default()
                    },
                    ..test_config()
                },
                Wire::Vllm,
            ),
            ("missing script", bad_script_cfg, Wire::Vllm),
            (
                "canned",
                Config {
                    realistic: false,
                    ..test_config()
                },
                Wire::Vllm,
            ),
            (
                "prefix_cache=false",
                Config {
                    engine: EngineParams {
                        prefix_cache: false,
                        ..EngineParams::default()
                    },
                    ..test_config()
                },
                Wire::Vllm,
            ),
            (
                "multi-group sglang",
                Config {
                    engine: EngineParams {
                        kv_cache_groups: vec![
                            KvCacheGroup::full_attention(),
                            KvCacheGroup {
                                kind: "mamba".to_string(),
                                sliding_window: 0,
                            },
                        ],
                        ..EngineParams::default()
                    },
                    ..test_config()
                },
                Wire::Sglang,
            ),
            (
                "window-only sglang",
                Config {
                    engine: EngineParams {
                        kv_cache_groups: vec![KvCacheGroup {
                            kind: "sliding_window".to_string(),
                            sliding_window: 64,
                        }],
                        ..EngineParams::default()
                    },
                    ..test_config()
                },
                Wire::Sglang,
            ),
        ];
        for (label, cfg, wire) in reject_cases {
            let pub_port = kv_zmq::alloc_non_ephemeral_port(2);
            let replay_port = pub_port + 1;
            let kv_cfg = kv_zmq::KvZmqConfig {
                port: pub_port,
                replay_port: Some(replay_port),
                wire,
                ..kv_zmq::KvZmqConfig::default()
            };
            let bound = kv_zmq::bind(&kv_cfg).await.expect("pre-bind fixed ports");
            tokio::time::timeout(
                Duration::from_secs(2),
                serve_until_with_kv(
                    Arc::new(cfg),
                    reject_hs.clone(),
                    0,
                    Some((kv_cfg, bound)),
                    pending(),
                ),
            )
            .await
            .unwrap_or_else(|_| panic!("{label}: must reject before handshake"));
            std::net::TcpListener::bind(("127.0.0.1", pub_port))
                .unwrap_or_else(|e| panic!("{label}: PUB port not closed synchronously: {e}"));
            std::net::TcpListener::bind(("127.0.0.1", replay_port))
                .unwrap_or_else(|e| panic!("{label}: ROUTER port not closed synchronously: {e}"));
            assert!(
                tokio::time::timeout(Duration::from_millis(25), hs_router.recv())
                    .await
                    .is_err(),
                "{label}: rejected rank must not send HELLO/READY"
            );
        }
        drop(hs_router);
    }

    #[tokio::test]
    async fn serve_until_with_kv_validates_engine_index_and_prebound_dp_rank() {
        use engine_servicer::kv_wire::WireBatch;
        use tokio::sync::oneshot;
        use zeromq::{
            prelude::{Socket, SocketRecv, SocketSend},
            DealerSocket, RouterSocket, ZmqMessage,
        };

        let dir = tempfile::tempdir().expect("tempdir");
        let reject_hs = format!("ipc://{}", dir.path().join("reject-rank.sock").display());
        let mut hs_router = RouterSocket::new();
        hs_router.bind(&reject_hs).await.expect("bind hs router");

        let auto_pub = kv_zmq::alloc_non_ephemeral_port(2);
        let auto_replay = auto_pub + 1;
        for (label, cfg) in [
            ("auto unconfigured u16 overflow", test_config()),
            (
                "auto kv u16 overflow",
                Config {
                    zmq_count: 1,
                    kv_events_zmq_base_port: Some(auto_pub),
                    kv_events_zmq_replay_base_port: Some(auto_replay),
                    ..test_config()
                },
            ),
        ] {
            tokio::time::timeout(
                Duration::from_secs(2),
                serve_until_with_kv(Arc::new(cfg), reject_hs.clone(), 65_536, None, pending()),
            )
            .await
            .unwrap_or_else(|_| panic!("{label}: must return before handshake"));
            assert!(
                !script::registered().iter().any(|n| n == "zmq:65536"),
                "{label}: must not register"
            );
            assert!(
                tokio::time::timeout(Duration::from_millis(25), hs_router.recv())
                    .await
                    .is_err(),
                "{label}: must not send HELLO/READY"
            );
        }
        std::net::TcpListener::bind(("127.0.0.1", auto_pub))
            .expect("auto PUB stays unbound on engine_index=65_536");
        std::net::TcpListener::bind(("127.0.0.1", auto_replay))
            .expect("auto ROUTER stays unbound on engine_index=65_536");

        for (label, engine_index, dp_rank, unique_name) in [
            ("prebound u16 overflow", 65_536u32, None, true),
            ("mismatched dp_rank 0 on rank 1", 1, Some(0), false),
            ("mismatched dp_rank 1 on rank 0", 0, Some(1), false),
            ("negative dp_rank on rank 0", 0, Some(-1), false),
            ("mismatched dp_rank unregistered", 4_241, Some(0), true),
        ] {
            let pub_port = kv_zmq::alloc_non_ephemeral_port(2);
            let replay_port = pub_port + 1;
            let kv_cfg = kv_zmq::KvZmqConfig {
                port: pub_port,
                replay_port: Some(replay_port),
                dp_rank,
                ..kv_zmq::KvZmqConfig::default()
            };
            let bound = kv_zmq::bind(&kv_cfg).await.expect("pre-bind fixed ports");
            tokio::time::timeout(
                Duration::from_secs(2),
                serve_until_with_kv(
                    Arc::new(test_config()),
                    reject_hs.clone(),
                    engine_index,
                    Some((kv_cfg, bound)),
                    pending(),
                ),
            )
            .await
            .unwrap_or_else(|_| panic!("{label}: must return before handshake"));
            if unique_name {
                assert!(
                    !script::registered().contains(&format!("zmq:{engine_index}")),
                    "{label}: must not register"
                );
            }
            std::net::TcpListener::bind(("127.0.0.1", pub_port))
                .unwrap_or_else(|e| panic!("{label}: PUB port not closed synchronously: {e}"));
            std::net::TcpListener::bind(("127.0.0.1", replay_port))
                .unwrap_or_else(|e| panic!("{label}: ROUTER port not closed synchronously: {e}"));
            assert!(
                tokio::time::timeout(Duration::from_millis(25), hs_router.recv())
                    .await
                    .is_err(),
                "{label}: must not send HELLO/READY"
            );
        }
        drop(hs_router);

        use crate::kv_zmq::Wire;

        let cases = [
            (
                "vllm default on rank 1",
                1u32,
                1u16,
                Wire::Vllm,
                None,
                Some(1i32),
            ),
            (
                "sglang default on rank 0 of 2",
                0,
                2,
                Wire::Sglang,
                None,
                Some(0),
            ),
            (
                "sglang default on lone rank 0",
                0,
                1,
                Wire::Sglang,
                None,
                None,
            ),
            (
                "sglang explicit matching rank 0",
                0,
                1,
                Wire::Sglang,
                Some(0),
                Some(0),
            ),
        ];
        for (case_idx, (label, engine_index, zmq_count, wire_kind, input_dp, expected_dp)) in
            cases.into_iter().enumerate()
        {
            let (hs, input, output) = (
                format!(
                    "ipc://{}",
                    dir.path().join(format!("dp-hs-{case_idx}.sock")).display()
                ),
                format!(
                    "ipc://{}",
                    dir.path().join(format!("dp-in-{case_idx}.sock")).display()
                ),
                format!(
                    "ipc://{}",
                    dir.path().join(format!("dp-out-{case_idx}.sock")).display()
                ),
            );
            let bound = kv_zmq::bind_ephemeral(true).await.expect("ephemeral bind");
            let replay_ep = bound
                .replay_endpoint()
                .expect("replay endpoint")
                .to_string();
            let kv_cfg = kv_zmq::KvZmqConfig {
                dp_rank: input_dp,
                wire: wire_kind,
                ..kv_zmq::KvZmqConfig::default()
            };
            let cfg = Config {
                zmq_count,
                engine: EngineParams {
                    timing: TimingModel::Linear {
                        prefill_tps: 1e9,
                        decode_base_ms: 0.0,
                        decode_per_req_ms: 0.0,
                    },
                    ..EngineParams::default()
                },
                ..test_config()
            };
            let (stop_tx, stop_rx) = oneshot::channel::<()>();
            let (rank_fut, rank_errs) = with_captured_errors(serve_until_with_kv(
                Arc::new(cfg),
                hs.clone(),
                engine_index,
                Some((kv_cfg, bound)),
                async move {
                    let _ = stop_rx.await;
                },
            ));
            #[expect(
                clippy::disallowed_methods,
                reason = "test stops and joins the rank task"
            )]
            let mut rank = tokio::spawn(rank_fut);
            let transport = handshake_watching_rank(
                &mut rank,
                &rank_errs,
                connect_handshake(&hs, 1, &input, &output, Duration::from_secs(10)),
                "handshake",
            )
            .await
            .unwrap_or_else(|e| panic!("{e}"));
            let client = EngineCoreClient::new(transport);
            let mut stream = client
                .submit(EngineCoreRequest {
                    request_id: format!("dp-case-{case_idx}"),
                    prompt_token_ids: Some((100..132).collect()),
                    ..Default::default()
                })
                .await
                .expect("submit");
            while let Some(item) = stream.next().await {
                if item.expect("output ok").finished() {
                    break;
                }
            }
            let mut dealer = DealerSocket::new();
            dealer.connect(&replay_ep).await.expect("dealer connect");
            let (seq_idx, payload_idx, start_seq) = if wire_kind == Wire::Sglang {
                (1usize, 2usize, 1u64)
            } else {
                (2usize, 3usize, 0u64)
            };
            let mut req = ZmqMessage::from(Vec::new());
            req.push_back(start_seq.to_be_bytes().to_vec().into());
            let first = tokio::time::timeout(Duration::from_secs(5), async {
                loop {
                    dealer.send(req.clone()).await.expect("replay req");
                    let reply = dealer.recv().await.expect("replay reply");
                    assert_eq!(reply.len(), payload_idx + 1);
                    if reply.get(seq_idx).map(|f| f.as_ref()) != Some(&[0xff; 8][..]) {
                        break reply;
                    }
                    tokio::task::yield_now().await;
                }
            })
            .await
            .unwrap_or_else(|_| panic!("{label}: replay batch before timeout"));
            let wire: WireBatch =
                rmp_serde::from_slice(first.get(payload_idx).expect("payload")).expect("decodes");
            assert_eq!(wire.dp_rank, expected_dp, "{label}: unexpected dp_rank");
            assert!(!wire.events.is_empty(), "{label}: expected stored events");
            let _ = stop_tx.send(());
            tokio::time::timeout(Duration::from_secs(5), rank)
                .await
                .expect("rank exits")
                .expect("rank ok");
            drop((dealer, client));
        }
    }

    #[tokio::test]
    async fn zmq_rank_exit_synchronously_unbinds_kv_ports_on_drain_and_input_error() {
        use tokio::sync::oneshot;
        use zeromq::{
            prelude::{Socket, SocketRecv, SocketSend},
            DealerSocket, ZmqMessage,
        };

        let dir = tempfile::tempdir().expect("tempdir");
        for (idx, graceful_drain) in [(0u32, true), (1u32, false)] {
            let pub_port = kv_zmq::alloc_non_ephemeral_port(2);
            let replay_port = pub_port + 1;
            let cfg = Config {
                zmq_count: 1,
                kv_events_zmq_base_port: Some(pub_port),
                kv_events_zmq_replay_base_port: Some(replay_port),
                ..test_config()
            };
            let (hs, input, output) = (
                format!(
                    "ipc://{}",
                    dir.path().join(format!("hs-{idx}.sock")).display()
                ),
                format!(
                    "ipc://{}",
                    dir.path().join(format!("in-{idx}.sock")).display()
                ),
                format!(
                    "ipc://{}",
                    dir.path().join(format!("out-{idx}.sock")).display()
                ),
            );
            let (stop_tx, stop_rx) = oneshot::channel::<()>();
            let (rank_fut, rank_errs) = with_captured_errors(async move {
                serve_until(Arc::new(cfg), hs, 0, async move {
                    if graceful_drain {
                        let _ = stop_rx.await;
                    } else {
                        pending::<()>().await;
                    }
                })
                .await;
                (
                    std::net::TcpListener::bind(("127.0.0.1", pub_port)).is_ok(),
                    std::net::TcpListener::bind(("127.0.0.1", replay_port)).is_ok(),
                )
            });
            #[expect(
                clippy::disallowed_methods,
                reason = "test stops and joins the rank task"
            )]
            let mut rank = tokio::spawn(rank_fut);
            let mut transport = handshake_watching_rank(
                &mut rank,
                &rank_errs,
                connect_handshake(
                    &format!(
                        "ipc://{}",
                        dir.path().join(format!("hs-{idx}.sock")).display()
                    ),
                    1,
                    &input,
                    &output,
                    Duration::from_secs(10),
                ),
                "handshake",
            )
            .await
            .unwrap_or_else(|e| panic!("{e}"));

            let mut dealer = DealerSocket::new();
            dealer
                .connect(&format!("tcp://127.0.0.1:{replay_port}"))
                .await
                .expect("dealer connects");
            let mut req = ZmqMessage::from(Vec::new());
            req.push_back(0u64.to_be_bytes().to_vec().into());
            dealer.send(req).await.expect("probe");
            let reply = tokio::time::timeout(Duration::from_secs(2), dealer.recv())
                .await
                .expect("probe reply")
                .expect("probe ok");
            assert_eq!(reply.get(2).map(|f| f.as_ref()), Some(&[0xff; 8][..]));

            if graceful_drain {
                let _ = stop_tx.send(());
            } else {
                send_message(
                    &mut transport.input_send,
                    &transport.engines[0].engine_id,
                    bytes::Bytes::from_static(b"BOGUS"),
                    bytes::Bytes::new(),
                    Vec::new(),
                )
                .await
                .expect("send malformed frame to close input loop");
            }
            let (pub_free, replay_free) = tokio::time::timeout(Duration::from_secs(5), rank)
                .await
                .expect("rank exits promptly")
                .expect("rank task ok");
            assert!(
                pub_free,
                "graceful_drain={graceful_drain}: PUB port must unbind before serve_until returns"
            );
            assert!(
                replay_free,
                "graceful_drain={graceful_drain}: ROUTER port must unbind before serve_until returns"
            );
            drop((dealer, transport));
        }
    }

    #[tokio::test]
    async fn two_mock_zmq_ranks_discover_kv_events_through_vllm_servicer_handshake() {
        use smg_grpc_client::common_proto as common;
        use tokio::sync::oneshot;

        let hs_port = kv_zmq::alloc_non_ephemeral_port(1);
        let handshake = format!("tcp://127.0.0.1:{hs_port}");
        let mut servicer = ServicerConfig::new("127.0.0.1:0", &handshake, &handshake);
        servicer.engine_count = 2;
        let server = VllmServicerServer::start(VllmServicerConfig {
            servicer,
            model: VllmModelInfo {
                model_path: "mock-model".to_string(),
                is_generation: true,
                max_context_length: 8_192,
                vocab_size: 100_000,
                data_parallel_size: 2,
                kv_events_endpoint: String::new(),
                ..Default::default()
            },
            parallel_config: Default::default(),
            media_processor: None,
        })
        .expect("vllm servicer starts");

        let cfg = Arc::new(Config {
            zmq_count: 2,
            engine: EngineParams {
                timing: TimingModel::Linear {
                    prefill_tps: 1e9,
                    decode_base_ms: 0.0,
                    decode_per_req_ms: 0.0,
                },
                ..EngineParams::default()
            },
            ..test_config()
        });

        let mut stop_txs = Vec::new();
        let mut rank_tasks = Vec::new();
        for (rank, bind_host) in [(0u32, "0.0.0.0"), (1, "127.0.0.1")] {
            let kv_cfg = kv_zmq::KvZmqConfig {
                host: bind_host.to_string(),
                topic: format!("kv-r{rank}"),
                dp_rank: Some(rank as i32),
                ..kv_zmq::KvZmqConfig::default()
            };
            let bound = kv_zmq::bind(&kv_cfg)
                .await
                .expect("ephemeral bind for rank");
            let pub_addr = bound
                .endpoint()
                .strip_prefix("tcp://")
                .expect("tcp endpoint")
                .to_string();
            let replay_addr = bound
                .replay_endpoint()
                .expect("replay endpoint")
                .strip_prefix("tcp://")
                .expect("tcp replay endpoint")
                .to_string();
            let (stop_tx, stop_rx) = oneshot::channel::<()>();
            stop_txs.push(stop_tx);
            let cfg_rank = Arc::clone(&cfg);
            let hs_rank = handshake.clone();
            #[expect(
                clippy::disallowed_methods,
                reason = "test stops and joins both rank tasks"
            )]
            let task = tokio::spawn(async move {
                serve_until_with_kv(cfg_rank, hs_rank, rank, Some((kv_cfg, bound)), async move {
                    let _ = stop_rx.await;
                })
                .await;
                (
                    std::net::TcpListener::bind(&pub_addr).is_ok(),
                    std::net::TcpListener::bind(&replay_addr).is_ok(),
                )
            });
            rank_tasks.push(task);
        }

        tokio::time::timeout(Duration::from_secs(10), async {
            while !(server.engine_ready() && server.kv_relay_subscribed()) {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap_or_else(|_| {
            panic!(
                "servicer did not finish handshake and KV discovery (ready={}, subscribed={}, err={:?})",
                server.engine_ready(),
                server.kv_relay_subscribed(),
                server.last_error()
            )
        });

        let channel = Channel::from_shared(format!("http://{}", server.address()))
            .expect("grpc uri")
            .timeout(Duration::from_secs(10))
            .connect()
            .await
            .expect("grpc connect");
        let mut client = VllmEngineClient::new(channel);
        let mut kv_stream = client
            .subscribe_kv_events(common::SubscribeKvEventsRequest {
                start_sequence_number: 0,
                ..Default::default()
            })
            .await
            .expect("subscribe_kv_events succeeds via handshake discovery")
            .into_inner();

        let send_pinned =
            |client: &mut VllmClient, request_id: String, rank: i32, tokens: Vec<u32>| {
                let mut client = client.clone();
                async move {
                    let mut gen_stream = client
                        .generate(vllm::GenerateRequest {
                            request_id,
                            input: Some(vllm::generate_request::Input::Tokenized(
                                vllm::TokenizedInput {
                                    original_text: String::new(),
                                    input_ids: tokens,
                                },
                            )),
                            sampling_params: Some(vllm::SamplingParams {
                                max_tokens: Some(1),
                                ..Default::default()
                            }),
                            stream: true,
                            data_parallel_rank: Some(rank),
                            ..Default::default()
                        })
                        .await
                        .expect("pinned generate")
                        .into_inner();
                    while gen_stream.message().await.expect("chunk").is_some() {}
                }
            };
        let stored_tokens_of = |batch: &common::KvEventBatch| -> Vec<u32> {
            batch
                .events
                .iter()
                .filter_map(|ev| match &ev.data {
                    Some(common::kv_cache_event::Data::Stored(stored)) => Some(&stored.blocks),
                    _ => None,
                })
                .flat_map(|blocks| blocks.iter().flat_map(|b| b.token_ids.iter().copied()))
                .collect()
        };

        let mut warmed = BTreeSet::new();
        for round in 0..50u32 {
            if warmed.len() == 2 {
                break;
            }
            for rank in 0..2i32 {
                if !warmed.contains(&rank) {
                    let base = 50_000u32 + round * 128 + (rank as u32) * 32;
                    send_pinned(
                        &mut client,
                        format!("warm-r{rank}-{round}"),
                        rank,
                        (base..base + 32).collect(),
                    )
                    .await;
                }
            }
            let _ = tokio::time::timeout(Duration::from_millis(100), async {
                while warmed.len() < 2 {
                    let batch = kv_stream
                        .message()
                        .await
                        .expect("kv stream ok during warmup")
                        .expect("kv stream open during warmup");
                    if !stored_tokens_of(&batch).is_empty() {
                        if let Some(rank) = batch.dp_rank {
                            warmed.insert(rank);
                        }
                    }
                }
            })
            .await;
        }
        assert_eq!(
            warmed,
            BTreeSet::from([0, 1]),
            "both ranks must deliver a live warmup store before assertions"
        );

        let expected: BTreeMap<i32, Vec<u32>> = BTreeMap::from([
            (0i32, (30_000u32..30_032).collect()),
            (1i32, (40_000u32..40_032).collect()),
        ]);
        for (&rank, tokens) in &expected {
            send_pinned(&mut client, format!("hs-r{rank}"), rank, tokens.clone()).await;
        }

        let mut seen: BTreeMap<i32, Vec<u32>> = BTreeMap::new();
        tokio::time::timeout(Duration::from_secs(10), async {
            while seen.len() < 2 {
                let batch = kv_stream
                    .message()
                    .await
                    .expect("kv stream ok")
                    .expect("kv stream open");
                let tokens = stored_tokens_of(&batch);
                if tokens.first().is_some_and(|&t| t < 50_000) {
                    if let Some(rank) = batch.dp_rank {
                        seen.insert(rank, tokens);
                    }
                }
            }
        })
        .await
        .expect("both ranks' BlockStored batches must arrive over gRPC SubscribeKvEvents");
        assert_eq!(seen, expected);

        drop(kv_stream);
        for stop_tx in stop_txs {
            let _ = stop_tx.send(());
        }
        for (rank, task) in rank_tasks.into_iter().enumerate() {
            let (pub_free, replay_free) = tokio::time::timeout(Duration::from_secs(5), task)
                .await
                .expect("rank exits cleanly")
                .expect("rank task ok");
            assert!(pub_free, "rank {rank} PUB port released immediately");
            assert!(replay_free, "rank {rank} ROUTER port released immediately");
        }
        tokio::task::spawn_blocking(move || server.stop(Duration::from_secs(5)))
            .await
            .expect("stop task")
            .expect("clean stop");
    }

    #[tokio::test]
    async fn a_vllm_servicer_derives_running_window_block_size_and_per_rank_kv_capacity_from_mock_ranks(
    ) {
        let cfg = Config {
            context_length: 8_192,
            engine: EngineParams {
                max_running: 160,
                block_size: 64,
                kv_capacity_tokens: 131_072,
                ..EngineParams::default()
            },
            worker_kv_tokens: [("zmq:4228".to_string(), 65_536)].into(),
            ..test_config()
        };
        let mut servicer = ServicerRank::start_ranks(
            cfg,
            &[4_228, 4_229],
            VllmModelInfo {
                model_path: "mock-model".to_string(),
                data_parallel_size: 2,
                ..Default::default()
            },
        )
        .await;
        let model = servicer
            .client
            .get_model_info(vllm::GetModelInfoRequest::default())
            .await
            .expect("get_model_info")
            .into_inner();
        assert_eq!(model.max_context_length, 8_192);
        let info = servicer
            .client
            .get_server_info(vllm::GetServerInfoRequest::default())
            .await
            .expect("get_server_info")
            .into_inner();
        assert_eq!((info.max_num_seqs, info.block_size), (160, 64));

        let loads = servicer
            .client
            .get_loads(vllm::GetLoadsRequest::default())
            .await
            .expect("get_loads")
            .into_inner();
        let by_rank: BTreeMap<i32, (i32, i32)> = loads
            .loads
            .iter()
            .map(|r| (r.dp_rank, (r.max_running_requests, r.max_total_num_tokens)))
            .collect();
        assert_eq!(
            by_rank,
            [(4_228, (160, 65_536)), (4_229, (160, 131_072))].into()
        );

        servicer.shutdown().await;
    }

    #[tokio::test]
    async fn two_ranks_share_one_socket_set() {
        let dir = tempfile::tempdir().unwrap();
        let endpoint = |name: &str| format!("ipc://{}", dir.path().join(name).display());
        let (handshake, input, output) = (
            endpoint("hs.sock"),
            endpoint("in.sock"),
            endpoint("out.sock"),
        );

        let cfg = Arc::new(test_config());
        for rank in 0..2 {
            #[expect(
                clippy::disallowed_methods,
                reason = "serve loops until the test drops its handles"
            )]
            let _engine = tokio::spawn(serve(cfg.clone(), handshake.clone(), rank));
        }

        let transport = connect_handshake(&handshake, 2, &input, &output, Duration::from_secs(10))
            .await
            .expect("frontend handshake");
        let client = EngineCoreClient::new(transport);
        assert_eq!(client.engines().len(), 2);

        for rank in 0..2u32 {
            let mut stream = client
                .submit(EngineCoreRequest {
                    request_id: format!("rank-{rank}"),
                    prompt_token_ids: Some(vec![1, 2, 3]),
                    data_parallel_rank: Some(rank),
                    ..Default::default()
                })
                .await
                .expect("submit");

            let mut tokens = Vec::new();
            let mut finished = false;
            while let Some(item) = stream.next().await {
                let output = item.expect("output ok");
                tokens.extend(output.new_token_ids.clone());
                if output.finished() {
                    finished = true;
                    break;
                }
            }
            assert!(finished, "rank {rank} should reach a terminal output");
            assert_eq!(
                tokens.len(),
                4,
                "rank {rank} answers with output_tokens tokens"
            );
        }
    }

    async fn lockstep_pair(
        dir: &tempfile::TempDir,
        start: u32,
        step_ms: u64,
        add_delay_ms: u64,
    ) -> EngineCoreClient {
        let endpoint = |name: &str| format!("ipc://{}", dir.path().join(name).display());
        let (handshake, input, output) = (
            endpoint("hs.sock"),
            endpoint("in.sock"),
            endpoint("out.sock"),
        );
        let cfg = Arc::new(Config {
            zmq_count: 2,
            zmq_start_index: start,
            zmq_step_ms: step_ms,
            zmq_lockstep: true,
            zmq_add_delay_ms: add_delay_ms,
            ..test_config()
        });
        for rank in start..start + 2 {
            #[expect(
                clippy::disallowed_methods,
                reason = "serve loops until the test drops its handles"
            )]
            let _engine = tokio::spawn(serve(cfg.clone(), handshake.clone(), rank));
        }
        let transport = connect_handshake(&handshake, 2, &input, &output, Duration::from_secs(10))
            .await
            .expect("frontend handshake");
        let client = EngineCoreClient::new(transport);
        assert!(
            client
                .engines()
                .iter()
                .all(|engine| engine.ready_response.data_parallel_size == 2),
            "a lockstep group advertises its size"
        );
        client
    }

    async fn prompt(client: &EngineCoreClient, request_id: &str, rank: u32) -> usize {
        let mut stream = client
            .submit(EngineCoreRequest {
                request_id: request_id.to_string(),
                prompt_token_ids: Some(vec![1, 2, 3]),
                data_parallel_rank: Some(rank),
                ..Default::default()
            })
            .await
            .expect("submit");
        tokio::time::timeout(Duration::from_secs(10), async {
            let mut tokens = 0;
            while let Some(item) = stream.next().await {
                let output = item.expect("output ok");
                tokens += output.new_token_ids.len();
                if output.finished() {
                    return tokens;
                }
            }
            panic!("{request_id}: the stream ended without a terminal output");
        })
        .await
        .unwrap_or_else(|_| panic!("{request_id}: no answer in ten seconds, the group hangs"))
    }

    async fn at_rest(name: &str, parks: u64) -> (u64, u64, u64) {
        tokio::time::timeout(Duration::from_secs(10), async {
            loop {
                if let Some(waves) = rank_output_counts(name).map(|counts| counts.waves()) {
                    if waves.0 >= parks && waves.0 == waves.1 {
                        return waves;
                    }
                }
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .unwrap_or_else(|_| {
            let waves = rank_output_counts(name).map(|counts| counts.waves());
            panic!("{name} did not come to rest after {parks} park(s) (parks, wakes, wave) = {waves:?}")
        })
    }

    #[tokio::test]
    async fn a_lockstep_group_wakes_for_a_prompt_and_parks_after_it() {
        let dir = tempfile::tempdir().unwrap();
        let client = lockstep_pair(&dir, 10, 5, 0).await;

        assert_eq!(prompt(&client, "first", 10).await, 4);
        for name in ["zmq:10", "zmq:11"] {
            assert_eq!(
                at_rest(name, 1).await,
                (1, 1, 2),
                "{name} after the first prompt"
            );
        }

        assert_eq!(prompt(&client, "second", 11).await, 4);
        for name in ["zmq:10", "zmq:11"] {
            assert_eq!(
                at_rest(name, 2).await,
                (2, 2, 4),
                "{name} after the second prompt"
            );
        }
    }

    struct SplitLockstepPeer {
        id: EngineId,
        input: zeromq::RouterSendHalf,
        _input_recv: zeromq::RouterRecvHalf,
        output: zeromq::PullSocket,
        layout: VllmLayout,
        task: tokio::task::JoinHandle<()>,
    }

    async fn start_split_lockstep(
        dir: &tempfile::TempDir,
        indices: &[u32],
    ) -> (String, watch::Sender<bool>, Vec<SplitLockstepPeer>) {
        use engine_zmq_client::{
            codec::{decode_msgpack, encode_msgpack},
            protocol::handshake::ReadyMessage,
        };
        use zeromq::{
            prelude::{Socket, SocketRecv, SocketSend},
            PullSocket, RouterSocket, ZmqMessage,
        };

        let ep = |n: &str| format!("ipc://{}", dir.path().join(n).display());
        let hs = ep("hs.sock");
        let mut hs_sock = RouterSocket::new();
        within(hs_sock.bind(&hs), "hs").await.expect("hs");

        let mut bound = Vec::with_capacity(indices.len());
        for (slot, &idx) in indices.iter().enumerate() {
            let mut inp = RouterSocket::new();
            let mut out = PullSocket::new();
            let in_addr = within(inp.bind(&ep(&format!("in{slot}.sock"))), "in")
                .await
                .expect("in")
                .to_string();
            let out_addr = within(out.bind(&ep(&format!("out{slot}.sock"))), "out")
                .await
                .expect("out")
                .to_string();
            bound.push((
                EngineId::from_engine_index(idx),
                inp,
                out,
                in_addr,
                out_addr,
            ));
        }

        let mut cfg = linear_cfg(false, 0.0);
        cfg.zmq_count = u16::try_from(indices.len()).expect("rank count");
        cfg.zmq_start_index = indices[0];
        cfg.zmq_step_ms = 5;
        cfg.zmq_lockstep = true;
        cfg.output_tokens = 2;
        let (stop, tasks) = spawn_ranks(Arc::new(cfg), &hs, indices);

        let mut ready_count = 0;
        while ready_count < indices.len() {
            let msg = within(hs_sock.recv(), "handshake")
                .await
                .expect("hs recv")
                .into_vec();
            let status = decode_msgpack::<ReadyMessage>(&msg[1])
                .expect("status")
                .status;
            match status.as_deref() {
                Some("HELLO") => {
                    let (_, _, _, in_addr, out_addr) = bound
                        .iter()
                        .find(|(id, ..)| msg[0] == id.to_frame())
                        .expect("known rank id");
                    let init = init_message(
                        vec![in_addr.clone()],
                        vec![out_addr.clone()],
                        None,
                        None,
                        None,
                    );
                    let mut reply = ZmqMessage::from(msg[0].clone());
                    reply.push_back(encode_msgpack(&init).expect("init").into());
                    within(hs_sock.send(reply), "INIT").await.expect("init");
                }
                Some("READY") => ready_count += 1,
                other => panic!("unexpected handshake status {other:?}"),
            }
        }

        let mut peers = Vec::with_capacity(indices.len());
        for ((id, mut inp, output, _, _), task) in bound.into_iter().zip(tasks) {
            let reg = within(inp.recv(), "reg").await.expect("reg").into_vec();
            let layout = VllmProtocol::read_layout(
                &decode_msgpack::<EngineCoreReadyResponse>(&reg[1]).expect("ready"),
            );
            let (input, _input_recv) = inp.split();
            peers.push(SplitLockstepPeer {
                id,
                input,
                _input_recv,
                output,
                layout,
                task,
            });
        }
        (hs, stop, peers)
    }

    async fn send_raw_wave(input: &mut zeromq::RouterSendHalf, id: &EngineId, wave: u64) {
        use engine_zmq_client::codec::encode_msgpack;
        let payload = encode_msgpack(&(wave, Option::<u32>::None)).expect("wave");
        send_message(
            input,
            id,
            EngineCoreRequestType::StartDpWave.to_frame(),
            payload.into(),
            Vec::new(),
        )
        .await
        .expect("send wave");
    }

    async fn drain_raw_wave(
        out: &mut zeromq::PullSocket,
        want_req: Option<&str>,
        want_wave: u64,
    ) -> usize {
        use engine_zmq_client::protocol::vllm::output::decode_engine_core_outputs;
        use zeromq::prelude::SocketRecv;
        let mut tokens = 0usize;
        let mut finished = want_req.is_none();
        within(
            async {
                loop {
                    let frames = out.recv().await.expect("recv").into_vec();
                    match decode_engine_core_outputs(&frames).expect("decode") {
                        EngineCoreOutputs::RequestBatch(batch) => {
                            if want_req.is_none() {
                                assert!(
                                    batch.outputs.is_empty(),
                                    "idle rank emitted unexpected outputs before WaveComplete({want_wave}): {:?}",
                                    batch.outputs
                                );
                            }
                            for o in batch.outputs {
                                if want_req.is_some_and(|req| o.request_id.as_str() == req) {
                                    tokens += o.new_token_ids.len();
                                    if o.finish_reason == Some(EngineCoreFinishReason::Length) {
                                        finished = true;
                                    }
                                }
                            }
                        }
                        EngineCoreOutputs::DpControl(ctrl)
                            if ctrl.control == DpControlMessage::WaveComplete(want_wave) =>
                        {
                            assert!(
                                finished,
                                "{want_req:?} did not finish before WaveComplete({want_wave})"
                            );
                            return tokens;
                        }
                        _ => {}
                    }
                }
            },
            &format!("{want_req:?}: rank did not serve and park wave {want_wave}"),
        )
        .await
    }

    #[tokio::test]
    async fn a_dead_lockstep_rank_leaves_its_group_so_its_sibling_serves_and_parks() {
        let dir = tempfile::tempdir().expect("tempdir");
        let (_hs, stop, mut peers) = start_split_lockstep(&dir, &[4_603, 4_604]).await;
        let mut r1 = peers.pop().expect("rank 1");
        let mut r0 = peers.pop().expect("rank 0");

        send_raw_add(&mut r0.input, &r0.id, &r0.layout, "w0-r0", &[1, 2, 3], 2).await;
        send_raw_add(&mut r1.input, &r1.id, &r1.layout, "w0-r1", &[1, 2, 3], 2).await;
        send_raw_wave(&mut r0.input, &r0.id, 0).await;
        send_raw_wave(&mut r1.input, &r1.id, 0).await;
        let (t0, t1) = tokio::join!(
            drain_raw_wave(&mut r0.output, Some("w0-r0"), 0),
            drain_raw_wave(&mut r1.output, Some("w0-r1"), 0),
        );
        assert_eq!((t0, t1), (2, 2));

        assert!(send_engine_dead("zmq:4603"));
        assert_dead_frame_then_quiet(&mut r0.output, &r0.layout, r0.task, "lockstep-rank0").await;

        send_raw_add(&mut r1.input, &r1.id, &r1.layout, "w1-r1", &[4, 5, 6], 2).await;
        send_raw_wave(&mut r1.input, &r1.id, 1).await;
        assert_eq!(drain_raw_wave(&mut r1.output, Some("w1-r1"), 1).await, 2);

        let _ = stop.send(true);
        within(r1.task, "rank 1 clean stop")
            .await
            .expect("join rank 1");
    }

    #[tokio::test]
    async fn a_lockstep_rank_dying_in_the_barrier_unblocks_and_does_not_complete_the_round_early() {
        use zeromq::prelude::SocketRecv;

        let dir = tempfile::tempdir().expect("tempdir");
        let (hs, stop, mut peers) = start_split_lockstep(&dir, &[4_610, 4_611, 4_612]).await;
        let mut r2 = peers.pop().expect("rank C");
        let mut r1 = peers.pop().expect("rank B");
        let mut r0 = peers.pop().expect("rank A");

        let sync_state = || {
            let group = lockstep_groups()
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .get(&hs)
                .cloned()?;
            let state = group.state.lock().unwrap_or_else(PoisonError::into_inner);
            Some((state.members, state.arrived, state.with_work, state.round))
        };

        // Wake A and B into wave 0 while holding C back (no StartDpWave sent to C).
        send_raw_add(&mut r0.input, &r0.id, &r0.layout, "a-req", &[1, 2, 3], 200).await;
        send_raw_add(&mut r1.input, &r1.id, &r1.layout, "b-req", &[4, 5, 6], 2).await;
        send_raw_wave(&mut r0.input, &r0.id, 0).await;
        send_raw_wave(&mut r1.input, &r1.id, 0).await;
        within(
            async {
                while sync_state() != Some((3, 2, 2, 0)) {
                    tokio::time::sleep(Duration::from_millis(5)).await;
                }
            },
            "ranks A and B waiting in lockstep barrier for C",
        )
        .await;

        assert!(send_engine_dead("zmq:4610"));
        assert_dead_frame_then_quiet(&mut r0.output, &r0.layout, r0.task, "barrier-rankA").await;

        assert_eq!(
            sync_state(),
            Some((2, 1, 1, 0)),
            "A's death rolled back its arrival without completing round 0 early"
        );
        assert!(
            tokio::time::timeout(Duration::from_millis(150), r1.output.recv())
                .await
                .is_err(),
            "rank B must not emit a step before rank C arrives"
        );

        send_raw_wave(&mut r2.input, &r2.id, 0).await;
        let (t1, t2) = tokio::join!(
            drain_raw_wave(&mut r1.output, Some("b-req"), 0),
            drain_raw_wave(&mut r2.output, None, 0),
        );
        assert_eq!((t1, t2), (2, 0));

        let _ = stop.send(true);
        within(r1.task, "rank B stop").await.expect("join rank B");
        within(r2.task, "rank C stop").await.expect("join rank C");
    }

    #[tokio::test]
    async fn a_pre_armed_lockstep_rank_dying_before_its_sibling_handshakes_does_not_strand_the_sibling(
    ) {
        use engine_zmq_client::{
            codec::{decode_msgpack, encode_msgpack},
            protocol::handshake::ReadyMessage,
        };
        use zeromq::{
            prelude::{Socket, SocketRecv, SocketSend},
            PullSocket, RouterSocket, ZmqMessage,
        };

        let dir = tempfile::tempdir().expect("tempdir");
        let ep = |n: &str| format!("ipc://{}", dir.path().join(n).display());
        let hs = ep("hs.sock");
        let mut hs_sock = RouterSocket::new();
        within(hs_sock.bind(&hs), "hs").await.expect("hs");

        let mut in0 = RouterSocket::new();
        let mut out0 = PullSocket::new();
        let mut in1 = RouterSocket::new();
        let mut out1 = PullSocket::new();
        let in0_addr = within(in0.bind(&ep("in0.sock")), "in0")
            .await
            .expect("in0")
            .to_string();
        let out0_addr = within(out0.bind(&ep("out0.sock")), "out0")
            .await
            .expect("out0")
            .to_string();
        let in1_addr = within(in1.bind(&ep("in1.sock")), "in1")
            .await
            .expect("in1")
            .to_string();
        let out1_addr = within(out1.bind(&ep("out1.sock")), "out1")
            .await
            .expect("out1")
            .to_string();

        let mut cfg = linear_cfg(false, 0.0);
        cfg.zmq_count = 2;
        cfg.zmq_start_index = 4_613;
        cfg.zmq_step_ms = 5;
        cfg.zmq_lockstep = true;
        cfg.output_tokens = 2;
        let (stop, mut tasks) = spawn_ranks(Arc::new(cfg), &hs, &[4_613, 4_614]);
        let task1 = tasks.pop().expect("rank B task");
        let task0 = tasks.pop().expect("rank A task");
        let id0 = EngineId::from_engine_index(4_613);
        let id1 = EngineId::from_engine_index(4_614);

        // Wait for both ranks of the launch cohort to send HELLO before answering only A.
        let mut hellos = 0;
        while hellos < 2 {
            let msg = within(hs_sock.recv(), "HELLO")
                .await
                .expect("hello")
                .into_vec();
            let status = decode_msgpack::<ReadyMessage>(&msg[1])
                .expect("status")
                .status;
            assert_eq!(status.as_deref(), Some("HELLO"));
            hellos += 1;
        }
        assert!(send_engine_dead("zmq:4613"));

        let send_init = |id: &EngineId, i_addr: String, o_addr: String| {
            let init = init_message(vec![i_addr], vec![o_addr], None, None, None);
            let mut reply = ZmqMessage::from(id.to_frame());
            reply.push_back(encode_msgpack(&init).expect("init").into());
            reply
        };
        within(hs_sock.send(send_init(&id0, in0_addr, out0_addr)), "INIT A")
            .await
            .expect("init A");
        let ready0 = within(hs_sock.recv(), "READY A")
            .await
            .expect("ready A")
            .into_vec();
        assert_eq!(ready0[0], id0.to_frame());
        let reg0 = within(in0.recv(), "reg A").await.expect("reg A").into_vec();
        let layout0 = VllmProtocol::read_layout(
            &decode_msgpack::<EngineCoreReadyResponse>(&reg0[1]).expect("r0"),
        );
        assert_dead_frame_then_quiet(&mut out0, &layout0, task0, "pre-armed-lockstep-A").await;

        // Now complete sibling B's handshake after A has already sent the sentinel and exited.
        within(hs_sock.send(send_init(&id1, in1_addr, out1_addr)), "INIT B")
            .await
            .expect("init B");
        let ready1 = within(hs_sock.recv(), "READY B")
            .await
            .expect("ready B")
            .into_vec();
        assert_eq!(ready1[0], id1.to_frame());
        let reg1 = within(in1.recv(), "reg B").await.expect("reg B").into_vec();
        let layout1 = VllmProtocol::read_layout(
            &decode_msgpack::<EngineCoreReadyResponse>(&reg1[1]).expect("r1"),
        );
        let (mut in1_send, _in1_recv) = in1.split();

        send_raw_add(&mut in1_send, &id1, &layout1, "late-b", &[1, 2, 3], 2).await;
        send_raw_wave(&mut in1_send, &id1, 0).await;
        assert_eq!(drain_raw_wave(&mut out1, Some("late-b"), 0).await, 2);

        let _ = stop.send(true);
        within(task1, "rank B clean stop")
            .await
            .expect("join rank B");
    }

    #[tokio::test]
    async fn a_lockstep_cohort_continues_when_one_rank_fails_to_bind() {
        use engine_zmq_client::{
            codec::{decode_msgpack, encode_msgpack},
            protocol::handshake::ReadyMessage,
        };
        use zeromq::{
            prelude::{Socket, SocketRecv, SocketSend},
            PullSocket, RouterSocket, ZmqMessage,
        };

        let dir = tempfile::tempdir().expect("tempdir");
        let ep = |n: &str| format!("ipc://{}", dir.path().join(n).display());
        let hs = ep("hs.sock");
        let mut hs_sock = RouterSocket::new();
        within(hs_sock.bind(&hs), "hs").await.expect("hs");
        let mut in0 = RouterSocket::new();
        let mut out0 = PullSocket::new();
        let in0_addr = within(in0.bind(&ep("in.sock")), "in0")
            .await
            .expect("in0")
            .to_string();
        let out0_addr = within(out0.bind(&ep("out.sock")), "out0")
            .await
            .expect("out0")
            .to_string();

        // Allocate 4 consecutive ports for ranks 4640 (ports, ports+1) and 4641 (ports+2, ports+3),
        // then occupy rank 4641's replay port so its KV bind fails while rank 4640 succeeds.
        let ports = kv_zmq::alloc_non_ephemeral_port(4);
        let _occupied =
            std::net::TcpListener::bind(("127.0.0.1", ports + 3)).expect("occupy rank 1 replay");

        let mut cfg = linear_cfg(false, 0.0);
        cfg.zmq_count = 2;
        cfg.zmq_start_index = 4_640;
        cfg.zmq_step_ms = 5;
        cfg.zmq_lockstep = true;
        cfg.output_tokens = 2;
        cfg.engine.prefix_cache = true;
        cfg.kv_events_zmq_base_port = Some(ports - 4_640 * 2);

        let (stop, mut tasks) = spawn_ranks(Arc::new(cfg), &hs, &[4_640, 4_641]);
        let task1 = tasks.pop().expect("colliding rank task");
        let task0 = tasks.pop().expect("surviving rank task");

        within(task1, "colliding rank exits on bind failure")
            .await
            .expect("colliding rank join");

        let id0 = EngineId::from_engine_index(4_640);
        let hello_frames = within(hs_sock.recv(), "survivor HELLO")
            .await
            .expect("hello")
            .into_vec();
        assert_eq!(hello_frames[0], id0.to_frame());
        let hello = decode_msgpack::<ReadyMessage>(&hello_frames[1]).expect("decode hello");
        assert_eq!(hello.status.as_deref(), Some("HELLO"));
        assert_eq!(
            hello.engine_count,
            Some(2),
            "surviving rank still declares --zmq-count in HELLO"
        );

        let init = init_message(vec![in0_addr], vec![out0_addr], None, None, None);
        let mut reply = ZmqMessage::from(id0.to_frame());
        reply.push_back(encode_msgpack(&init).expect("init").into());
        within(hs_sock.send(reply), "INIT").await.expect("init");
        let ready_frames = within(hs_sock.recv(), "survivor READY")
            .await
            .expect("ready")
            .into_vec();
        assert_eq!(ready_frames[0], id0.to_frame());
        let reg0 = within(in0.recv(), "reg0").await.expect("reg0").into_vec();
        let ready_resp = decode_msgpack::<EngineCoreReadyResponse>(&reg0[1]).expect("ready resp");
        assert_eq!(ready_resp.data_parallel_size, 2);
        let layout0 = VllmProtocol::read_layout(&ready_resp);
        let (mut in0_send, _in0_recv) = in0.split();

        send_raw_add(&mut in0_send, &id0, &layout0, "solo", &[1, 2, 3], 2).await;
        send_raw_wave(&mut in0_send, &id0, 0).await;
        assert_eq!(drain_raw_wave(&mut out0, Some("solo"), 0).await, 2);

        let _ = stop.send(true);
        within(task0, "surviving rank clean stop")
            .await
            .expect("surviving rank join");
    }

    #[tokio::test]
    async fn a_lockstep_rank_exiting_before_its_sibling_is_polled_does_not_strand_the_sibling() {
        use engine_zmq_client::{
            codec::{decode_msgpack, encode_msgpack},
            protocol::handshake::ReadyMessage,
        };
        use zeromq::{
            prelude::{Socket, SocketRecv, SocketSend},
            PullSocket, RouterSocket, ZmqMessage,
        };

        // Case 1: rank 0 fails to bind and runs to completion before rank 1 is polled once.
        let dir = tempfile::tempdir().expect("tempdir");
        let ep = |n: &str| format!("ipc://{}", dir.path().join(n).display());
        let hs = ep("hs-bind.sock");
        let mut hs_sock = RouterSocket::new();
        within(hs_sock.bind(&hs), "hs").await.expect("hs");
        let mut in1 = RouterSocket::new();
        let mut out1 = PullSocket::new();
        let in1_addr = within(in1.bind(&ep("in1.sock")), "in1")
            .await
            .expect("in1")
            .to_string();
        let out1_addr = within(out1.bind(&ep("out1.sock")), "out1")
            .await
            .expect("out1")
            .to_string();

        let ports = kv_zmq::alloc_non_ephemeral_port(4);
        let _occupied =
            std::net::TcpListener::bind(("127.0.0.1", ports + 1)).expect("occupy rank 0 replay");
        let mut cfg = linear_cfg(false, 0.0);
        cfg.zmq_count = 2;
        cfg.zmq_start_index = 4_660;
        cfg.zmq_step_ms = 5;
        cfg.zmq_lockstep = true;
        cfg.output_tokens = 2;
        cfg.engine.prefix_cache = true;
        cfg.kv_events_zmq_base_port = Some(ports - 4_660 * 2);
        let cfg = Arc::new(cfg);

        let (stop, stop_rx) = watch::channel(false);
        let make_stop = || {
            let mut rx = stop_rx.clone();
            async move {
                let _ = rx.wait_for(|done| *done).await;
            }
        };
        let rank0 = serve_until(Arc::clone(&cfg), hs.clone(), 4_660, make_stop());
        let rank1 = serve_until(Arc::clone(&cfg), hs.clone(), 4_661, make_stop());

        within(rank0, "rank 0 fails bind before rank 1 is polled").await;

        #[expect(clippy::disallowed_methods, reason = "joined before test returns")]
        let task1 = tokio::spawn(rank1);
        let id1 = EngineId::from_engine_index(4_661);
        let hello_frames = within(hs_sock.recv(), "rank 1 HELLO")
            .await
            .expect("hello")
            .into_vec();
        assert_eq!(hello_frames[0], id1.to_frame());
        let hello = decode_msgpack::<ReadyMessage>(&hello_frames[1]).expect("decode hello");
        assert_eq!(hello.engine_count, Some(2));
        let init = init_message(vec![in1_addr], vec![out1_addr], None, None, None);
        let mut reply = ZmqMessage::from(id1.to_frame());
        reply.push_back(encode_msgpack(&init).expect("init").into());
        within(hs_sock.send(reply), "INIT 1").await.expect("init");
        let _ = within(hs_sock.recv(), "READY 1").await.expect("ready");
        let reg1 = within(in1.recv(), "reg 1").await.expect("reg").into_vec();
        let layout1 = VllmProtocol::read_layout(
            &decode_msgpack::<EngineCoreReadyResponse>(&reg1[1]).expect("ready resp"),
        );
        let (mut in1_send, _in1_recv) = in1.split();

        send_raw_add(&mut in1_send, &id1, &layout1, "solo", &[1, 2, 3], 2).await;
        send_raw_wave(&mut in1_send, &id1, 0).await;
        assert_eq!(drain_raw_wave(&mut out1, Some("solo"), 0).await, 2);

        let _ = stop.send(true);
        within(task1, "rank 1 clean stop").await.expect("join 1");

        // Case 2: rank A dies via pre-armed engine-dead and exits before rank B is polled once.
        let hs_d = ep("hs-dead.sock");
        let mut hs_d_sock = RouterSocket::new();
        within(hs_d_sock.bind(&hs_d), "hs-d").await.expect("hs-d");
        let mut in_a = RouterSocket::new();
        let mut out_a = PullSocket::new();
        let mut in_b = RouterSocket::new();
        let mut out_b = PullSocket::new();
        let in_a_addr = within(in_a.bind(&ep("in-a.sock")), "in-a")
            .await
            .expect("in-a")
            .to_string();
        let out_a_addr = within(out_a.bind(&ep("out-a.sock")), "out-a")
            .await
            .expect("out-a")
            .to_string();
        let in_b_addr = within(in_b.bind(&ep("in-b.sock")), "in-b")
            .await
            .expect("in-b")
            .to_string();
        let out_b_addr = within(out_b.bind(&ep("out-b.sock")), "out-b")
            .await
            .expect("out-b")
            .to_string();

        let mut cfg_d = linear_cfg(false, 0.0);
        cfg_d.zmq_count = 2;
        cfg_d.zmq_start_index = 4_666;
        cfg_d.zmq_step_ms = 5;
        cfg_d.zmq_lockstep = true;
        cfg_d.output_tokens = 2;
        let cfg_d = Arc::new(cfg_d);
        let (stop_d, stop_d_rx) = watch::channel(false);
        let make_stop_d = || {
            let mut rx = stop_d_rx.clone();
            async move {
                let _ = rx.wait_for(|done| *done).await;
            }
        };
        let rank_a = serve_until(Arc::clone(&cfg_d), hs_d.clone(), 4_666, make_stop_d());
        let rank_b = serve_until(Arc::clone(&cfg_d), hs_d.clone(), 4_667, make_stop_d());

        #[expect(clippy::disallowed_methods, reason = "joined before rank B is polled")]
        let task_a = tokio::spawn(rank_a);
        let id_a = EngineId::from_engine_index(4_666);
        let h_a = within(hs_d_sock.recv(), "HELLO A")
            .await
            .expect("hello A")
            .into_vec();
        assert_eq!(h_a[0], id_a.to_frame());
        assert!(send_engine_dead("zmq:4666"));
        let mut rep_a = ZmqMessage::from(id_a.to_frame());
        rep_a.push_back(
            encode_msgpack(&init_message(
                vec![in_a_addr],
                vec![out_a_addr],
                None,
                None,
                None,
            ))
            .expect("init A")
            .into(),
        );
        within(hs_d_sock.send(rep_a), "INIT A")
            .await
            .expect("init A");
        let _ = within(hs_d_sock.recv(), "READY A").await.expect("ready A");
        let reg_a = within(in_a.recv(), "reg A")
            .await
            .expect("reg A")
            .into_vec();
        let layout_a = VllmProtocol::read_layout(
            &decode_msgpack::<EngineCoreReadyResponse>(&reg_a[1]).expect("rA"),
        );
        assert_dead_frame_then_quiet(&mut out_a, &layout_a, task_a, "pre-poll-dead-A").await;

        #[expect(clippy::disallowed_methods, reason = "joined before test returns")]
        let task_b = tokio::spawn(rank_b);
        let id_b = EngineId::from_engine_index(4_667);
        let h_b = within(hs_d_sock.recv(), "HELLO B")
            .await
            .expect("hello B")
            .into_vec();
        assert_eq!(h_b[0], id_b.to_frame());
        let mut rep_b = ZmqMessage::from(id_b.to_frame());
        rep_b.push_back(
            encode_msgpack(&init_message(
                vec![in_b_addr],
                vec![out_b_addr],
                None,
                None,
                None,
            ))
            .expect("init B")
            .into(),
        );
        within(hs_d_sock.send(rep_b), "INIT B")
            .await
            .expect("init B");
        let _ = within(hs_d_sock.recv(), "READY B").await.expect("ready B");
        let reg_b = within(in_b.recv(), "reg B")
            .await
            .expect("reg B")
            .into_vec();
        let layout_b = VllmProtocol::read_layout(
            &decode_msgpack::<EngineCoreReadyResponse>(&reg_b[1]).expect("rB"),
        );
        let (mut in_b_send, _in_b_recv) = in_b.split();

        send_raw_add(
            &mut in_b_send,
            &id_b,
            &layout_b,
            "after-dead",
            &[4, 5, 6],
            2,
        )
        .await;
        send_raw_wave(&mut in_b_send, &id_b, 0).await;
        assert_eq!(drain_raw_wave(&mut out_b, Some("after-dead"), 0).await, 2);

        let _ = stop_d.send(true);
        within(task_b, "rank B clean stop").await.expect("join B");
    }

    #[test]
    fn a_lockstep_future_dropped_before_its_first_poll_releases_its_seat() {
        let address = "ipc://lockstep-drop-before-poll".to_string();
        let mut cfg = linear_cfg(false, 0.0);
        cfg.zmq_count = 2;
        cfg.zmq_start_index = 4_668;
        cfg.zmq_step_ms = 5;
        cfg.zmq_lockstep = true;
        let cfg = Arc::new(cfg);

        let fut0 = serve(Arc::clone(&cfg), address.clone(), 4_668);
        let fut1 = serve_until(Arc::clone(&cfg), address.clone(), 4_669, pending());
        let first_group = lockstep_groups()
            .lock()
            .unwrap()
            .get(&address)
            .cloned()
            .expect("seats reserved synchronously at call time");
        {
            let s = first_group.state.lock().unwrap();
            assert_eq!((s.joined, s.members), (2, 2));
        }

        drop(fut0);
        {
            let s = first_group.state.lock().unwrap();
            assert_eq!(
                (s.joined, s.members),
                (2, 1),
                "dropping an unpolled future releases its seat"
            );
        }

        drop(fut1);
        assert!(
            !lockstep_groups().lock().unwrap().contains_key(&address),
            "dropping the last unpolled future forgets the group"
        );

        let next0 = serve_until(Arc::clone(&cfg), address.clone(), 4_668, pending());
        let next1 = serve_until(Arc::clone(&cfg), address.clone(), 4_669, pending());
        let next_group = lockstep_groups()
            .lock()
            .unwrap()
            .get(&address)
            .cloned()
            .expect("next cohort reserves a fresh group");
        assert!(
            !Arc::ptr_eq(&first_group, &next_group),
            "next cohort at the same address gets a group of its own"
        );
        {
            let s = next_group.state.lock().unwrap();
            assert_eq!((s.joined, s.members), (2, 2));
        }
        drop((next0, next1));
        assert!(!lockstep_groups().lock().unwrap().contains_key(&address));
    }

    #[tokio::test]
    async fn a_cohort_reserves_every_lockstep_seat_before_spawning_any_rank() {
        use engine_zmq_client::{
            codec::{decode_msgpack, encode_msgpack},
            protocol::{handshake::ReadyMessage, vllm::output::decode_engine_core_outputs},
        };
        use zeromq::{
            prelude::{Socket, SocketRecv, SocketSend},
            PullSocket, RouterSocket, ZmqMessage,
        };

        let order_hs = "ipc://lockstep-cohort-order-check".to_string();
        let mut order_cfg = linear_cfg(false, 0.0);
        order_cfg.zmq_count = 2;
        order_cfg.zmq_start_index = 4_662;
        order_cfg.zmq_step_ms = 5;
        order_cfg.zmq_lockstep = true;
        let order_cfg = Arc::new(order_cfg);
        let ranks = cohort_until(&order_cfg, &order_hs, pending);
        assert_eq!(ranks.len(), 2);
        assert!(
            !lockstep_groups().lock().unwrap().contains_key(&order_hs),
            "cohort_until keeps its lockstep group private instead of registering it"
        );
        let separate = serve_until(Arc::clone(&order_cfg), order_hs.clone(), 4_662, pending());
        {
            let group = lockstep_groups()
                .lock()
                .unwrap()
                .get(&order_hs)
                .cloned()
                .expect("serve_until at the same address gets a group of its own");
            let state = group.state.lock().unwrap();
            assert_eq!((state.joined, state.members), (1, 2));
        }
        drop(separate);
        assert!(!lockstep_groups().lock().unwrap().contains_key(&order_hs));
        drop(ranks);

        let empty_hs = "ipc://lockstep-cohort-empty-check".to_string();
        let mut empty_cfg = linear_cfg(false, 0.0);
        empty_cfg.zmq_count = 0;
        empty_cfg.zmq_lockstep = true;
        assert!(cohort_until(&Arc::new(empty_cfg), &empty_hs, pending).is_empty());
        assert!(!lockstep_groups().lock().unwrap().contains_key(&empty_hs));

        // Non-lockstep cohort: HELLO must not declare a lockstep group size.
        let dir = tempfile::tempdir().expect("tempdir");
        let ep = |n: &str| format!("ipc://{}", dir.path().join(n).display());
        let non_ls_hs = ep("hs-non-lockstep.sock");
        let mut non_ls_sock = RouterSocket::new();
        within(non_ls_sock.bind(&non_ls_hs), "non-ls hs")
            .await
            .expect("non-ls hs");
        let mut non_ls_cfg = linear_cfg(false, 0.0);
        non_ls_cfg.zmq_count = 2;
        non_ls_cfg.zmq_start_index = 4_673;
        non_ls_cfg.zmq_lockstep = false;
        let (nl_stop, nl_stop_rx) = watch::channel(false);
        let mut nl_workers = JoinSet::new();
        for rank in cohort_until(&Arc::new(non_ls_cfg), &non_ls_hs, || {
            let mut rx = nl_stop_rx.clone();
            async move {
                let _ = rx.wait_for(|done| *done).await;
            }
        }) {
            nl_workers.spawn(rank);
        }
        let nl_hello_frames = within(non_ls_sock.recv(), "non-ls HELLO")
            .await
            .expect("non-ls hello")
            .into_vec();
        let nl_hello = decode_msgpack::<ReadyMessage>(&nl_hello_frames[1]).expect("non-ls decode");
        assert_eq!(nl_hello.status.as_deref(), Some("HELLO"));
        assert_eq!(
            nl_hello.engine_count, None,
            "non-lockstep cohort must not declare a lockstep group size in HELLO"
        );
        let _ = nl_stop.send(true);
        while let Some(res) = within(nl_workers.join_next(), "drain non-ls").await {
            res.expect("non-ls clean stop");
        }

        // An unpolled private cohort future holds its seat: its running sibling cannot advance
        // wave 0 until the held future is dropped, and dropping it does not lock LOCKSTEP_GROUPS.
        let held_hs = ep("hs-cohort-held.sock");
        let mut held_hs_sock = RouterSocket::new();
        within(held_hs_sock.bind(&held_hs), "held hs")
            .await
            .expect("held hs");
        let mut held_in = RouterSocket::new();
        let mut held_out = PullSocket::new();
        let held_in_addr = within(held_in.bind(&ep("in-held.sock")), "held in")
            .await
            .expect("held in")
            .to_string();
        let held_out_addr = within(held_out.bind(&ep("out-held.sock")), "held out")
            .await
            .expect("held out")
            .to_string();
        let mut held_cfg = linear_cfg(false, 0.0);
        held_cfg.zmq_count = 2;
        held_cfg.zmq_start_index = 4_677;
        held_cfg.zmq_step_ms = 5;
        held_cfg.zmq_lockstep = true;
        let (held_stop, held_stop_rx) = watch::channel(false);
        let mut held_ranks = cohort_until(&Arc::new(held_cfg), &held_hs, || {
            let mut rx = held_stop_rx.clone();
            async move {
                let _ = rx.wait_for(|done| *done).await;
            }
        });
        let unpolled = held_ranks.pop().expect("held unpolled rank");
        let running = held_ranks.pop().expect("held running rank");
        let mut held_workers = JoinSet::new();
        held_workers.spawn(running);

        let held_id = EngineId::from_engine_index(4_677);
        let held_hello_frames = within(held_hs_sock.recv(), "held HELLO")
            .await
            .expect("held hello")
            .into_vec();
        assert_eq!(held_hello_frames[0], held_id.to_frame());
        let held_hello = decode_msgpack::<ReadyMessage>(&held_hello_frames[1]).expect("hello");
        assert_eq!(held_hello.engine_count, Some(2));
        let mut held_reply = ZmqMessage::from(held_id.to_frame());
        held_reply.push_back(
            encode_msgpack(&init_message(
                vec![held_in_addr],
                vec![held_out_addr],
                None,
                None,
                None,
            ))
            .expect("held init")
            .into(),
        );
        within(held_hs_sock.send(held_reply), "held INIT")
            .await
            .expect("held init");
        let _ = within(held_hs_sock.recv(), "held READY")
            .await
            .expect("held ready");
        let _ = within(held_in.recv(), "held reg").await.expect("held reg");
        let (mut held_in_send, _held_in_recv) = held_in.split();
        send_raw_wave(&mut held_in_send, &held_id, 0).await;
        within(
            async {
                while !rank_output_counts("zmq:4677").is_some_and(|c| c.waves().1 >= 1) {
                    tokio::time::sleep(Duration::from_millis(2)).await;
                }
            },
            "held rank wakes on wave 0",
        )
        .await;
        if let Ok(other) = tokio::time::timeout(Duration::from_millis(120), held_out.recv()).await {
            panic!(
                "running sibling must stay blocked at sync while the unpolled cohort future holds a seat, got {other:?}"
            );
        }
        {
            use std::sync::mpsc as sync_mpsc;
            let guard = lockstep_groups()
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            let (done_tx, done_rx) = sync_mpsc::channel();
            let dropper = std::thread::spawn(move || {
                drop(unpolled);
                let _ = done_tx.send(());
            });
            let dropped = done_rx.recv_timeout(Duration::from_secs(1));
            drop(guard);
            dropper.join().expect("dropper thread");
            assert!(
                dropped.is_ok(),
                "dropping a private cohort rank must not lock LOCKSTEP_GROUPS"
            );
        }
        let held_frames = within(held_out.recv(), "held WaveComplete(0)")
            .await
            .expect("held wave recv")
            .into_vec();
        match decode_engine_core_outputs(&held_frames).expect("held decode") {
            EngineCoreOutputs::DpControl(ctrl) => {
                assert_eq!(ctrl.control, DpControlMessage::WaveComplete(0));
            }
            other => panic!("expected WaveComplete(0), got {other:?}"),
        }
        let _ = held_stop.send(true);
        while let Some(res) = within(held_workers.join_next(), "drain held").await {
            res.expect("held clean stop");
        }

        // End-to-end check of cohort_until (used by main.rs): rank 4664 hits a synchronous
        // IP-literal bootstrap bind collision on its very first poll while rank 4665 survives.
        let hs = ep("hs-cohort.sock");
        let mut hs_sock = RouterSocket::new();
        within(hs_sock.bind(&hs), "hs").await.expect("hs");
        let mut in1 = RouterSocket::new();
        let mut out1 = PullSocket::new();
        let in1_addr = within(in1.bind(&ep("in-c1.sock")), "in1")
            .await
            .expect("in1")
            .to_string();
        let out1_addr = within(out1.bind(&ep("out-c1.sock")), "out1")
            .await
            .expect("out1")
            .to_string();

        let ports = kv_zmq::alloc_non_ephemeral_port(2);
        let _occupied =
            std::net::TcpListener::bind(("127.0.0.1", ports)).expect("occupy rank 0 bootstrap");
        let mut pf_cfg = linear_cfg(false, 0.0);
        pf_cfg.host = "127.0.0.1".to_string();
        pf_cfg.role = Some(Role::Prefill);
        pf_cfg.bootstrap_base_port = Some(ports - 4_664);
        pf_cfg.zmq_count = 2;
        pf_cfg.zmq_start_index = 4_664;
        pf_cfg.zmq_step_ms = 5;
        pf_cfg.zmq_lockstep = true;
        let pf_cfg = Arc::new(pf_cfg);

        let (stop, stop_rx) = watch::channel(false);
        let mut workers = JoinSet::new();
        for rank in cohort_until(&pf_cfg, &hs, || {
            let mut rx = stop_rx.clone();
            async move {
                let _ = rx.wait_for(|done| *done).await;
            }
        }) {
            workers.spawn(rank);
        }
        within(workers.join_next(), "colliding rank exits on first poll")
            .await
            .expect("some task exited")
            .expect("clean exit");

        let id1 = EngineId::from_engine_index(4_665);
        let hello_frames = within(hs_sock.recv(), "survivor HELLO")
            .await
            .expect("hello")
            .into_vec();
        assert_eq!(hello_frames[0], id1.to_frame());
        let hello = decode_msgpack::<ReadyMessage>(&hello_frames[1]).expect("hello");
        assert_eq!(hello.engine_count, Some(2));
        let mut reply = ZmqMessage::from(id1.to_frame());
        reply.push_back(
            encode_msgpack(&init_message(
                vec![in1_addr],
                vec![out1_addr],
                None,
                None,
                None,
            ))
            .expect("init")
            .into(),
        );
        within(hs_sock.send(reply), "INIT").await.expect("init");
        let _ = within(hs_sock.recv(), "READY").await.expect("ready");
        let reg1 = within(in1.recv(), "reg1").await.expect("reg1").into_vec();
        let layout1 = VllmProtocol::read_layout(
            &decode_msgpack::<EngineCoreReadyResponse>(&reg1[1]).expect("ready"),
        );
        let (mut in1_send, _in1_recv) = in1.split();

        send_raw_add(&mut in1_send, &id1, &layout1, "solo-pf", &[1, 2, 3], 1).await;
        send_raw_wave(&mut in1_send, &id1, 0).await;
        within(
            async {
                let mut stopped = false;
                loop {
                    let frames = out1.recv().await.expect("recv").into_vec();
                    match decode_engine_core_outputs(&frames).expect("decode") {
                        EngineCoreOutputs::RequestBatch(batch) => {
                            if batch.outputs.iter().any(|o| {
                                o.request_id.as_str() == "solo-pf"
                                    && o.finish_reason == Some(EngineCoreFinishReason::Stop)
                            }) {
                                stopped = true;
                            }
                        }
                        EngineCoreOutputs::DpControl(ctrl)
                            if ctrl.control == DpControlMessage::WaveComplete(0) =>
                        {
                            assert!(stopped, "solo-pf did not finish before WaveComplete(0)");
                            return;
                        }
                        _ => {}
                    }
                }
            },
            "surviving prefill rank serves and parks wave 0",
        )
        .await;

        let _ = stop.send(true);
        while let Some(res) = within(workers.join_next(), "drain cohort").await {
            res.expect("clean stop");
        }
    }

    #[tokio::test]
    async fn a_stray_unpolled_future_does_not_split_a_cohort_across_two_barriers() {
        use engine_zmq_client::{
            codec::{decode_msgpack, encode_msgpack},
            protocol::handshake::ReadyMessage,
        };
        use zeromq::{
            prelude::{Socket, SocketRecv, SocketSend},
            PullSocket, RouterSocket, ZmqMessage,
        };

        let dir = tempfile::tempdir().expect("tempdir");
        let ep = |n: &str| format!("ipc://{}", dir.path().join(n).display());
        let hs = ep("hs-stray.sock");
        let mut hs_sock = RouterSocket::new();
        within(hs_sock.bind(&hs), "hs").await.expect("hs");

        let mut in0 = RouterSocket::new();
        let mut out0 = PullSocket::new();
        let mut in1 = RouterSocket::new();
        let mut out1 = PullSocket::new();
        let in0_addr = within(in0.bind(&ep("in-s0.sock")), "in0")
            .await
            .expect("in0")
            .to_string();
        let out0_addr = within(out0.bind(&ep("out-s0.sock")), "out0")
            .await
            .expect("out0")
            .to_string();
        let in1_addr = within(in1.bind(&ep("in-s1.sock")), "in1")
            .await
            .expect("in1")
            .to_string();
        let out1_addr = within(out1.bind(&ep("out-s1.sock")), "out1")
            .await
            .expect("out1")
            .to_string();

        let mut cfg = linear_cfg(false, 0.0);
        cfg.zmq_count = 2;
        cfg.zmq_start_index = 4_671;
        cfg.zmq_step_ms = 5;
        cfg.zmq_lockstep = true;
        cfg.output_tokens = 2;
        let cfg = Arc::new(cfg);

        // Hold an earlier stray unpolled future at the same address while building the cohort,
        // then drop the stray future before running the cohort.
        let stray = serve(Arc::clone(&cfg), hs.clone(), 4_670);
        let (stop, stop_rx) = watch::channel(false);
        let mut workers = JoinSet::new();
        for rank in cohort_until(&cfg, &hs, || {
            let mut rx = stop_rx.clone();
            async move {
                let _ = rx.wait_for(|done| *done).await;
            }
        }) {
            workers.spawn(rank);
        }
        drop(stray);

        let id0 = EngineId::from_engine_index(4_671);
        let id1 = EngineId::from_engine_index(4_672);
        let mut ready_count = 0;
        while ready_count < 2 {
            let msg = within(hs_sock.recv(), "handshake")
                .await
                .expect("hs recv")
                .into_vec();
            let status = decode_msgpack::<ReadyMessage>(&msg[1])
                .expect("status")
                .status;
            match status.as_deref() {
                Some("HELLO") => {
                    let (i_addr, o_addr) = if msg[0] == id0.to_frame() {
                        (in0_addr.clone(), out0_addr.clone())
                    } else {
                        assert_eq!(msg[0], id1.to_frame());
                        (in1_addr.clone(), out1_addr.clone())
                    };
                    let init = init_message(vec![i_addr], vec![o_addr], None, None, None);
                    let mut reply = ZmqMessage::from(msg[0].clone());
                    reply.push_back(encode_msgpack(&init).expect("init").into());
                    within(hs_sock.send(reply), "INIT").await.expect("init");
                }
                Some("READY") => ready_count += 1,
                other => panic!("unexpected handshake status {other:?}"),
            }
        }
        let reg0 = within(in0.recv(), "reg0").await.expect("reg0").into_vec();
        let reg1 = within(in1.recv(), "reg1").await.expect("reg1").into_vec();
        let layout0 = VllmProtocol::read_layout(
            &decode_msgpack::<EngineCoreReadyResponse>(&reg0[1]).expect("r0"),
        );
        let layout1 = VllmProtocol::read_layout(
            &decode_msgpack::<EngineCoreReadyResponse>(&reg1[1]).expect("r1"),
        );
        let (mut in0_send, _in0_recv) = in0.split();
        let (mut in1_send, _in1_recv) = in1.split();

        send_raw_add(&mut in0_send, &id0, &layout0, "c0", &[1, 2, 3], 2).await;
        send_raw_add(&mut in1_send, &id1, &layout1, "c1", &[4, 5, 6], 2).await;
        send_raw_wave(&mut in0_send, &id0, 0).await;
        send_raw_wave(&mut in1_send, &id1, 0).await;
        let (t0, t1) = tokio::join!(
            drain_raw_wave(&mut out0, Some("c0"), 0),
            drain_raw_wave(&mut out1, Some("c1"), 0),
        );
        assert_eq!((t0, t1), (2, 2));

        let _ = stop.send(true);
        while let Some(res) = within(workers.join_next(), "drain cohort").await {
            res.expect("clean stop");
        }
    }

    #[tokio::test]
    async fn a_temporary_cohort_does_not_evict_an_open_serve_group() {
        use engine_zmq_client::{
            codec::{decode_msgpack, encode_msgpack},
            protocol::handshake::ReadyMessage,
        };
        use zeromq::{
            prelude::{Socket, SocketRecv, SocketSend},
            PullSocket, RouterSocket, ZmqMessage,
        };

        let dir = tempfile::tempdir().expect("tempdir");
        let ep = |n: &str| format!("ipc://{}", dir.path().join(n).display());
        let hs = ep("hs-temp-cohort.sock");
        let mut hs_sock = RouterSocket::new();
        within(hs_sock.bind(&hs), "hs").await.expect("hs");

        let mut in0 = RouterSocket::new();
        let mut out0 = PullSocket::new();
        let mut in1 = RouterSocket::new();
        let mut out1 = PullSocket::new();
        let in0_addr = within(in0.bind(&ep("in-tc0.sock")), "in0")
            .await
            .expect("in0")
            .to_string();
        let out0_addr = within(out0.bind(&ep("out-tc0.sock")), "out0")
            .await
            .expect("out0")
            .to_string();
        let in1_addr = within(in1.bind(&ep("in-tc1.sock")), "in1")
            .await
            .expect("in1")
            .to_string();
        let out1_addr = within(out1.bind(&ep("out-tc1.sock")), "out1")
            .await
            .expect("out1")
            .to_string();

        let mut cfg = linear_cfg(false, 0.0);
        cfg.zmq_count = 2;
        cfg.zmq_start_index = 4_675;
        cfg.zmq_step_ms = 5;
        cfg.zmq_lockstep = true;
        cfg.output_tokens = 2;
        let cfg = Arc::new(cfg);

        let (stop, stop_rx) = watch::channel(false);
        let make_stop = || {
            let mut rx = stop_rx.clone();
            async move {
                let _ = rx.wait_for(|done| *done).await;
            }
        };
        let rank0 = serve_until(Arc::clone(&cfg), hs.clone(), 4_675, make_stop());
        let temp_cohort = cohort_until(&cfg, &hs, pending);
        drop(temp_cohort);
        let rank1 = serve_until(Arc::clone(&cfg), hs.clone(), 4_676, make_stop());

        let mut workers = JoinSet::new();
        workers.spawn(rank0);
        workers.spawn(rank1);

        let id0 = EngineId::from_engine_index(4_675);
        let id1 = EngineId::from_engine_index(4_676);
        let mut ready_count = 0;
        while ready_count < 2 {
            let msg = within(hs_sock.recv(), "handshake")
                .await
                .expect("hs recv")
                .into_vec();
            let status = decode_msgpack::<ReadyMessage>(&msg[1])
                .expect("status")
                .status;
            match status.as_deref() {
                Some("HELLO") => {
                    let (i_addr, o_addr) = if msg[0] == id0.to_frame() {
                        (in0_addr.clone(), out0_addr.clone())
                    } else {
                        assert_eq!(msg[0], id1.to_frame());
                        (in1_addr.clone(), out1_addr.clone())
                    };
                    let init = init_message(vec![i_addr], vec![o_addr], None, None, None);
                    let mut reply = ZmqMessage::from(msg[0].clone());
                    reply.push_back(encode_msgpack(&init).expect("init").into());
                    within(hs_sock.send(reply), "INIT").await.expect("init");
                }
                Some("READY") => ready_count += 1,
                other => panic!("unexpected handshake status {other:?}"),
            }
        }
        let reg0 = within(in0.recv(), "reg0").await.expect("reg0").into_vec();
        let reg1 = within(in1.recv(), "reg1").await.expect("reg1").into_vec();
        let layout0 = VllmProtocol::read_layout(
            &decode_msgpack::<EngineCoreReadyResponse>(&reg0[1]).expect("r0"),
        );
        let layout1 = VllmProtocol::read_layout(
            &decode_msgpack::<EngineCoreReadyResponse>(&reg1[1]).expect("r1"),
        );
        let (mut in0_send, _in0_recv) = in0.split();
        let (mut in1_send, _in1_recv) = in1.split();

        send_raw_add(&mut in0_send, &id0, &layout0, "tc0", &[1, 2, 3], 2).await;
        send_raw_add(&mut in1_send, &id1, &layout1, "tc1", &[4, 5, 6], 2).await;
        send_raw_wave(&mut in0_send, &id0, 0).await;
        send_raw_wave(&mut in1_send, &id1, 0).await;
        let (t0, t1) = tokio::join!(
            drain_raw_wave(&mut out0, Some("tc0"), 0),
            drain_raw_wave(&mut out1, Some("tc1"), 0),
        );
        assert_eq!((t0, t1), (2, 2));

        let _ = stop.send(true);
        while let Some(res) = within(workers.join_next(), "drain ranks").await {
            res.expect("clean stop");
        }
    }

    #[tokio::test]
    async fn a_cohort_with_overflowing_start_index_does_not_panic_or_serve_any_rank() {
        use zeromq::{
            prelude::{Socket, SocketRecv},
            RouterSocket,
        };

        let dir = tempfile::tempdir().expect("tempdir");
        let hs = format!("ipc://{}", dir.path().join("hs-overflow.sock").display());
        let mut hs_sock = RouterSocket::new();
        within(hs_sock.bind(&hs), "hs").await.expect("hs");

        let mut cfg = linear_cfg(false, 0.0);
        cfg.zmq_start_index = u32::MAX;
        cfg.zmq_count = 2;
        cfg.zmq_step_ms = 5;
        cfg.zmq_lockstep = true;
        let cfg = Arc::new(cfg);

        let ranks = cohort_until(&cfg, &hs, pending);
        assert_eq!(ranks.len(), 2);
        for rank in ranks {
            within(rank, "overflowing rank exits at once").await;
        }
        assert!(
            !lockstep_groups().lock().unwrap().contains_key(&hs),
            "rejected overflowing cohort must leave no lockstep group in the registry"
        );
        assert!(
            tokio::time::timeout(Duration::from_millis(100), hs_sock.recv())
                .await
                .is_err(),
            "overflowing ranks must not dial or serve"
        );
    }

    #[tokio::test]
    async fn stepped_lockstep_group_completes_waves_without_finished_requests() {
        let dir = tempfile::tempdir().expect("tempdir");
        let ep = |name: &str| format!("ipc://{}", dir.path().join(name).display());
        let start = 4_425u32;
        let cfg = Arc::new(Config {
            zmq_count: 3,
            zmq_start_index: start,
            zmq_step_ms: 10,
            zmq_lockstep: true,
            ..linear_cfg(false, 0.0)
        });
        let (stop, tasks) = spawn_ranks(cfg, &ep("hs.sock"), &[start, start + 1, start + 2]);
        let transport = connect_handshake(
            &ep("hs.sock"),
            3,
            &ep("in.sock"),
            &ep("out.sock"),
            Duration::from_secs(10),
        )
        .await
        .expect("frontend handshake");
        let client = EngineCoreClient::new(transport);
        let wait_parks = |name: String, min: u64| async move {
            within(
                async {
                    loop {
                        if let Some(p) = rank_output_counts(&name)
                            .map(|c| c.waves().0)
                            .filter(|&p| p >= min)
                        {
                            return p;
                        }
                        tokio::time::sleep(Duration::from_millis(5)).await;
                    }
                },
                &name,
            )
            .await
        };

        let run_one = |id: &'static str, rank: u32, max_tokens: u32| {
            let client = &client;
            async move {
                let req = EngineCoreRequest {
                    request_id: id.into(),
                    prompt_token_ids: Some((1..=max_tokens + 2).collect()),
                    sampling_params: Some(EngineCoreSamplingParams {
                        max_tokens,
                        ..Default::default()
                    }),
                    data_parallel_rank: Some(rank),
                    ..Default::default()
                };
                let mut stream = within(client.submit(req), id).await.expect("submit");
                within(
                    async {
                        let mut tokens = 0usize;
                        while let Some(item) = stream.next().await {
                            let out = item.expect("output ok");
                            tokens += out.new_token_ids.len();
                            if out.finished() {
                                return tokens;
                            }
                        }
                        panic!("{id}: ended without terminal");
                    },
                    id,
                )
                .await
            }
        };

        let sync_wave = || async {
            for i in start..start + 3 {
                within(
                    client.call_utility(
                        &EngineId::from_engine_index(i),
                        "reset_prefix_cache",
                        Vec::new(),
                        Duration::from_secs(5),
                    ),
                    "utility barrier",
                )
                .await
                .expect("utility reply arrives after WaveComplete");
            }
        };

        assert_eq!(run_one("wave1-a", start, 2).await, 2);
        for i in start..start + 3 {
            assert_eq!(at_rest(&format!("zmq:{i}"), 1).await, (1, 1, 2));
        }
        sync_wave().await;
        assert_eq!(run_one("wave2-b", start + 1, 3).await, 3);
        for i in start..start + 3 {
            assert_eq!(at_rest(&format!("zmq:{i}"), 2).await, (2, 2, 4));
        }
        sync_wave().await;
        let (t1, t2) = tokio::join!(
            run_one("wave3-a", start, 5),
            run_one("wave3-b", start + 2, 6)
        );
        assert_eq!((t1, t2), (5, 6));
        let mut p3 = Vec::new();
        for i in start..start + 3 {
            let name = format!("zmq:{i}");
            p3.push((name.clone(), wait_parks(name, 3).await));
        }
        assert_eq!(run_one("wave4-c", start + 2, 7).await, 7);
        for (name, after_3) in p3 {
            wait_parks(name, after_3 + 1).await;
        }
        let _ = stop.send(true);
        tasks.iter().for_each(tokio::task::JoinHandle::abort);
    }

    #[tokio::test]
    async fn stepped_and_lockstep_ranks_deliver_faults_and_park_cleanly() {
        let ids: Vec<u32> = (1..=16).collect();
        let mut step_cfg = linear_cfg(false, 0.0);
        step_cfg.zmq_step_ms = 20;
        let (mut step_rank, step_engine) = start_rank(step_cfg, 4_512, None).await;

        arm_fault(&step_engine, 503, 0, None, false, 1);
        let st = run_req(&mut step_rank, "step-status", &ids, 4).await;
        assert_eq!(st.len(), 1);
        assert_error_terminal(&st[0], "step-status", true, "stepped status");

        arm_fault(&step_engine, 0, 0, Some(2), true, 1);
        let sc = run_req(&mut step_rank, "step-cut", &ids, 20).await;
        assert_eq!(sc.len(), 3, "stepped cut: 2 token steps + 1 terminal step");
        assert_error_terminal(&sc[2], "step-cut", false, "stepped cut");
        assert_eq!(step_engine.fault_status().cut_total, 1);
        wait_engine_idle(&step_engine).await;

        let dir = tempfile::tempdir().expect("tempdir");
        let start = 4_513u32;
        let client = lockstep_pair(&dir, start, 15, 0).await;
        let eng0 = within(find_rank_engine(&format!("zmq:{start}")), "ls eng0").await;
        let run_ls = |id: &'static str, max_tokens: u32| {
            let client = &client;
            async move {
                let req = EngineCoreRequest {
                    request_id: id.into(),
                    prompt_token_ids: Some(vec![1, 2, 3, 4]),
                    sampling_params: Some(EngineCoreSamplingParams {
                        max_tokens,
                        ..Default::default()
                    }),
                    data_parallel_rank: Some(start),
                    ..Default::default()
                };
                let mut s = within(client.submit(req), id).await.expect("submit");
                within(drain_outputs(&mut s), id).await
            }
        };

        let sync_wave = || async {
            for idx in [start, start + 1] {
                within(
                    client.call_utility(
                        &EngineId::from_engine_index(idx),
                        "reset_prefix_cache",
                        Vec::new(),
                        Duration::from_secs(5),
                    ),
                    "utility barrier",
                )
                .await
                .expect("utility reply after WaveComplete");
            }
        };

        arm_fault(&eng0, 503, 0, None, false, 1);
        let ls_st = run_ls("ls-status", 4).await;
        assert_eq!(
            (
                ls_st.len(),
                ls_st[0].new_token_ids.len(),
                ls_st[0].finish_reason
            ),
            (1, 0, Some(EngineCoreFinishReason::Error))
        );
        for idx in [start, start + 1] {
            assert_eq!(at_rest(&format!("zmq:{idx}"), 1).await, (1, 1, 2));
        }
        sync_wave().await;
        assert_eq!((eng0.fault_status().failed_total, eng0.in_flight()), (1, 0));

        arm_fault(&eng0, 0, 45, Some(2), true, 1);
        let ls_cut = run_ls("ls-cut", 20).await;
        assert_eq!(
            (
                ls_cut.len(),
                ls_cut[2].new_token_ids.len(),
                ls_cut[2].finish_reason
            ),
            (3, 0, Some(EngineCoreFinishReason::Error))
        );
        for idx in [start, start + 1] {
            assert_eq!(at_rest(&format!("zmq:{idx}"), 2).await, (2, 2, 4));
        }
        sync_wave().await;
        let f = eng0.fault_status();
        assert_eq!((f.cut_total, f.stalled_total), (1, 1));
        wait_engine_idle(&eng0).await;

        assert_eq!(prompt(&client, "ls-ok", start).await, 4);
        for idx in [start, start + 1] {
            assert_eq!(at_rest(&format!("zmq:{idx}"), 3).await, (3, 3, 6));
        }
    }

    #[tokio::test]
    async fn a_prompt_whose_add_lands_after_the_park_is_served_through_the_rewake() {
        let dir = tempfile::tempdir().unwrap();
        let client = lockstep_pair(&dir, 20, 200, 350).await;

        assert_eq!(prompt(&client, "late", 20).await, 4);
        for name in ["zmq:20", "zmq:21"] {
            let (parks, wakes, _) = at_rest(name, 2).await;
            assert!(
                wakes >= 2,
                "{name} accepted {wakes} wave start(s) for {parks} park(s): never woken again"
            );
        }
    }

    #[test]
    fn a_wave_start_wakes_every_rank_but_the_excluded_one() {
        assert!(wave_start_is_for(3, None));
        assert!(wave_start_is_for(3, Some(4)));
        assert!(!wave_start_is_for(3, Some(3)));
    }

    #[tokio::test]
    async fn a_sync_runs_on_any_work_parks_an_idle_group_and_lets_a_leaver_go() {
        let group = LockstepGroup::new(2);
        assert_eq!(
            tokio::join!(group.sync(true), group.sync(false)),
            (Step::Run, Step::Run)
        );
        assert_eq!(
            tokio::join!(group.sync(false), group.sync(false)),
            (Step::Park, Step::Park)
        );

        let alone = {
            let group = group.clone();
            #[expect(
                clippy::disallowed_methods,
                reason = "the task ends with the sync the test releases"
            )]
            tokio::spawn(async move { group.sync(true).await })
        };
        tokio::time::sleep(Duration::from_millis(20)).await;
        assert!(
            !alone.is_finished(),
            "a sync completed without every member"
        );

        group.leave();
        let outcome = tokio::time::timeout(Duration::from_secs(1), alone)
            .await
            .expect("the leaver releases the sync")
            .expect("the sync task ends");
        assert_eq!(outcome, Step::Run);
    }

    #[tokio::test]
    async fn a_rank_set_started_after_the_last_one_ended_gets_a_group_of_its_own() {
        let address = "lockstep-registry-two-waves";
        let first = lockstep_group(address, 2);
        assert!(
            Arc::ptr_eq(&first, &lockstep_group(address, 2)),
            "one group per address"
        );
        let membership = |group: &Arc<LockstepGroup>| Membership {
            group: group.clone(),
            handshake_address: Some(address.to_string()),
        };
        drop((membership(&first), membership(&first)));
        assert!(
            !lockstep_groups().lock().unwrap().contains_key(address),
            "a drained group stays in the registry"
        );

        let second = lockstep_group(address, 2);
        assert!(
            !Arc::ptr_eq(&first, &second),
            "the new set inherited the drained group"
        );
        let alone = {
            let group = second.clone();
            #[expect(
                clippy::disallowed_methods,
                reason = "the task ends with the sync the test releases"
            )]
            tokio::spawn(async move { group.sync(false).await })
        };
        tokio::time::sleep(Duration::from_millis(20)).await;
        assert!(
            !alone.is_finished(),
            "a sync completed without every member of the new set"
        );
        assert_eq!(lockstep_group(address, 2).sync(false).await, Step::Park);
        let outcome = tokio::time::timeout(Duration::from_secs(1), alone)
            .await
            .expect("the second rank releases the sync")
            .expect("the sync task ends");
        assert_eq!(outcome, Step::Park);
    }

    #[test]
    fn an_abandoned_lockstep_group_leaves_the_registry_when_its_only_member_exits() {
        let address = "lockstep-registry-abandoned-cohort";
        let only = lockstep_group(address, 2);
        drop(Membership {
            group: only,
            handshake_address: Some(address.to_string()),
        });
        assert!(
            !lockstep_groups().lock().unwrap().contains_key(address),
            "an abandoned group must not stay in the registry after its last actual member leaves"
        );
    }

    #[tokio::test]
    async fn a_rank_joining_while_the_last_set_ends_gets_a_group_of_its_own() {
        let address = "lockstep-registry-overlapping-waves";
        let old = lockstep_group(address, 3);
        assert!(
            Arc::ptr_eq(&old, &lockstep_group(address, 3)),
            "two real joins share the three-seat group"
        );
        let membership = |group: &Arc<LockstepGroup>| Membership {
            group: group.clone(),
            handshake_address: Some(address.to_string()),
        };
        let (first_rank, second_rank) = (membership(&old), membership(&old));
        drop(first_rank);
        assert!(
            lockstep_groups()
                .lock()
                .unwrap()
                .get(address)
                .is_some_and(|current| Arc::ptr_eq(current, &old)),
            "ending group stays registered while its second member still holds a seat"
        );
        let new = lockstep_group(address, 3);
        assert!(
            !Arc::ptr_eq(&old, &new),
            "a rank joined a group that is ending"
        );
        drop(second_rank);
        let current = lockstep_groups().lock().unwrap().get(address).cloned();
        assert!(
            current.is_some_and(|current| Arc::ptr_eq(&current, &new)),
            "the ending group's last leave took the new group out of the registry"
        );
    }

    #[tokio::test]
    async fn a_set_whose_joins_straddle_the_last_sets_first_leave_shares_one_group() {
        let address = "lockstep-registry-straddling-waves";
        let old = lockstep_group(address, 2);
        assert!(
            Arc::ptr_eq(&old, &lockstep_group(address, 2)),
            "one group per set"
        );
        let membership = |group: &Arc<LockstepGroup>| Membership {
            group: group.clone(),
            handshake_address: Some(address.to_string()),
        };
        let (first_rank, second_rank) = (membership(&old), membership(&old));
        let new_first = lockstep_group(address, 2);
        assert!(!Arc::ptr_eq(&old, &new_first), "a rank joined a full group");
        drop(first_rank);
        let new_second = lockstep_group(address, 2);
        assert!(
            Arc::ptr_eq(&new_first, &new_second),
            "the new set was split across two groups"
        );
        drop(second_rank);
        let current = lockstep_groups().lock().unwrap().get(address).cloned();
        assert!(
            current.is_some_and(|current| Arc::ptr_eq(&current, &new_first)),
            "the old set's last leave took the new group out of the registry"
        );
    }

    #[test]
    fn lockstep_maybe_start_wave_checks_every_guard_half() {
        let group = LockstepGroup::new(2);
        let unfinished = Arc::new(AtomicUsize::new(0));
        let mut lockstep = Lockstep {
            _membership: Membership {
                group: group.clone(),
                handshake_address: None,
            },
            group,
            wave: 3,
            unfinished: unfinished.clone(),
            start_wave_sent_for: None,
        };

        assert!(
            lockstep.maybe_start_wave(7, false, true).is_none(),
            "no StartWave before the group parked since the add was read"
        );
        assert!(
            lockstep.maybe_start_wave(7, true, false).is_none(),
            "no StartWave with no unfinished or queued work"
        );

        match lockstep.maybe_start_wave(7, true, true) {
            Some(EngineCoreOutputs::DpControl(ctrl)) => {
                assert_eq!(ctrl.engine_index, 7);
                assert_eq!(ctrl.control, DpControlMessage::StartWave(3));
            }
            other => panic!("expected StartWave(3), got {other:?}"),
        }
        assert!(
            lockstep.maybe_start_wave(7, true, true).is_none(),
            "deduplicated for the same parked wave"
        );

        lockstep.wave = 4;
        match lockstep.maybe_start_wave(7, true, true) {
            Some(EngineCoreOutputs::DpControl(ctrl)) => {
                assert_eq!(ctrl.control, DpControlMessage::StartWave(4));
            }
            other => panic!("expected StartWave(4) on next wave, got {other:?}"),
        }

        // Abort before WakeAfterPark: no pending wake and no StartWave even while has_work is true.
        let (tx, rx) = mpsc::unbounded_channel();
        let mut gate = OutputGate::new(rx, Some(Duration::from_millis(5)), OpenRequests::of(false));
        let _ = tx.send(Control::Admit {
            seq: 1,
            request_id: "abort-first".into(),
            lands: None,
        });
        let _ = tx.send(Control::Abort {
            request_id: "abort-first".into(),
        });
        let _ = tx.send(Control::WakeAfterPark {
            seq: 1,
            read_parks: 0,
        });
        gate.drain();
        lockstep.wave = 5;
        assert!(
            gate.take_wake_after_park()
                .and_then(|rp| lockstep.maybe_start_wave(7, 1 > rp, true))
                .is_none(),
            "Abort before WakeAfterPark must produce no StartWave"
        );

        // WakeAfterPark before Abort: Abort removes the pending wake, so no StartWave follows.
        let _ = tx.send(Control::Admit {
            seq: 2,
            request_id: "wake-first".into(),
            lands: None,
        });
        let _ = tx.send(Control::WakeAfterPark {
            seq: 2,
            read_parks: 0,
        });
        let _ = tx.send(Control::Abort {
            request_id: "wake-first".into(),
        });
        gate.drain();
        assert!(
            gate.take_wake_after_park()
                .and_then(|rp| lockstep.maybe_start_wave(7, 1 > rp, true))
                .is_none(),
            "WakeAfterPark before Abort must produce no StartWave"
        );

        // Aborting one concurrent delayed add leaves the earliest read_parks among live adds.
        for (seq, id, read_parks) in [(3, "drop-min", 1), (4, "keep-late", 5), (5, "keep-mid", 2)] {
            let _ = tx.send(Control::Admit {
                seq,
                request_id: id.into(),
                lands: None,
            });
            let _ = tx.send(Control::WakeAfterPark { seq, read_parks });
        }
        let _ = tx.send(Control::Abort {
            request_id: "drop-min".into(),
        });
        gate.drain();
        assert_eq!(
            gate.take_wake_after_park(),
            Some(2),
            "retains the earliest read_parks across live concurrent delayed adds"
        );
        assert_eq!(gate.take_wake_after_park(), None);

        // A delayed add already served by take_step clears its stale wake entry before the next park.
        let _ = tx.send(Control::Admit {
            seq: 6,
            request_id: "served".into(),
            lands: None,
        });
        let _ = tx.send(Control::WakeAfterPark {
            seq: 6,
            read_parks: 0,
        });
        let _ = gate.accept(
            OutMsg::Forwarded {
                seq: 6,
                message: terminal_batch(7, "served".into(), EngineCoreFinishReason::Stop, false),
                on_push: None,
            },
            None,
        );
        assert!(gate.take_step(&|_| {}).is_some());
        assert_eq!(gate.take_wake_after_park(), None);
    }

    #[tokio::test]
    async fn a_delayed_add_beyond_the_rewake_budget_wakes_a_parked_lockstep_group() {
        let start_pair =
            |dir: &tempfile::TempDir, start: u32, role: Option<Role>, prefill_engine: bool| {
                let ep = |name: &str| format!("ipc://{}", dir.path().join(name).display());
                let (hs, inp, out) = (ep("hs.sock"), ep("in.sock"), ep("out.sock"));
                let mut cfg = linear_cfg(false, 0.0);
                cfg.role = role;
                cfg.prefill_engine = prefill_engine;
                cfg.zmq_count = 2;
                cfg.zmq_start_index = start;
                cfg.zmq_step_ms = 10;
                cfg.zmq_lockstep = true;
                cfg.zmq_add_delay_ms = 300;
                let cfg = Arc::new(cfg);
                let (stop, stop_rx) = watch::channel(false);
                let mut workers = JoinSet::new();
                for rank in cohort_until(&cfg, &hs, || {
                    let mut rx = stop_rx.clone();
                    async move {
                        let _ = rx.wait_for(|done| *done).await;
                    }
                }) {
                    workers.spawn(rank);
                }
                async move {
                    let transport = connect_handshake(&hs, 2, &inp, &out, Duration::from_secs(10))
                        .await
                        .expect("frontend handshake");
                    (EngineCoreClient::new(transport), stop, workers)
                }
            };

        for (tag, start, role, prefill_engine, scripted_ans, want_tokens) in [
            ("regular", 4_750u32, None, false, false, 4usize),
            ("decode", 4_752, Some(Role::Decode), false, false, 4),
            ("scripted", 4_754, None, false, true, 2),
            ("prefill-engine", 4_756, Some(Role::Prefill), true, false, 0),
        ] {
            let dir = tempfile::tempdir().expect("tempdir");
            let (client, stop, mut workers) = start_pair(&dir, start, role, prefill_engine).await;
            let r0 = format!("zmq:{start}");
            let r1 = format!("zmq:{}", start + 1);
            if scripted_ans {
                script::enqueue(&r0, vec![scripted_answer(&[91, 92], None, 0, "stop")])
                    .expect("enqueue scripted");
            }
            assert_eq!(
                prompt(&client, &format!("beyond-{tag}"), start).await,
                want_tokens,
                "{tag}: delayed add beyond connector re-wake budget must complete"
            );
            for name in [&r0, &r1] {
                let _ = at_rest(name, 1).await;
            }

            // Second delayed prompt on a later parked wave plus two concurrent delayed prompts
            // on the regular pair.
            if tag == "regular" {
                let parks_before = rank_output_counts(&r0).expect("counts").waves().0;
                assert_eq!(
                    prompt(&client, "beyond-second", start).await,
                    4,
                    "second delayed prompt on a later wave"
                );
                for name in [&r0, &r1] {
                    let _ = at_rest(name, parks_before + 1).await;
                }
                let parks_before = rank_output_counts(&r0).expect("counts").waves().0;
                let (t1, t2) = tokio::join!(
                    prompt(&client, "beyond-conc-1", start),
                    prompt(&client, "beyond-conc-2", start),
                );
                assert_eq!((t1, t2), (4, 4), "concurrent delayed prompts");
                for name in [&r0, &r1] {
                    let _ = at_rest(name, parks_before + 1).await;
                }

                // Delayed pre-engine status fault (sends terminal and drops Unfinished at once).
                let eng0 = within(find_rank_engine(&r0), "find eng0").await;
                arm_fault(&eng0, 503, 0, None, false, 1);
                let mut stream = within(
                    client.submit(EngineCoreRequest {
                        request_id: "beyond-status".into(),
                        prompt_token_ids: Some(vec![1, 2, 3]),
                        data_parallel_rank: Some(start),
                        ..Default::default()
                    }),
                    "submit beyond-status",
                )
                .await
                .expect("submit");
                let outs = within(drain_outputs(&mut stream), "drain beyond-status").await;
                assert_eq!(
                    (outs.len(), outs[0].finish_reason),
                    (1, Some(EngineCoreFinishReason::Error))
                );
                assert_eq!(eng0.fault_status().failed_total, 1);
            }

            drop(client);
            let _ = stop.send(true);
            while let Some(res) = within(workers.join_next(), tag).await {
                res.expect("clean stop");
            }
        }
    }

    #[tokio::test]
    async fn a_parked_lockstep_rank_emits_one_start_wave_per_parked_wave_and_ignores_aborted_adds()
    {
        use engine_zmq_client::{
            codec::{decode_msgpack, encode_msgpack},
            protocol::{handshake::ReadyMessage, vllm::output::decode_engine_core_outputs},
        };
        use zeromq::{
            prelude::{Socket, SocketRecv, SocketSend},
            PullSocket, RouterSocket, ZmqMessage,
        };

        let start_raw_pair =
            |dir: &tempfile::TempDir, start: u32, step_ms: u64, add_delay_ms: u64| {
                let ep = |name: &str| format!("ipc://{}", dir.path().join(name).display());
                let (hs, in0_ep, out0_ep, in1_ep, out1_ep) = (
                    ep("hs.sock"),
                    ep("in0.sock"),
                    ep("out0.sock"),
                    ep("in1.sock"),
                    ep("out1.sock"),
                );
                async move {
                    let mut hs_sock = RouterSocket::new();
                    within(hs_sock.bind(&hs), "hs").await.expect("hs");
                    let mut in0 = RouterSocket::new();
                    let mut out0 = PullSocket::new();
                    let mut in1 = RouterSocket::new();
                    let mut out1 = PullSocket::new();
                    let in0_addr = within(in0.bind(&in0_ep), "in0")
                        .await
                        .expect("in0")
                        .to_string();
                    let out0_addr = within(out0.bind(&out0_ep), "out0")
                        .await
                        .expect("out0")
                        .to_string();
                    let in1_addr = within(in1.bind(&in1_ep), "in1")
                        .await
                        .expect("in1")
                        .to_string();
                    let out1_addr = within(out1.bind(&out1_ep), "out1")
                        .await
                        .expect("out1")
                        .to_string();

                    let mut cfg = linear_cfg(false, 0.0);
                    cfg.zmq_count = 2;
                    cfg.zmq_start_index = start;
                    cfg.zmq_step_ms = step_ms;
                    cfg.zmq_lockstep = true;
                    cfg.zmq_add_delay_ms = add_delay_ms;
                    let (stop, stop_rx) = watch::channel(false);
                    let mut workers = JoinSet::new();
                    for rank in cohort_until(&Arc::new(cfg), &hs, || {
                        let mut rx = stop_rx.clone();
                        async move {
                            let _ = rx.wait_for(|done| *done).await;
                        }
                    }) {
                        workers.spawn(rank);
                    }

                    let id0 = EngineId::from_engine_index(start);
                    let id1 = EngineId::from_engine_index(start + 1);
                    let mut ready_count = 0;
                    while ready_count < 2 {
                        let msg = within(hs_sock.recv(), "hs recv")
                            .await
                            .expect("hs recv")
                            .into_vec();
                        let status = decode_msgpack::<ReadyMessage>(&msg[1])
                            .expect("status")
                            .status;
                        match status.as_deref() {
                            Some("HELLO") => {
                                let (i_addr, o_addr) = if msg[0] == id0.to_frame() {
                                    (in0_addr.clone(), out0_addr.clone())
                                } else {
                                    assert_eq!(msg[0], id1.to_frame());
                                    (in1_addr.clone(), out1_addr.clone())
                                };
                                let init =
                                    init_message(vec![i_addr], vec![o_addr], None, None, None);
                                let mut reply = ZmqMessage::from(msg[0].clone());
                                reply.push_back(encode_msgpack(&init).expect("init").into());
                                within(hs_sock.send(reply), "INIT").await.expect("init");
                            }
                            Some("READY") => ready_count += 1,
                            other => panic!("unexpected handshake {other:?}"),
                        }
                    }
                    let reg0 = within(in0.recv(), "reg0").await.expect("reg0").into_vec();
                    let reg1 = within(in1.recv(), "reg1").await.expect("reg1").into_vec();
                    let layout0 = VllmProtocol::read_layout(
                        &decode_msgpack::<EngineCoreReadyResponse>(&reg0[1]).expect("r0"),
                    );
                    let _layout1 = VllmProtocol::read_layout(
                        &decode_msgpack::<EngineCoreReadyResponse>(&reg1[1]).expect("r1"),
                    );
                    let (in0_send, _in0_recv) = in0.split();
                    let (in1_send, _in1_recv) = in1.split();
                    (
                        id0, id1, layout0, in0_send, out0, in1_send, out1, stop, workers,
                    )
                }
            };

        // Case 1: two delayed adds sent ahead of wave 0; reaction-driven loop answers each
        // StartWave(w) with StartDpWave(w + 1) and checks that rank 0 sends at most one StartWave
        // between two WaveComplete frames while both requests finish cleanly.
        let dir = tempfile::tempdir().expect("tempdir");
        let (id0, id1, layout0, mut in0_send, mut out0, mut in1_send, mut out1, stop, mut workers) =
            start_raw_pair(&dir, 4_758, 5, 150).await;
        async fn recv_ctrl(out: &mut PullSocket, tag: &str) -> EngineCoreOutputs {
            use engine_zmq_client::protocol::vllm::output::decode_engine_core_outputs;
            use zeromq::prelude::SocketRecv;
            let frames = within(out.recv(), tag).await.expect("recv").into_vec();
            decode_engine_core_outputs(&frames).expect("decode")
        }

        send_raw_add(&mut in0_send, &id0, &layout0, "dedup-1", &[1, 2, 3], 2).await;
        tokio::time::sleep(Duration::from_millis(30)).await;
        send_raw_add(&mut in0_send, &id0, &layout0, "dedup-2", &[4, 5, 6], 2).await;
        send_raw_wave(&mut in0_send, &id0, 0).await;
        send_raw_wave(&mut in1_send, &id1, 0).await;

        let want_dedup = BTreeSet::from(["dedup-1".to_string(), "dedup-2".to_string()]);
        within(
            async {
                let mut finished = BTreeSet::new();
                let mut last_parked: Option<u64> = None;
                let mut start_waves_since_park = 0usize;
                loop {
                    let frames = out0.recv().await.expect("out0 recv").into_vec();
                    match decode_engine_core_outputs(&frames).expect("decode") {
                        EngineCoreOutputs::RequestBatch(batch) => {
                            for o in batch.outputs {
                                if o.finish_reason == Some(EngineCoreFinishReason::Length) {
                                    finished.insert(o.request_id.to_string());
                                }
                            }
                        }
                        EngineCoreOutputs::DpControl(c) => match c.control {
                            DpControlMessage::StartWave(w) => {
                                assert!(
                                    last_parked.is_some_and(|done| w > done),
                                    "StartWave({w}) must follow a lower WaveComplete (last={last_parked:?})"
                                );
                                start_waves_since_park += 1;
                                assert!(
                                    start_waves_since_park <= 1,
                                    "rank 0 sent {start_waves_since_park} StartWaves between two WaveCompletes"
                                );
                                // Wait for both adds to land on the engine before answering so a
                                // duplicate StartWave from dedup-2 on the same parked wave shows up.
                                loop {
                                    let recs = crate::engine::records_since(0, usize::MAX);
                                    let both = want_dedup.iter().all(|id| {
                                        recs.iter()
                                            .any(|r| r.worker == "zmq:4758" && r.request_id == *id)
                                    });
                                    if both {
                                        break;
                                    }
                                    tokio::time::sleep(Duration::from_millis(5)).await;
                                }
                                send_raw_wave(&mut in0_send, &id0, w + 1).await;
                                send_raw_wave(&mut in1_send, &id1, w + 1).await;
                            }
                            DpControlMessage::WaveComplete(w) => {
                                match recv_ctrl(&mut out1, "dedup rank1 WaveComplete").await {
                                    EngineCoreOutputs::DpControl(c1) => {
                                        assert_eq!(c1.control, DpControlMessage::WaveComplete(w));
                                    }
                                    other => {
                                        panic!("expected rank1 WaveComplete({w}), got {other:?}")
                                    }
                                }
                                start_waves_since_park = 0;
                                last_parked = Some(w);
                                if finished == want_dedup {
                                    return;
                                }
                            }
                        },
                        EngineCoreOutputs::Utility(_) => {}
                    }
                }
            },
            "Case 1 reaction-driven dedup",
        )
        .await;
        let _ = stop.send(true);
        while let Some(res) = within(workers.join_next(), "drain raw dedup").await {
            res.expect("clean stop");
        }

        // Case 2: a batch arriving on out_rx (after Control::Admit has already drained) while a
        // lockstep rank is parked does not arm next_step_at unilaterally before StartDpWave.
        let dir_gate = tempfile::tempdir().expect("tempdir");
        let (id0, id1, layout0, mut in0_send, mut out0, mut in1_send, mut out1, stop, mut workers) =
            start_raw_pair(&dir_gate, 4_762, 5, 0).await;
        send_raw_wave(&mut in0_send, &id0, 0).await;
        send_raw_wave(&mut in1_send, &id1, 0).await;
        let _ = tokio::join!(
            recv_ctrl(&mut out0, "gate rank0 WaveComplete(0)"),
            recv_ctrl(&mut out1, "gate rank1 WaveComplete(0)"),
        );
        let gate_eng = within(find_rank_engine("zmq:4762"), "gate engine").await;
        gate_eng.pause();
        send_raw_add(&mut in0_send, &id0, &layout0, "parked-out", &[1, 2, 3], 2).await;
        wait_in_flight(&gate_eng, 1).await;
        tokio::time::sleep(Duration::from_millis(20)).await;
        gate_eng.resume();
        within(
            async {
                loop {
                    if crate::engine::records_since(0, usize::MAX)
                        .iter()
                        .any(|r| r.worker == "zmq:4762" && r.request_id == "parked-out")
                    {
                        return;
                    }
                    tokio::time::sleep(Duration::from_millis(2)).await;
                }
            },
            "parked-out reached engine",
        )
        .await;
        tokio::time::sleep(Duration::from_millis(25)).await;
        // Wake ONLY rank 1 first: if rank 0 armed next_step_at unilaterally on out_rx without
        // waiting for StartDpWave, rank 0 would pair with rank 1 and emit batches right now.
        send_raw_wave(&mut in1_send, &id1, 2).await;
        if let Ok(other) = tokio::time::timeout(Duration::from_millis(80), out0.recv()).await {
            panic!("parked lockstep rank must not step before StartDpWave, got {other:?}");
        }
        send_raw_wave(&mut in0_send, &id0, 2).await;
        within(
            async {
                let mut done = false;
                loop {
                    let frames = out0.recv().await.expect("out0 recv").into_vec();
                    match decode_engine_core_outputs(&frames).expect("decode") {
                        EngineCoreOutputs::RequestBatch(batch) => {
                            if batch.outputs.iter().any(|o| {
                                o.request_id.as_str() == "parked-out"
                                    && o.finish_reason == Some(EngineCoreFinishReason::Length)
                            }) {
                                done = true;
                            }
                        }
                        EngineCoreOutputs::DpControl(c) => match c.control {
                            DpControlMessage::WaveComplete(w) => {
                                assert!(done, "parked-out did not finish");
                                assert_eq!(
                                    w, 2,
                                    "lockstep rank must wait for StartDpWave(2) instead of arming step on wave 1"
                                );
                                return;
                            }
                            DpControlMessage::StartWave(w) => {
                                panic!("unexpected StartWave({w}) for zero-delay add")
                            }
                        },
                        EngineCoreOutputs::Utility(_) => {}
                    }
                }
            },
            "rank0 serves parked-out on wave 2",
        )
        .await;
        match recv_ctrl(&mut out1, "gate rank1 WaveComplete(2)").await {
            EngineCoreOutputs::DpControl(c) => {
                assert_eq!(c.control, DpControlMessage::WaveComplete(2));
            }
            other => panic!("expected rank1 WaveComplete(2), got {other:?}"),
        }
        let _ = stop.send(true);
        while let Some(res) = within(workers.join_next(), "drain raw gate").await {
            res.expect("clean stop");
        }

        // Case 3: a delayed add aborted before landing emits no StartWave frame.
        let dir2 = tempfile::tempdir().expect("tempdir");
        let (id0, id1, layout0, mut in0_send, mut out0, mut in1_send, mut out1, stop, mut workers) =
            start_raw_pair(&dir2, 4_760, 5, 60_000).await;
        send_raw_add(&mut in0_send, &id0, &layout0, "ab-delayed", &[1, 2, 3], 2).await;
        send_raw_wave(&mut in0_send, &id0, 0).await;
        send_raw_wave(&mut in1_send, &id1, 0).await;
        let _ = tokio::join!(
            recv_ctrl(&mut out0, "ab rank0 WaveComplete(0)"),
            recv_ctrl(&mut out1, "ab rank1 WaveComplete(0)"),
        );
        let abort_payload = encode_msgpack(&vec!["ab-delayed"]).expect("abort payload");
        send_message(
            &mut in0_send,
            &id0,
            EngineCoreRequestType::Abort.to_frame(),
            abort_payload.into(),
            Vec::new(),
        )
        .await
        .expect("send abort");
        send_raw_wave(&mut in0_send, &id0, 1).await;
        send_raw_wave(&mut in1_send, &id1, 1).await;
        let (r0_end, r1_end) = tokio::join!(
            recv_ctrl(&mut out0, "ab rank0 WaveComplete(1)"),
            recv_ctrl(&mut out1, "ab rank1 WaveComplete(1)"),
        );
        match r0_end {
            EngineCoreOutputs::DpControl(c) => {
                assert_eq!(
                    c.control,
                    DpControlMessage::WaveComplete(1),
                    "aborted delayed add must emit no StartWave"
                );
            }
            other => panic!("expected WaveComplete(1), got {other:?}"),
        }
        match r1_end {
            EngineCoreOutputs::DpControl(c) => {
                assert_eq!(c.control, DpControlMessage::WaveComplete(1));
            }
            other => panic!("expected rank1 WaveComplete(1), got {other:?}"),
        }
        let _ = stop.send(true);
        while let Some(res) = within(workers.join_next(), "drain raw abort").await {
            res.expect("clean stop");
        }

        // Case 4: two StartDpWave messages inside one running period count a single wake and
        // raise the reported wave number to the later wave.
        let dir3 = tempfile::tempdir().expect("tempdir");
        let (id0, id1, layout0, mut in0_send, mut out0, mut in1_send, mut out1, stop, mut workers) =
            start_raw_pair(&dir3, 4_764, 5, 0).await;
        let hold_eng = within(find_rank_engine("zmq:4764"), "hold engine").await;
        hold_eng.pause();
        send_raw_add(&mut in0_send, &id0, &layout0, "hold-wave", &[1, 2, 3], 2).await;
        wait_in_flight(&hold_eng, 1).await;
        send_raw_wave(&mut in0_send, &id0, 1).await;
        send_raw_wave(&mut in1_send, &id1, 1).await;
        within(
            async {
                while !rank_output_counts("zmq:4764").is_some_and(|c| c.waves().1 == 1) {
                    tokio::time::sleep(Duration::from_millis(2)).await;
                }
            },
            "rank0 wakes on wave 1",
        )
        .await;
        send_raw_wave(&mut in0_send, &id0, 5).await;
        send_raw_wave(&mut in1_send, &id1, 5).await;
        within(
            async {
                while !rank_output_counts("zmq:4764").is_some_and(|c| c.waves().2 == 5) {
                    tokio::time::sleep(Duration::from_millis(2)).await;
                }
            },
            "rank0 updates wave to 5 while running",
        )
        .await;
        assert_eq!(
            rank_output_counts("zmq:4764").expect("counts").waves(),
            (0, 1, 5),
            "second StartDpWave while already running must raise wave without incrementing wakes"
        );
        hold_eng.resume();
        within(
            async {
                loop {
                    let frames = out0.recv().await.expect("out0 recv").into_vec();
                    if let EngineCoreOutputs::DpControl(c) =
                        decode_engine_core_outputs(&frames).expect("decode")
                    {
                        assert_eq!(c.control, DpControlMessage::WaveComplete(5));
                        return;
                    }
                }
            },
            "rank0 parks wave 5",
        )
        .await;
        match recv_ctrl(&mut out1, "rank1 WaveComplete(5)").await {
            EngineCoreOutputs::DpControl(c) => {
                assert_eq!(c.control, DpControlMessage::WaveComplete(5));
            }
            other => panic!("expected rank1 WaveComplete(5), got {other:?}"),
        }
        assert_eq!(at_rest("zmq:4764", 1).await, (1, 1, 6));
        assert_eq!(at_rest("zmq:4765", 1).await, (1, 1, 6));
        let _ = stop.send(true);
        while let Some(res) = within(workers.join_next(), "drain raw double wake").await {
            res.expect("clean stop");
        }

        // Case 5: a rank that has parked before reads a delayed add, the add lands with no park
        // in between (ordered via records_since), and no StartWave is emitted; the frontend's own
        // StartDpWave then serves the request cleanly.
        let dir4 = tempfile::tempdir().expect("tempdir");
        let (id0, id1, layout0, mut in0_send, mut out0, mut in1_send, mut out1, stop, mut workers) =
            start_raw_pair(&dir4, 4_766, 5, 50).await;
        send_raw_wave(&mut in0_send, &id0, 0).await;
        send_raw_wave(&mut in1_send, &id1, 0).await;
        let _ = tokio::join!(
            recv_ctrl(&mut out0, "np rank0 WaveComplete(0)"),
            recv_ctrl(&mut out1, "np rank1 WaveComplete(0)"),
        );
        assert_eq!(at_rest("zmq:4766", 1).await, (1, 1, 1));
        send_raw_add(
            &mut in0_send,
            &id0,
            &layout0,
            "no-park-between",
            &[1, 2, 3],
            2,
        )
        .await;
        within(
            async {
                loop {
                    if crate::engine::records_since(0, usize::MAX)
                        .iter()
                        .any(|r| r.worker == "zmq:4766" && r.request_id == "no-park-between")
                    {
                        return;
                    }
                    tokio::time::sleep(Duration::from_millis(2)).await;
                }
            },
            "no-park-between landed without an intervening park",
        )
        .await;
        // Ordered utility probe guarantees the writer drained Control::WakeAfterPark and ran
        // maybe_wake_parked_lockstep while still parked before StartDpWave(2) is sent.
        let (util_type, util_payload) = VllmProtocol::encode_utility(99, "probe_landed", &[])
            .expect("encode utility")
            .expect("supported");
        send_message(
            &mut in0_send,
            &id0,
            util_type,
            util_payload.into(),
            Vec::new(),
        )
        .await
        .expect("send utility");
        match recv_ctrl(&mut out0, "np rank0 utility reply").await {
            EngineCoreOutputs::Utility(_) => {}
            EngineCoreOutputs::DpControl(c) => {
                panic!("unexpected {c:?} before utility probe when no park occurred after add")
            }
            other @ EngineCoreOutputs::RequestBatch(_) => {
                panic!("expected utility reply, got {other:?}")
            }
        }
        send_raw_wave(&mut in0_send, &id0, 2).await;
        send_raw_wave(&mut in1_send, &id1, 2).await;
        within(
            async {
                let mut done = false;
                loop {
                    let frames = out0.recv().await.expect("out0 recv").into_vec();
                    match decode_engine_core_outputs(&frames).expect("decode") {
                        EngineCoreOutputs::RequestBatch(batch) => {
                            if batch.outputs.iter().any(|o| {
                                o.request_id.as_str() == "no-park-between"
                                    && o.finish_reason == Some(EngineCoreFinishReason::Length)
                            }) {
                                done = true;
                            }
                        }
                        EngineCoreOutputs::DpControl(c) => match c.control {
                            DpControlMessage::StartWave(w) => {
                                panic!(
                                    "unexpected StartWave({w}) when no park occurred after add was read"
                                )
                            }
                            DpControlMessage::WaveComplete(w) => {
                                assert!(done, "no-park-between did not finish");
                                assert_eq!(w, 2);
                                return;
                            }
                        },
                        EngineCoreOutputs::Utility(_) => {}
                    }
                }
            },
            "rank0 serves no-park-between on wave 2 with zero StartWave",
        )
        .await;
        match recv_ctrl(&mut out1, "np rank1 WaveComplete(2)").await {
            EngineCoreOutputs::DpControl(c) => {
                assert_eq!(c.control, DpControlMessage::WaveComplete(2));
            }
            other => panic!("expected rank1 WaveComplete(2), got {other:?}"),
        }
        let _ = stop.send(true);
        while let Some(res) = within(workers.join_next(), "drain raw no-park").await {
            res.expect("clean stop");
        }

        // Case 6: reaction-driven check that a delayed add landing while a wave is already running
        // emits no StartWave: H runs ~0.5 s at 5 ms/step; L arrives ~100 ms after H and lands
        // during H's running wave (w + 1, so one-per-wave dedup cannot hide a spurious StartWave).
        let dir5 = tempfile::tempdir().expect("tempdir");
        let (id0, id1, layout0, mut in0_send, mut out0, mut in1_send, mut out1, stop, mut workers) =
            start_raw_pair(&dir5, 4_768, 5, 200).await;
        send_raw_add(&mut in0_send, &id0, &layout0, "run-h", &[1, 2, 3], 100).await;
        tokio::time::sleep(Duration::from_millis(100)).await;
        send_raw_add(&mut in0_send, &id0, &layout0, "run-l", &[4, 5, 6], 2).await;
        send_raw_wave(&mut in0_send, &id0, 0).await;
        send_raw_wave(&mut in1_send, &id1, 0).await;

        let want_run = BTreeSet::from(["run-h".to_string(), "run-l".to_string()]);
        within(
            async {
                let mut finished = BTreeSet::new();
                let mut last_parked: Option<u64> = None;
                let mut start_waves_since_park = 0usize;
                loop {
                    let frames = out0.recv().await.expect("out0 recv").into_vec();
                    match decode_engine_core_outputs(&frames).expect("decode") {
                        EngineCoreOutputs::RequestBatch(batch) => {
                            for o in batch.outputs {
                                if o.finish_reason == Some(EngineCoreFinishReason::Length) {
                                    finished.insert(o.request_id.to_string());
                                }
                            }
                        }
                        EngineCoreOutputs::DpControl(c) => match c.control {
                            DpControlMessage::StartWave(w) => {
                                assert!(
                                    last_parked.is_some_and(|done| w > done),
                                    "StartWave({w}) must follow a lower WaveComplete (last={last_parked:?})"
                                );
                                start_waves_since_park += 1;
                                assert!(
                                    start_waves_since_park <= 1,
                                    "rank 0 sent {start_waves_since_park} StartWaves between two WaveCompletes (latest StartWave({w}))"
                                );
                                send_raw_wave(&mut in0_send, &id0, w + 1).await;
                                send_raw_wave(&mut in1_send, &id1, w + 1).await;
                            }
                            DpControlMessage::WaveComplete(w) => {
                                match recv_ctrl(&mut out1, "run rank1 WaveComplete").await {
                                    EngineCoreOutputs::DpControl(c1) => {
                                        assert_eq!(c1.control, DpControlMessage::WaveComplete(w));
                                    }
                                    other => {
                                        panic!("expected rank1 WaveComplete({w}), got {other:?}")
                                    }
                                }
                                start_waves_since_park = 0;
                                last_parked = Some(w);
                                if finished == want_run {
                                    return;
                                }
                            }
                        },
                        EngineCoreOutputs::Utility(_) => {}
                    }
                }
            },
            "Case 6 reaction-driven no StartWave while running",
        )
        .await;
        let _ = stop.send(true);
        while let Some(res) = within(workers.join_next(), "drain raw run").await {
            res.expect("clean stop");
        }
    }

    #[tokio::test]
    async fn a_stopped_lockstep_rank_with_a_parked_queued_batch_drains_without_wave_start() {
        use engine_zmq_client::{
            codec::{decode_msgpack, encode_msgpack},
            protocol::{handshake::ReadyMessage, vllm::output::decode_engine_core_outputs},
        };
        use zeromq::{
            prelude::{Socket, SocketRecv, SocketSend},
            PullSocket, RouterSocket, ZmqMessage,
        };

        const DRAIN_BOUND: Duration = Duration::from_secs(4);

        async fn recv_within(
            out: &mut PullSocket,
            bound: Duration,
            tag: &str,
        ) -> EngineCoreOutputs {
            let frames = tokio::time::timeout(bound, out.recv())
                .await
                .unwrap_or_else(|_| panic!("{tag}: timed out after {bound:?}"))
                .expect("recv")
                .into_vec();
            decode_engine_core_outputs(&frames).expect("decode")
        }

        let dir = tempfile::tempdir().expect("tempdir");
        let ep = |name: &str| format!("ipc://{}", dir.path().join(name).display());
        let (hs, in0_ep, out0_ep, in1_ep, out1_ep) = (
            ep("hs.sock"),
            ep("in0.sock"),
            ep("out0.sock"),
            ep("in1.sock"),
            ep("out1.sock"),
        );
        let mut hs_sock = RouterSocket::new();
        within(hs_sock.bind(&hs), "hs").await.expect("hs");
        let mut in0 = RouterSocket::new();
        let mut out0 = PullSocket::new();
        let mut in1 = RouterSocket::new();
        let mut out1 = PullSocket::new();
        let in0_addr = within(in0.bind(&in0_ep), "in0")
            .await
            .expect("in0")
            .to_string();
        let out0_addr = within(out0.bind(&out0_ep), "out0")
            .await
            .expect("out0")
            .to_string();
        let in1_addr = within(in1.bind(&in1_ep), "in1")
            .await
            .expect("in1")
            .to_string();
        let out1_addr = within(out1.bind(&out1_ep), "out1")
            .await
            .expect("out1")
            .to_string();

        let mut cfg = linear_cfg(false, 0.0);
        cfg.zmq_count = 2;
        cfg.zmq_start_index = 4_770;
        cfg.zmq_step_ms = 5;
        cfg.zmq_lockstep = true;
        cfg.zmq_add_delay_ms = 120;
        let (stop, stop_rx) = watch::channel(false);
        let mut workers = JoinSet::new();
        for rank in cohort_until(&Arc::new(cfg), &hs, || {
            let mut rx = stop_rx.clone();
            async move {
                let _ = rx.wait_for(|done| *done).await;
            }
        }) {
            workers.spawn(rank);
        }

        let id0 = EngineId::from_engine_index(4_770);
        let id1 = EngineId::from_engine_index(4_771);
        let mut ready_count = 0;
        while ready_count < 2 {
            let msg = within(hs_sock.recv(), "hs recv")
                .await
                .expect("hs recv")
                .into_vec();
            let status = decode_msgpack::<ReadyMessage>(&msg[1])
                .expect("status")
                .status;
            match status.as_deref() {
                Some("HELLO") => {
                    let (i_addr, o_addr) = if msg[0] == id0.to_frame() {
                        (in0_addr.clone(), out0_addr.clone())
                    } else {
                        (in1_addr.clone(), out1_addr.clone())
                    };
                    let init = init_message(vec![i_addr], vec![o_addr], None, None, None);
                    let mut reply = ZmqMessage::from(msg[0].clone());
                    reply.push_back(encode_msgpack(&init).expect("init").into());
                    within(hs_sock.send(reply), "INIT").await.expect("init");
                }
                Some("READY") => ready_count += 1,
                other => panic!("unexpected handshake {other:?}"),
            }
        }
        let reg0 = within(in0.recv(), "reg0").await.expect("reg0").into_vec();
        let _ = within(in1.recv(), "reg1").await.expect("reg1");
        let layout0 = VllmProtocol::read_layout(
            &decode_msgpack::<EngineCoreReadyResponse>(&reg0[1]).expect("r0"),
        );
        let (mut in0_send, _in0_recv) = in0.split();
        let (mut in1_send, _in1_recv) = in1.split();

        let eng0 = within(find_rank_engine("zmq:4770"), "eng0").await;
        // Retry across waves if a process freeze lets a delayed fault finish inside its wave so
        // the post-stop drain check always runs on a parked rank with a queued batch.
        let mut next_wave = 0u64;
        let mut parked_req: Option<String> = None;
        for attempt in 0..8u32 {
            let req_id = format!("drain-parked-{attempt}");
            arm_fault(&eng0, 503, 0, None, false, 1);
            send_raw_add(&mut in0_send, &id0, &layout0, &req_id, &[1, 2, 3], 2).await;
            send_raw_wave(&mut in0_send, &id0, next_wave).await;
            send_raw_wave(&mut in1_send, &id1, next_wave).await;

            let mut delivered_in_wave = false;
            let mut saw_start_wave = false;
            within(
                async {
                    loop {
                        match recv_within(&mut out0, Duration::from_secs(10), "drain out0").await {
                            EngineCoreOutputs::RequestBatch(b) => {
                                if b.outputs.iter().any(|o| {
                                    o.request_id.as_str() == req_id
                                        && o.finish_reason == Some(EngineCoreFinishReason::Error)
                                }) {
                                    delivered_in_wave = true;
                                }
                            }
                            EngineCoreOutputs::DpControl(c) => match c.control {
                                DpControlMessage::WaveComplete(w) => {
                                    let _ = recv_within(&mut out1, Duration::from_secs(10), "out1")
                                        .await;
                                    next_wave = w + 1;
                                    if delivered_in_wave {
                                        return;
                                    }
                                }
                                DpControlMessage::StartWave(_) => {
                                    assert!(
                                        !delivered_in_wave,
                                        "StartWave must arrive before any terminal for {req_id}"
                                    );
                                    saw_start_wave = true;
                                    return;
                                }
                            },
                            EngineCoreOutputs::Utility(_) => {}
                        }
                    }
                },
                "wait parked StartWave before stop",
            )
            .await;
            if saw_start_wave {
                parked_req = Some(req_id);
                break;
            }
        }
        let req_id = parked_req.expect("delayed fault must land after a park within 8 waves");
        let (parks_before, wakes_before, wave_before) =
            rank_output_counts("zmq:4770").expect("counts").waves();
        assert!(parks_before >= 1, "rank 0 must have parked before stop");
        assert_eq!(
            parks_before, wakes_before,
            "parks == wakes while rank 0 is parked before stop"
        );

        // Stop both ranks without answering StartWave with StartDpWave.
        let _ = stop.send(true);
        loop {
            if let EngineCoreOutputs::RequestBatch(b) =
                recv_within(&mut out0, DRAIN_BOUND, "drain delivers queued batch").await
            {
                if b.outputs.iter().any(|o| {
                    o.request_id.as_str() == req_id
                        && o.finish_reason == Some(EngineCoreFinishReason::Error)
                }) {
                    break;
                }
            }
        }
        while let Some(res) = tokio::time::timeout(DRAIN_BOUND, workers.join_next())
            .await
            .expect("stopped rank tasks must finish within drain bound")
        {
            res.expect("clean stop");
        }
        assert_eq!(
            rank_output_counts("zmq:4770").expect("counts").waves(),
            (parks_before, wakes_before + 1, wave_before),
            "self-armed drain step counts as one wake and exits after pushing the last queued batch"
        );
        assert_eq!(
            rank_output_counts("zmq:4771").expect("counts").waves(),
            (parks_before, wakes_before, wave_before),
            "peer rank exited with non-zero balanced counts before reconnect"
        );

        // A second cohort reusing the exact same rank indices starts with fresh zeroed counters
        // on both ranks and returns to rest (parks == wakes) after serving a prompt.
        let dir2 = tempfile::tempdir().expect("tempdir2");
        let ep2 = |name: &str| format!("ipc://{}", dir2.path().join(name).display());
        let (hs2, in2, out2) = (ep2("hs.sock"), ep2("in.sock"), ep2("out.sock"));
        let mut cfg2 = linear_cfg(false, 0.0);
        cfg2.zmq_count = 2;
        cfg2.zmq_start_index = 4_770;
        cfg2.zmq_step_ms = 5;
        cfg2.zmq_lockstep = true;
        let (stop2, stop2_rx) = watch::channel(false);
        let mut workers2 = JoinSet::new();
        for rank in cohort_until(&Arc::new(cfg2), &hs2, || {
            let mut rx = stop2_rx.clone();
            async move {
                let _ = rx.wait_for(|done| *done).await;
            }
        }) {
            workers2.spawn(rank);
        }
        let transport2 = connect_handshake(&hs2, 2, &in2, &out2, Duration::from_secs(10))
            .await
            .expect("second cohort handshake");
        for name in ["zmq:4770", "zmq:4771"] {
            within(
                async {
                    loop {
                        if rank_output_counts(name)
                            .is_some_and(|c| c.waves() == (0, 0, 0) && c.read() == (0, 0))
                        {
                            return;
                        }
                        tokio::time::sleep(Duration::from_millis(5)).await;
                    }
                },
                &format!("{name} resets counters to zero on second connection"),
            )
            .await;
        }
        let client2 = EngineCoreClient::new(transport2);
        assert_eq!(prompt(&client2, "reused-index", 4_770).await, 4);
        for name in ["zmq:4770", "zmq:4771"] {
            let (parks, wakes, _) = at_rest(name, 1).await;
            assert_eq!(parks, wakes, "{name} must reach rest with fresh counters");
        }
        drop(client2);
        let _ = stop2.send(true);
        while let Some(res) = within(workers2.join_next(), "drain second cohort").await {
            res.expect("clean stop of second cohort");
        }
    }

    #[test]
    fn request_namespace_omits_overflowing_lora_id_and_preserves_name() {
        use engine_zmq_client::protocol::vllm::{
            lora::LoraRequest,
            multimodal::{MmFeatureSpec, PlaceholderRange},
        };

        assert_eq!(request_namespace(&EngineCoreRequest::default()), Ok(None));

        let with_lora = |name: &str, id: u64| EngineCoreRequest {
            lora_request: Some(LoraRequest::new(
                name.to_string(),
                id,
                "/adapters/a".to_string(),
                false,
                false,
            )),
            ..Default::default()
        };
        let cases = [
            ("fit", 7_u64, Some(7_i64)),
            ("max", i64::MAX as u64, Some(i64::MAX)),
            ("over", (i64::MAX as u64) + 1, None),
            ("u64max", u64::MAX, None),
        ];
        for (name, wire_id, want_id) in cases {
            let ns = request_namespace(&with_lora(name, wire_id))
                .expect("valid lora request")
                .expect("namespace");
            assert_eq!(
                ns.lora,
                Some(AdapterNamespace {
                    id: want_id,
                    name: name.to_string(),
                })
            );
            assert!(ns.media.is_empty());
        }

        let media_req = EngineCoreRequest {
            mm_features: Some(
                vec![MmFeatureSpec {
                    data: None,
                    modality: "image".to_string(),
                    identifier: "img".to_string(),
                    mm_position: PlaceholderRange {
                        offset: 2,
                        length: 3,
                        is_embed: None,
                    },
                    mm_hash: None,
                }]
                .into(),
            ),
            ..Default::default()
        };
        let ns = request_namespace(&media_req)
            .expect("valid typed media")
            .expect("media namespace");
        assert_eq!(ns.lora, None);
        assert_eq!(
            ns.media,
            vec![BlockMedia {
                identifier: "img".to_string(),
                offset: 2,
                length: 3,
            }]
        );
    }

    #[test]
    fn request_namespace_reads_raw_media_and_rejects_malformed_raw() {
        let map = |entries: Vec<(&str, OpaqueValue)>| {
            OpaqueValue::Map(
                entries
                    .into_iter()
                    .map(|(k, v)| (OpaqueValue::from(k), v))
                    .collect(),
            )
        };
        let raw_item = |id: &str, offset: u64, length: u64| {
            map(vec![
                ("data", map(vec![("extra", OpaqueValue::Boolean(true))])),
                ("modality", OpaqueValue::from("image")),
                ("identifier", OpaqueValue::from(id)),
                (
                    "mm_position",
                    map(vec![
                        ("offset", OpaqueValue::from(offset)),
                        ("length", OpaqueValue::from(length)),
                    ]),
                ),
            ])
        };

        let raw_payload =
            OpaqueValue::Array(vec![raw_item("raw-img", 2, 4), raw_item("raw-aud", 7, 3)]);
        let wire = rmp_serde::to_vec_named(&raw_payload).expect("encode raw mm_features");
        let decoded: MmFeaturesPayload =
            rmp_serde::from_slice(&wire).expect("decode raw mm_features");
        assert!(
            matches!(decoded, MmFeaturesPayload::Raw(_)),
            "untyped extra data must decode as MmFeaturesPayload::Raw"
        );
        let raw_req = EngineCoreRequest {
            request_id: "raw-ok".to_string(),
            mm_features: Some(decoded),
            ..Default::default()
        };
        assert_eq!(
            request_namespace(&raw_req),
            Ok(Some(Arc::new(RequestNamespace {
                lora: None,
                media: vec![
                    BlockMedia {
                        identifier: "raw-img".to_string(),
                        offset: 2,
                        length: 4,
                    },
                    BlockMedia {
                        identifier: "raw-aud".to_string(),
                        offset: 7,
                        length: 3,
                    },
                ],
            })))
        );

        let empty_raw = EngineCoreRequest {
            request_id: "raw-empty".to_string(),
            mm_features: Some(MmFeaturesPayload::Raw(OpaqueValue::Array(Vec::new()))),
            ..Default::default()
        };
        assert_eq!(request_namespace(&empty_raw), Ok(None));

        let bad_cases = [
            (
                "non-array-map",
                map(vec![("identifier", OpaqueValue::from("x"))]),
                "raw mm_features must be an array",
            ),
            (
                "non-array-nil",
                OpaqueValue::Nil,
                "raw mm_features must be an array",
            ),
            (
                "non-map-item",
                OpaqueValue::Array(vec![OpaqueValue::from("not-a-map")]),
                "raw mm_features[0] must be a map",
            ),
            (
                "missing-identifier",
                OpaqueValue::Array(vec![map(vec![(
                    "mm_position",
                    map(vec![
                        ("offset", OpaqueValue::from(1u64)),
                        ("length", OpaqueValue::from(2u64)),
                    ]),
                )])]),
                "raw mm_features[0].identifier must be a string",
            ),
            (
                "non-string-identifier",
                OpaqueValue::Array(vec![map(vec![
                    ("identifier", OpaqueValue::from(42u64)),
                    (
                        "mm_position",
                        map(vec![
                            ("offset", OpaqueValue::from(1u64)),
                            ("length", OpaqueValue::from(2u64)),
                        ]),
                    ),
                ])]),
                "raw mm_features[0].identifier must be a string",
            ),
            (
                "missing-mm-position",
                OpaqueValue::Array(vec![map(vec![("identifier", OpaqueValue::from("no-pos"))])]),
                "raw mm_features[0].mm_position must be a map",
            ),
            (
                "non-map-mm-position",
                OpaqueValue::Array(vec![map(vec![
                    ("identifier", OpaqueValue::from("arr-pos")),
                    ("mm_position", OpaqueValue::Array(Vec::new())),
                ])]),
                "raw mm_features[0].mm_position must be a map",
            ),
            (
                "missing-offset",
                OpaqueValue::Array(vec![map(vec![
                    ("identifier", OpaqueValue::from("no-off")),
                    (
                        "mm_position",
                        map(vec![("length", OpaqueValue::from(2u64))]),
                    ),
                ])]),
                "raw mm_features[0].mm_position.offset must be an unsigned integer",
            ),
            (
                "negative-offset",
                OpaqueValue::Array(vec![map(vec![
                    ("identifier", OpaqueValue::from("neg-off")),
                    (
                        "mm_position",
                        map(vec![
                            ("offset", OpaqueValue::from(-1i64)),
                            ("length", OpaqueValue::from(2u64)),
                        ]),
                    ),
                ])]),
                "raw mm_features[0].mm_position.offset must be an unsigned integer",
            ),
            (
                "non-int-offset",
                OpaqueValue::Array(vec![map(vec![
                    ("identifier", OpaqueValue::from("str-off")),
                    (
                        "mm_position",
                        map(vec![
                            ("offset", OpaqueValue::from("1")),
                            ("length", OpaqueValue::from(2u64)),
                        ]),
                    ),
                ])]),
                "raw mm_features[0].mm_position.offset must be an unsigned integer",
            ),
            (
                "missing-length",
                OpaqueValue::Array(vec![map(vec![
                    ("identifier", OpaqueValue::from("no-len")),
                    (
                        "mm_position",
                        map(vec![("offset", OpaqueValue::from(1u64))]),
                    ),
                ])]),
                "raw mm_features[0].mm_position.length must be an unsigned integer",
            ),
            (
                "negative-length",
                OpaqueValue::Array(vec![map(vec![
                    ("identifier", OpaqueValue::from("neg-len")),
                    (
                        "mm_position",
                        map(vec![
                            ("offset", OpaqueValue::from(1u64)),
                            ("length", OpaqueValue::from(-2i64)),
                        ]),
                    ),
                ])]),
                "raw mm_features[0].mm_position.length must be an unsigned integer",
            ),
            (
                "mixed-valid-and-malformed",
                OpaqueValue::Array(vec![
                    raw_item("kept", 5, 2),
                    map(vec![
                        ("identifier", OpaqueValue::from("no-len")),
                        (
                            "mm_position",
                            map(vec![("offset", OpaqueValue::from(1u64))]),
                        ),
                    ]),
                ]),
                "raw mm_features[1].mm_position.length must be an unsigned integer",
            ),
        ];
        for (tag, payload, want_err) in bad_cases {
            let req = EngineCoreRequest {
                request_id: tag.to_string(),
                mm_features: Some(MmFeaturesPayload::Raw(payload)),
                ..Default::default()
            };
            assert_eq!(request_namespace(&req), Err(want_err.to_string()), "{tag}");
        }
    }

    async fn send_malformed_raw_media_add(rank: &mut RawRank, id: &str, prompt: &[u32]) {
        let map = |entries: Vec<(&str, OpaqueValue)>| {
            OpaqueValue::Map(
                entries
                    .into_iter()
                    .map(|(k, v)| (OpaqueValue::from(k), v))
                    .collect(),
            )
        };
        let mixed = OpaqueValue::Array(vec![
            map(vec![
                ("data", map(vec![("extra", OpaqueValue::Boolean(true))])),
                ("modality", OpaqueValue::from("image")),
                ("identifier", OpaqueValue::from("img-a")),
                (
                    "mm_position",
                    map(vec![
                        ("offset", OpaqueValue::from(2u64)),
                        ("length", OpaqueValue::from(4u64)),
                    ]),
                ),
            ]),
            map(vec![
                ("data", map(vec![("extra", OpaqueValue::Boolean(true))])),
                ("modality", OpaqueValue::from("image")),
                ("identifier", OpaqueValue::from("img-b")),
                (
                    "mm_position",
                    map(vec![("offset", OpaqueValue::from(6u64))]),
                ),
            ]),
        ]);
        let req = EngineCoreRequest {
            request_id: id.to_string(),
            prompt_token_ids: Some(prompt.to_vec()),
            mm_features: Some(MmFeaturesPayload::Raw(mixed)),
            sampling_params: Some(EngineCoreSamplingParams {
                max_tokens: 1,
                ..Default::default()
            }),
            ..Default::default()
        };
        let (payload, aux) = VllmProtocol::encode_add(&req, &rank.layout).expect("encode add");
        send_message(
            &mut rank.input,
            &rank.engine_id,
            EngineCoreRequestType::Add.to_frame(),
            payload.into(),
            aux,
        )
        .await
        .expect("send add");
    }

    #[tokio::test]
    async fn malformed_raw_media_add_returns_validation_error_before_engine() {
        let prompt: Vec<u32> = (1..=16).collect();
        let (mut rank, engine) = start_rank(linear_cfg(true, 0.0), 4_742, None).await;
        send_malformed_raw_media_add(&mut rank, "raw-bad", &prompt).await;
        let batch = rank.recv_batch().await;
        assert_eq!(batch.outputs.len(), 1);
        let out = &batch.outputs[0];
        assert_eq!(out.request_id.as_str(), "raw-bad");
        assert!(out.new_token_ids.is_empty());
        assert_eq!(out.finish_reason, Some(EngineCoreFinishReason::Error));
        assert_eq!(batch.finished_request_ids, vec!["raw-bad"]);
        assert_eq!(
            out.error.as_deref(),
            Some(&want_request_error(
                "validation_error",
                "raw mm_features[1].mm_position.length must be an unsigned integer",
                false,
            ))
        );
        assert!(out.prefill_stats.is_none());
        assert!(out.events.is_none());
        assert_eq!(engine.load().num_cached_blocks, 0);
        assert_eq!(engine.load().num_kv_batches, 0);

        let ok = run_req(&mut rank, "raw-after-bad", &prompt, 1).await;
        assert!(ok
            .iter()
            .all(|b| b.outputs.iter().all(|o| o.error.is_none())));
        assert_eq!(engine.load().num_cached_blocks, 1);
        assert_eq!(engine.load().num_kv_batches, 1);
    }

    #[tokio::test]
    async fn frontend_abort_cancels_queued_malformed_raw_media_validation_error_under_step_ms() {
        let prompt: Vec<u32> = (1..=16).collect();
        let step_cfg = |step_ms: u64| {
            let mut cfg = linear_cfg(true, 0.0);
            cfg.zmq_step_ms = step_ms;
            cfg
        };

        let (mut rank, engine) = start_rank(step_cfg(60_000), 4_743, None).await;
        let name = "zmq:4743";
        send_malformed_raw_media_add(&mut rank, "raw-bad-abort", &prompt).await;
        rank.probe_utility(1, "probe_raw_bad_queued").await;
        assert_eq!(
            rank_output_counts(name).expect("counts").read(),
            (0, 0),
            "malformed raw abort: queued rejection must not push before step"
        );
        rank.abort(&["raw-bad-abort"]).await;
        rank.probe_utility(2, "probe_raw_bad_aborted").await;
        assert_eq!(
            rank_output_counts(name).expect("counts").read(),
            (0, 0),
            "malformed raw abort: aborted rejection must push zero outputs"
        );
        assert_eq!(engine.load().num_cached_blocks, 0);
        assert_eq!(engine.load().num_kv_batches, 0);
        rank.drain_shutdown().await;

        let (mut retry_rank, retry_engine) = start_rank(step_cfg(1_000), 4_744, None).await;
        send_malformed_raw_media_add(&mut retry_rank, "raw-retry", &prompt).await;
        retry_rank.probe_utility(3, "probe_raw_retry_queued").await;
        retry_rank.abort(&["raw-retry"]).await;
        retry_rank.probe_utility(4, "probe_raw_retry_aborted").await;
        let retried = retry_rank.finish_sentinel("raw-retry", &prompt).await;
        assert_only_id(&retried, "raw-retry", "malformed raw same-id retry");
        assert!(retried.iter().all(|b| {
            b.finished_request_ids.is_empty()
                && b.outputs.iter().all(|o| {
                    o.error.is_none() && o.finish_reason != Some(EngineCoreFinishReason::Error)
                })
        }));
        assert!(retried
            .iter()
            .any(|b| b.outputs.iter().any(|o| !o.new_token_ids.is_empty())));
        assert_eq!(retry_engine.load().num_cached_blocks, 1);
        assert_eq!(retry_engine.load().num_kv_batches, 1);

        let (mut kept_rank, kept_engine) = start_rank(step_cfg(50), 4_745, None).await;
        kept_rank.abort(&["raw-bad-kept"]).await;
        send_malformed_raw_media_add(&mut kept_rank, "raw-bad-kept", &prompt).await;
        let batch = kept_rank.recv_batch().await;
        assert_eq!(batch.outputs.len(), 1);
        let out = &batch.outputs[0];
        assert_eq!(out.request_id.as_str(), "raw-bad-kept");
        assert!(out.new_token_ids.is_empty());
        assert_eq!(out.finish_reason, Some(EngineCoreFinishReason::Error));
        assert_eq!(batch.finished_request_ids, vec!["raw-bad-kept"]);
        assert_eq!(
            out.error.as_deref(),
            Some(&want_request_error(
                "validation_error",
                "raw mm_features[1].mm_position.length must be an unsigned integer",
                false,
            ))
        );
        assert_eq!(kept_engine.load().num_cached_blocks, 0);
        assert_eq!(kept_engine.load().num_kv_batches, 0);
    }
}
