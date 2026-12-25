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
        handshake::REQUEST_KIND_ADD,
        vllm::{
            logprobs::{Logprobs, PositionLogprobs, TokenLogprob},
            output::{
                DpControlMessage, DpControlOutput, EngineCoreEvent, EngineCoreEventType,
                EngineCoreFinishReason, EngineCoreOutput, EngineCoreOutputs, RequestBatchOutputs,
                StopReason, UtilityCallOutput, UtilityOutput,
            },
            stats::{PrefillStats, SchedulerStats},
        },
    },
    EngineId, Error,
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
    config::{Config, Role},
    drain::InFlight,
    engine::{Engine, GenEvent, LoadSnapshot, NewRequest, SchedEvent, SchedKind},
    kv_zmq,
    script::{self, Answer, MatchedStop},
    stated_load,
};

// zeromq queues sends and exposes no flush/linger operation. Keep both sockets
// alive briefly after the last queued output so its background writer and the
// frontend can consume it before input EOF fails the frontend's requests.
// This is best-effort transport linger, not a delivery acknowledgement; the
// process-wide drain deadline still bounds shutdown if the frontend is stuck.
const OUTPUT_LINGER: Duration = Duration::from_secs(1);

/// A gateway binds a worker's handshake at its first health probe, up to one check interval (60 s
/// by default) after start; three 30 s rounds outlive that.
const DIAL_ROUNDS: u32 = 3;

#[derive(Default)]
pub struct OutputCounts {
    batch_messages: AtomicU64,
    outputs: AtomicU64,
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

fn output_counts(name: &str) -> Arc<OutputCounts> {
    OUTPUT_COUNTS
        .get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .entry(name.to_string())
        .or_default()
        .clone()
}

pub fn rank_output_counts(name: &str) -> Option<Arc<OutputCounts>> {
    OUTPUT_COUNTS
        .get()?
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .get(name)
        .cloned()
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
        while *completed.borrow_and_update() <= round {
            if completed.changed().await.is_err() {
                return Step::Park;
            }
        }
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
        state.members == 0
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
    handshake_address: String,
}

impl Drop for Membership {
    fn drop(&mut self) {
        if self.group.leave() {
            forget_lockstep_group(&self.handshake_address, &self.group);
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

/// An add not yet handed over is not among the rank's unfinished requests, so a group with nothing
/// else to do parks with the add on its way; the connector's re-wake answers that race.
enum HandOver {
    Now(Unfinished),
    After(Duration, Arc<AtomicUsize>),
}

impl HandOver {
    fn new(delay: Duration, unfinished: &Arc<AtomicUsize>) -> Self {
        if delay.is_zero() {
            Self::Now(Unfinished::enter(unfinished))
        } else {
            Self::After(delay, unfinished.clone())
        }
    }

    async fn landed(self) -> Unfinished {
        match self {
            Self::Now(unfinished) => unfinished,
            Self::After(delay, count) => {
                tokio::time::sleep(delay).await;
                Unfinished::enter(&count)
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

    fn end<'a>(&self, finished: impl IntoIterator<Item = &'a String>) {
        if let Some(mut ids) = self.ids() {
            for request_id in finished {
                ids.remove(request_id);
            }
        }
    }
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

struct StopOnDrop(watch::Sender<bool>);

impl Drop for StopOnDrop {
    fn drop(&mut self) {
        let _ = self.0.send(true);
    }
}

async fn close_kv(kv: Option<kv_zmq::Bound>) {
    if let Some((_, bound)) = kv {
        bound.close().await;
    }
}

pub async fn serve(cfg: Arc<Config>, handshake_address: String, engine_index: u32) {
    serve_until(cfg, handshake_address, engine_index, pending()).await;
}

pub async fn serve_until(
    cfg: Arc<Config>,
    handshake_address: String,
    engine_index: u32,
    shutdown: impl Future<Output = ()> + Send + 'static,
) {
    serve_until_with_kv(cfg, handshake_address, engine_index, None, shutdown).await;
}

/// Serve one mock ZMQ EngineCore rank, optionally using a pre-bound KV-event publisher.
pub async fn serve_until_with_kv(
    cfg: Arc<Config>,
    handshake_address: String,
    engine_index: u32,
    kv: Option<(kv_zmq::KvZmqConfig, kv_zmq::BoundPublisher)>,
    shutdown: impl Future<Output = ()> + Send + 'static,
) {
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
    let group_size = cfg.zmq_lockstep.then(|| usize::from(cfg.zmq_count));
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

    let (mut input, output) = mock.split();
    let engine = cfg
        .realistic
        .then(|| Engine::spawn_named(cfg.engine_for(&name), name.clone(), true));
    let clock = engine.as_ref().map_or_else(Instant::now, Engine::clock);
    let kv_guard = kv_zmq::KvPublisherGuard::spawn(
        engine.as_ref().zip(kv_bound).map(|(e, kv)| (e.clone(), kv)),
    );

    let (out_tx, mut out_rx) = mpsc::unbounded_channel::<EngineCoreOutputs>();
    // The frontend's aborts take their own lane to the writer so that only they drop a request's
    // waiting outputs; an answer the engine ends with `Abort` keeps its tokens.
    let (abort_tx, mut abort_rx) = mpsc::unbounded_channel::<(String, EngineCoreOutputs)>();
    let (wake_tx, mut wakes) = mpsc::unbounded_channel::<u64>();
    let wake_tx = cfg.zmq_lockstep.then_some(wake_tx);
    let step = (cfg.zmq_step_ms > 0).then(|| Duration::from_millis(cfg.zmq_step_ms));
    let counts = output_counts(&name);
    let unfinished = Arc::new(AtomicUsize::new(0));
    let open = OpenRequests::of(engine.is_none());
    let going_out = {
        let (name, engine, open) = (name.clone(), engine.clone(), open.clone());
        move |message: &mut EngineCoreOutputs| {
            state_out(message, &name, engine.as_ref(), &open, clock);
        }
    };
    let next_step = {
        let going_out = going_out.clone();
        move |queue: &mut StepQueue| {
            let mut step = queue.next_step()?;
            going_out(&mut step);
            Some(step)
        }
    };
    let add_delay = Duration::from_millis(cfg.zmq_add_delay_ms);
    let mut lockstep = group_size.map(|size| {
        let group = lockstep_group(&handshake_address, size);
        Lockstep {
            _membership: Membership {
                group: group.clone(),
                handshake_address: handshake_address.clone(),
            },
            group,
            wave: 0,
            unfinished: unfinished.clone(),
        }
    });
    #[expect(
        clippy::disallowed_methods,
        reason = "the writer ends with the output and abort channels; a drain awaits it"
    )]
    let writer = tokio::spawn(async move {
        let mut output = output;
        let mut steps = step.map(|period| (StepQueue::default(), period));
        let mut next_step_at: Option<Instant> = None;
        let (mut outputs_open, mut aborts_open) = (true, true);
        while outputs_open
            || aborts_open
            || steps.as_ref().is_some_and(|(queue, _)| !queue.is_empty())
        {
            let due = async {
                match next_step_at {
                    Some(at) => tokio::time::sleep_until(at).await,
                    None => pending().await,
                }
            };
            tokio::select! {
                biased;
                () = due => {
                    let Some((queue, period)) = steps.as_mut() else {
                        continue;
                    };
                    if let Some(group) = lockstep.as_mut() {
                        // The count of forwards in flight is read before the channels are drained:
                        // a forwarder sends its terminal and only then lets the count go, so zero
                        // means the terminal is already in a channel.
                        let unfinished = group.unfinished.load(Ordering::SeqCst) > 0;
                        loop {
                            match out_rx.try_recv() {
                                Ok(EngineCoreOutputs::RequestBatch(batch)) => queue.push(batch),
                                Ok(message) => {
                                    if !push(&mut output, &counts, &message).await {
                                        return;
                                    }
                                }
                                Err(TryRecvError::Empty) => break,
                                Err(TryRecvError::Disconnected) => {
                                    outputs_open = false;
                                    break;
                                }
                            }
                        }
                        loop {
                            match abort_rx.try_recv() {
                                Ok((request_id, EngineCoreOutputs::RequestBatch(batch))) => {
                                    queue.abort(&request_id);
                                    queue.push(batch);
                                }
                                Ok((request_id, other)) => {
                                    queue.abort(&request_id);
                                    if !push(&mut output, &counts, &other).await {
                                        return;
                                    }
                                }
                                Err(TryRecvError::Empty) => break,
                                Err(TryRecvError::Disconnected) => {
                                    aborts_open = false;
                                    break;
                                }
                            }
                        }
                        let has_work = unfinished || !queue.is_empty();
                        if group.group.sync(has_work).await == Step::Park {
                            let drained = group.wave;
                            group.wave += 1;
                            counts.parked(group.wave);
                            let report = wave_complete(engine_index, drained);
                            if !push(&mut output, &counts, &report).await {
                                return;
                            }
                            next_step_at = None;
                            continue;
                        }
                        if let Some(message) = next_step(queue) {
                            if !push(&mut output, &counts, &message).await {
                                return;
                            }
                        }
                        next_step_at = Some(Instant::now() + *period);
                        continue;
                    }
                    match next_step(queue) {
                        Some(message) => {
                            if !push(&mut output, &counts, &message).await {
                                return;
                            }
                            next_step_at = Some(Instant::now() + *period);
                        }
                        None => next_step_at = None,
                    }
                }
                Some(wave) = wakes.recv(), if lockstep.is_some() => {
                    if let (Some(group), Some((_, period))) = (lockstep.as_mut(), steps.as_ref()) {
                        if wave >= group.wave {
                            group.wave = wave;
                            counts.woken(wave);
                            if next_step_at.is_none() {
                                next_step_at = Some(Instant::now() + *period);
                            }
                        } else {
                            tracing::debug!(
                                "zmq engine {engine_index} drops the start of wave {wave}, below its own {}",
                                group.wave
                            );
                        }
                    }
                }
                received = out_rx.recv(), if outputs_open => match (received, steps.as_mut()) {
                    (Some(EngineCoreOutputs::RequestBatch(batch)), Some((queue, period))) => {
                        queue.push(batch);
                        if next_step_at.is_none() {
                            next_step_at = Some(Instant::now() + *period);
                        }
                    }
                    (Some(mut message), _) => {
                        going_out(&mut message);
                        if !push(&mut output, &counts, &message).await {
                            return;
                        }
                    }
                    (None, _) => outputs_open = false,
                },
                aborted = abort_rx.recv(), if aborts_open => match (aborted, steps.as_mut()) {
                    (Some((request_id, terminal)), Some((queue, period))) => {
                        queue.abort(&request_id);
                        match terminal {
                            EngineCoreOutputs::RequestBatch(batch) => queue.push(batch),
                            other => {
                                if !push(&mut output, &counts, &other).await {
                                    return;
                                }
                            }
                        }
                        if next_step_at.is_none() {
                            next_step_at = Some(Instant::now() + *period);
                        }
                    }
                    (Some((_, mut terminal)), None) => {
                        going_out(&mut terminal);
                        if !push(&mut output, &counts, &terminal).await {
                            return;
                        }
                    }
                    (None, _) => aborts_open = false,
                },
            }
        }
        // The rank leaves its group before the linger, so the group's next
        // sync does not wait a second for it.
        drop(lockstep);
        tokio::time::sleep(OUTPUT_LINGER).await;
        drop(output);
    });

    let mut stopped = false;
    let mut forwarders = JoinSet::new();
    let mut inflight: HashMap<String, AbortHandle> = HashMap::new();
    let drained = loop {
        let inbound = tokio::select! {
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
                    None => break true,
                }
            }
        };
        match inbound {
            Ok(EngineInbound::Add(request)) if stopped => {
                let _ = out_tx.send(terminal_batch(
                    engine_index,
                    request.request_id,
                    EngineCoreFinishReason::Abort,
                ));
            }
            Ok(EngineInbound::Add(request)) => {
                inflight.retain(|_, forwarder| !forwarder.is_finished());
                let request_id = request.request_id.clone();
                let read_at = Instant::now();
                let prefill_on_engine =
                    cfg.role == Some(Role::Prefill) && cfg.prefill_engine && engine.is_some();
                if cfg.role == Some(Role::Prefill) && !prefill_on_engine {
                    open.take_in(&request_id, Some(read_at + add_delay));
                    let _ = out_tx.send(terminal_batch(
                        engine_index,
                        request_id,
                        EngineCoreFinishReason::Stop,
                    ));
                    continue;
                }
                let prompt = request.prompt_token_ids.clone().unwrap_or_default();
                let max_new = if prefill_on_engine {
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
                let hand_over = HandOver::new(add_delay, &unfinished);
                let lands = matches!(hand_over, HandOver::Now(_)).then_some(read_at);
                open.take_in(&request_id, lands);
                let land = {
                    let (open, request_id) = (open.clone(), request_id.clone());
                    move || open.land(&request_id, Instant::now())
                };
                let scripted = if prefill_on_engine {
                    None
                } else {
                    match script::take_ids(&cfg, &name, &prompt) {
                        Ok(scripted) => scripted,
                        Err(_) => {
                            open.land(&request_id, read_at + add_delay);
                            let _ = out_tx.send(terminal_batch(
                                engine_index,
                                request_id,
                                EngineCoreFinishReason::Error,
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
                        out_tx.clone(),
                        engine.clone(),
                        in_flight,
                    );
                    let forwarder = forwarders.spawn(async move {
                        let _unfinished = hand_over.landed().await;
                        land();
                        scripted.await;
                    });
                    inflight.insert(request_id, forwarder);
                    continue;
                }
                let (gen_tx, gen_rx) = mpsc::unbounded_channel::<GenEvent>();
                let cache_salt = request.cache_salt;
                let start = {
                    let (engine, request_id) = (engine.clone(), request_id.clone());
                    let (gen_delay, prefix) = (cfg.gen_delay, cfg.engine.output_prefix.clone());
                    move || match &engine {
                        Some(engine) => engine.submit_salted(
                            NewRequest {
                                request_id,
                                prompt_token_ids: prompt,
                                max_new,
                                choice: 0,
                                events: gen_tx,
                            },
                            cache_salt,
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
                    out_tx.clone(),
                    engine.clone(),
                    prefill_on_engine,
                    in_flight,
                );
                let forwarder = match hand_over {
                    HandOver::Now(unfinished) => {
                        start();
                        forwarders.spawn(async move {
                            let _unfinished = unfinished;
                            forward.await;
                        })
                    }
                    late @ HandOver::After(..) => forwarders.spawn(async move {
                        let _unfinished = late.landed().await;
                        land();
                        start();
                        forward.await;
                    }),
                };
                inflight.insert(request_id, forwarder);
            }
            Ok(EngineInbound::Abort(request_ids)) => {
                for request_id in request_ids {
                    if let Some(handle) = inflight.remove(&request_id) {
                        handle.abort();
                    }
                    let terminal = terminal_batch(
                        engine_index,
                        request_id.clone(),
                        EngineCoreFinishReason::Abort,
                    );
                    let _ = abort_tx.send((request_id, terminal));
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
                let outcome = if call.method == "reset_prefix_cache" {
                    Ok(OpaqueValue::from(true))
                } else {
                    Err(format!(
                        "Call to {} method failed: the mock engine has no such method",
                        call.method
                    ))
                };
                let _ = out_tx.send(EngineCoreOutputs::Utility(UtilityCallOutput {
                    engine_index,
                    timestamp: 0.0,
                    output: UtilityOutput::from_outcome(call.call_id, outcome),
                }));
            }
            // A handshake timeout is the mock module's read bound, not a disconnect; an idle rank
            // must keep waiting, because the process ends when its last rank does.
            Err(Error::HandshakeTimeout { .. }) => {}
            Err(error) => {
                tracing::info!("zmq engine {engine_index} input closed: {error}");
                break false;
            }
        }
    };
    if drained {
        // Keep the input alive until the writer's linger finishes: dropping it early makes the
        // frontend fail even queued final outputs.
        drop(out_tx);
        drop(abort_tx);
        if let Err(e) = writer.await {
            tracing::error!("zmq engine {engine_index} output writer panicked: {e}");
        }
    } else {
        forwarders.detach_all();
    }
    kv_guard.stop().await;
}

async fn forward_request(
    request_id: String,
    engine_index: u32,
    mut gen_rx: mpsc::UnboundedReceiver<GenEvent>,
    out_tx: mpsc::UnboundedSender<EngineCoreOutputs>,
    engine: Option<Engine>,
    prefill_only: bool,
    _in_flight: InFlight,
) {
    let mut prefill_reported = engine.is_none();
    let clock = engine.as_ref().map(Engine::clock);
    while let Some(event) = gen_rx.recv().await {
        let load = engine
            .as_ref()
            .filter(|engine| !engine.load_muted())
            .map(|engine| to_scheduler_stats(&engine.load()));
        match event {
            GenEvent::Token {
                token_id,
                prompt_tokens,
                cached_tokens,
                scheduling,
            } => {
                let prefill =
                    (!prefill_reported).then(|| prefill_stats(prompt_tokens, cached_tokens, true));
                prefill_reported = true;
                let events = clock.and_then(|clock| wire_events(scheduling, clock));
                let batch = token_batch(
                    engine_index,
                    request_id.clone(),
                    vec![token_id],
                    None,
                    load,
                    prefill,
                    events,
                );
                if out_tx.send(batch).is_err() {
                    return;
                }
            }
            GenEvent::Done {
                finish_reason,
                prompt_tokens,
                cached_tokens,
                scheduling,
                ..
            } => {
                let mut finish = map_finish(finish_reason);
                if prefill_only && finish == EngineCoreFinishReason::Length {
                    finish = EngineCoreFinishReason::Stop;
                }
                let prefill = (!prefill_reported).then(|| {
                    prefill_stats(prompt_tokens, cached_tokens, prefill_completed(finish))
                });
                let events = clock.and_then(|clock| wire_events(scheduling, clock));
                let batch = token_batch(
                    engine_index,
                    request_id,
                    Vec::new(),
                    Some(finish),
                    load,
                    prefill,
                    events,
                );
                let _ = out_tx.send(batch);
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

fn prefill_stats(prompt_tokens: u32, cached_tokens: u32, completed_prefill: bool) -> PrefillStats {
    PrefillStats {
        num_prompt_tokens: prompt_tokens,
        num_computed_tokens: if completed_prefill {
            prompt_tokens.saturating_sub(cached_tokens)
        } else {
            0
        },
        num_cached_tokens: cached_tokens,
        ..Default::default()
    }
}

fn scripted_prefill_stats(answer: &Answer, prompt_len: usize) -> PrefillStats {
    let completed_prefill =
        !answer.output_ids.is_empty() || prefill_completed(map_finish(&answer.finish_reason));
    prefill_stats(
        answer.prompt_tokens(prompt_len),
        answer.cached_tokens,
        completed_prefill,
    )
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
    out_tx: mpsc::UnboundedSender<EngineCoreOutputs>,
    engine: Option<Engine>,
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
    let prefill = scripted_prefill_stats(&answer, prompt_len);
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
            .map(|engine| to_scheduler_stats(&engine.load()));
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
        let (finish_reason, stop_reason) = if frame.last {
            (
                Some(map_finish(&answer.finish_reason)),
                answer.matched_stop.as_ref().map(|stop| match stop {
                    MatchedStop::Token(id) => StopReason::TokenId(*id),
                    MatchedStop::Text(text) => StopReason::Text(text.clone()),
                }),
            )
        } else {
            (None, None)
        };
        let batch = EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
            engine_index,
            outputs: vec![EngineCoreOutput {
                request_id: request_id.clone().into(),
                new_token_ids: frame.ids,
                new_logprobs,
                finish_reason,
                stop_reason,
                prefill_stats: (n == 0).then(|| prefill.clone()),
                ..Default::default()
            }],
            scheduler_stats: load,
            finished_requests: frame.last.then(|| BTreeSet::from([request_id.clone()])),
            ..Default::default()
        });
        if out_tx.send(batch).is_err() {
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

fn token_batch(
    engine_index: u32,
    request_id: String,
    new_token_ids: Vec<u32>,
    finish_reason: Option<EngineCoreFinishReason>,
    scheduler_stats: Option<SchedulerStats>,
    prefill_stats: Option<PrefillStats>,
    events: Option<Vec<EngineCoreEvent>>,
) -> EngineCoreOutputs {
    let finished_requests = finish_reason.map(|_| BTreeSet::from([request_id.clone()]));
    EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
        engine_index,
        outputs: vec![EngineCoreOutput {
            request_id: request_id.into(),
            new_token_ids,
            finish_reason,
            events,
            prefill_stats,
            ..Default::default()
        }],
        scheduler_stats,
        finished_requests,
        ..Default::default()
    })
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

struct Pending {
    output: Option<EngineCoreOutput>,
    finished: bool,
}

#[derive(Default)]
struct StepQueue {
    waiting: HashMap<String, VecDeque<Pending>>,
    order: Vec<String>,
    header: RequestBatchOutputs,
}

impl StepQueue {
    fn push(&mut self, batch: RequestBatchOutputs) {
        let finished = batch.finished_requests.unwrap_or_default();
        let mut named = BTreeSet::new();
        for output in batch.outputs {
            let done = finished.contains(output.request_id.as_str());
            named.insert(String::from(&output.request_id));
            self.queue_of(String::from(&output.request_id))
                .push_back(Pending {
                    output: Some(output),
                    finished: done,
                });
        }
        for request_id in finished.into_iter().filter(|id| !named.contains(id)) {
            self.queue_of(request_id).push_back(Pending {
                output: None,
                finished: true,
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
        if let Some(queue) = self.waiting.get_mut(request_id) {
            queue.clear();
        }
    }

    fn queue_of(&mut self, request_id: String) -> &mut VecDeque<Pending> {
        if !self.waiting.contains_key(&request_id) {
            self.order.push(request_id.clone());
        }
        self.waiting.entry(request_id).or_default()
    }

    fn next_step(&mut self) -> Option<EngineCoreOutputs> {
        if self.order.is_empty() {
            return None;
        }
        let mut outputs = Vec::with_capacity(self.order.len());
        let mut finished = BTreeSet::new();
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
            if pending.finished {
                finished.insert(request_id.clone());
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
        Some(EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
            outputs,
            finished_requests: (!finished.is_empty()).then_some(finished),
            ..header
        }))
    }
}

fn terminal_batch(
    engine_index: u32,
    request_id: String,
    finish_reason: EngineCoreFinishReason,
) -> EngineCoreOutputs {
    token_batch(
        engine_index,
        request_id,
        Vec::new(),
        Some(finish_reason),
        None,
        None,
        None,
    )
}

fn to_scheduler_stats(snapshot: &LoadSnapshot) -> SchedulerStats {
    SchedulerStats {
        num_running_reqs: snapshot.num_running_reqs.max(0) as u64,
        num_waiting_reqs: snapshot.num_waiting_reqs.max(0) as u64,
        kv_cache_usage: snapshot.token_usage,
        ..Default::default()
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
    if let Some(finished) = &batch.finished_requests {
        open.end(finished);
    }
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
    stated.overlay(0, &mut snapshot, Vec::new);
    Some(to_scheduler_stats(&snapshot))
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
                request::{EngineCoreRequest, EngineCoreRequestType},
                sampling::EngineCoreSamplingParams,
                VllmProtocol,
            },
            EngineProtocol,
        },
        transport::{run_output_loop, send_message},
        EngineCoreClient,
    };
    use futures::StreamExt;
    use smg_grpc_client::vllm_proto::{self as vllm, vllm_engine_client::VllmEngineClient};
    use tokio::io::AsyncReadExt;
    use tonic::transport::Channel;

    use super::*;
    use crate::{
        config::SchedulerWire,
        engine::{fleet_engines, EngineParams, TimingModel},
        grpc,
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
        token_batch(0, request_id.to_string(), ids, finish, stats, None, None)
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
        assert_eq!(
            second.finished_requests,
            Some(BTreeSet::from(["a".to_string()]))
        );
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
        let abort = Some(EngineCoreFinishReason::Abort);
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
        queue.push(batch("a", Vec::new(), abort, None));
        assert_eq!(step(&mut queue), Some((1, 0.5)), "`b` alone is open");
        assert_eq!(open.count(), 0);
        open.take_in("c", now);
        queue.push(batch("c", vec![5], None, None));
        queue.push(batch("c", vec![6], None, None));
        assert_eq!(step(&mut queue), Some((1, 0.5)));
        queue.abort("c");
        queue.push(batch("c", Vec::new(), abort, None));
        assert_eq!(step(&mut queue), Some((1, 0.5)), "its acknowledgement");
        open.take_in("d", None);
        queue.push(batch("d", Vec::new(), abort, None));
        assert_eq!(step(&mut queue), Some((0, 0.5)));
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
        queue.push(batch(
            "a",
            Vec::new(),
            Some(EngineCoreFinishReason::Abort),
            None,
        ));
        let first = step_of(&mut queue);
        assert_eq!(requests(&first), ["a", "b"]);
        assert_eq!(
            first.outputs[0].finish_reason,
            Some(EngineCoreFinishReason::Abort)
        );
        assert!(
            first.outputs[0].new_token_ids.is_empty(),
            "the waiting tokens are gone"
        );
        assert_eq!(
            first.finished_requests,
            Some(BTreeSet::from(["a".to_string()]))
        );
        assert!(
            queue.next_step().is_none(),
            "nothing of a's is left behind the abort"
        );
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

        async fn send(client: &mut VllmClient, id: &str, prompt: &[u32], max_tokens: u32) {
            let req = vllm::GenerateRequest {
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
            };
            let mut stream = client.generate(req).await.expect("generate").into_inner();
            while stream.message().await.expect("frame").is_some() {}
        }

        async fn generate(&mut self, id: &str, prompt: &[u32], max_tokens: u32) {
            Self::send(&mut self.client, id, prompt, max_tokens).await;
        }

        async fn prefill_throughput(&mut self) -> Option<f64> {
            let loads = self
                .client
                .get_loads(vllm::GetLoadsRequest::default())
                .await
                .expect("get_loads")
                .into_inner();
            assert_eq!(loads.loads.len(), 1);
            loads.loads[0].prefill_throughput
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

    #[tokio::test]
    async fn a_servicer_publishes_modeled_prefill_throughput_with_and_without_request_overhead() {
        let prompt: Vec<u32> = (1..=800).collect();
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
            servicer
                .generate(&format!("ov-{index}-1"), &prompt, 2)
                .await;
            assert_eq!(
                servicer.prefill_throughput().await,
                None,
                "overhead={overhead_ms}: one sample must not publish prefill_throughput"
            );
            servicer
                .generate(&format!("ov-{index}-2"), &prompt, 2)
                .await;
            let rate = servicer
                .prefill_throughput()
                .await
                .unwrap_or_else(|| panic!("overhead={overhead_ms}: expected prefill_throughput"));
            servicer.shutdown().await;
            assert!(
                (4_000.0..=12_000.0).contains(&rate),
                "overhead={overhead_ms}: rate {rate} outside [4000, 12000] around modeled 8000"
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
        let prompt: Vec<u32> = (1..=800).collect();
        let mut on = ServicerRank::start(prefill_engine_cfg(false, 8_000.0), 4_330).await;
        on.generate("pe-srv-1", &prompt, 1).await;
        assert_eq!(on.prefill_throughput().await, None);
        on.generate("pe-srv-2", &prompt, 1).await;
        let rate = on
            .prefill_throughput()
            .await
            .expect("prefill_throughput after two prefill-engine requests");
        on.shutdown().await;
        assert!(
            (4_000.0..=12_000.0).contains(&rate),
            "rate {rate} outside [4000, 12000] around modeled 8000"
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
        assert_eq!(aborted[0].prefill_stats, Some(want_prefill(40, 0, 0)));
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
        for (ids, prompt, cached, finish, (p, c, h)) in [
            (&[20][..], None, 0, "stop", (10, 10, 0)),
            (&[20], None, 4, "stop", (10, 6, 4)),
            (&[20], None, 10, "stop", (10, 0, 10)),
            (&[20], None, 25, "stop", (10, 0, 25)),
            (&[20], Some(100), 40, "stop", (100, 60, 40)),
            (&[20], None, 4, "abort", (10, 6, 4)),
            (&[], None, 4, "stop", (10, 6, 4)),
            (&[], None, 4, "abort", (10, 0, 4)),
            (&[], None, 4, "error", (10, 0, 4)),
        ] {
            let answer = scripted_answer(ids, prompt, cached, finish).answer;
            assert_eq!(scripted_prefill_stats(&answer, 10), want_prefill(p, c, h));
        }
        let zero_chunks = Answer::parse(&serde_json::json!({
            "output_text": "", "chunks": [0, 0], "finish_reason": "abort",
        }))
        .expect("script")
        .answer;
        assert_eq!(
            scripted_prefill_stats(&zero_chunks, 10),
            want_prefill(10, 0, 0)
        );
    }

    #[tokio::test]
    async fn a_scripted_rank_reports_computed_prompt_tokens_once_over_zmq() {
        use EngineCoreFinishReason as F;
        let mut cfg = test_config();
        cfg.realistic = false;
        let rank = RunningRank::start(cfg, 4_308).await;
        for (i, (ids, prompt, cached, reason, frames, finish, (p, c, h))) in [
            (&[20, 21][..], Some(10), 4, "abort", 2, F::Abort, (10, 6, 4)),
            (&[], None, 1, "abort", 1, F::Abort, (3, 0, 1)),
            (&[], None, 1, "error", 1, F::Error, (3, 0, 1)),
            (&[], None, 1, "stop", 1, F::Stop, (3, 2, 1)),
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
            let want = want_prefill(p, c, h);
            assert_eq!(
                (out.len(), tokens.as_slice(), out[0].prefill_stats.as_ref()),
                (frames, ids, Some(&want))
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
        let bootstrap_port = std::net::TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let index: u16 = 219;
        let mut cfg = test_config();
        cfg.role = Some(Role::Prefill);
        cfg.grpc_count = 2;
        cfg.bootstrap_base_port = Some(bootstrap_port - 2 - index);
        #[expect(
            clippy::disallowed_methods,
            reason = "serve loops until the test drops its handles"
        )]
        let _engine = tokio::spawn(serve(Arc::new(cfg), handshake.clone(), u32::from(index)));

        let transport = connect_handshake(&handshake, 1, &input, &output, Duration::from_secs(10))
            .await
            .expect("frontend handshake");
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
    async fn an_aborted_prefill_engine_zmq_request_ends_with_abort_and_clears_engine_load() {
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
            let batch = tokio::time::timeout(Duration::from_secs(5), batches.recv())
                .await
                .expect("abort batch")
                .expect("open")
                .expect("batch");
            assert_aborted(batch, id, None);
            if !running {
                engine.resume();
            }
            wait_drained(&engine).await;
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
        assert_aborted(eng_batch, "pe-engine-abort", Some(want_prefill(40, 0, 0)));
        wait_drained(&engine).await;
        assert!(batches.try_recv().is_err(), "no extra terminal output");

        output_task.abort();
        let _ = stop.send(true);
        tasks.iter().for_each(tokio::task::JoinHandle::abort);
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
            assert_eq!(batch.finished_request_ids.len(), 1, "the one answer");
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
        let tasks = indices
            .iter()
            .map(|&index| {
                let mut stopped = stop_rx.clone();
                #[expect(
                    clippy::disallowed_methods,
                    reason = "callers signal shutdown and abort every rank before returning"
                )]
                tokio::spawn(serve_until(
                    cfg.clone(),
                    handshake.to_string(),
                    index,
                    async move {
                        let _ = stopped.wait_for(|done| *done).await;
                    },
                ))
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
        #[expect(
            clippy::disallowed_methods,
            reason = "test stops and joins the worker task"
        )]
        let rank = tokio::spawn(serve_until(
            Arc::new(rank1_cfg),
            hs2.clone(),
            1,
            async move {
                let _ = stop_rx.await;
            },
        ));
        let transport = connect_handshake(&hs2, 1, &input, &output, Duration::from_secs(10))
            .await
            .expect("valid KV config completes handshake");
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
                    #[expect(
                        clippy::disallowed_methods,
                        reason = "test stops and joins the rank task"
                    )]
                    let rank = tokio::spawn(serve_until_with_kv(
                        Arc::new(cfg),
                        hs.clone(),
                        engine_index,
                        kv,
                        async move {
                            let _ = stop_rx.await;
                        },
                    ));
                    let transport =
                        connect_handshake(&hs, 1, &input, &output, Duration::from_secs(10))
                            .await
                            .expect("handshake succeeds");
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
        for (rank_idx, cfg) in [
            (0u32, mixed_wildcard_v4.clone()),
            (1u32, mixed_explicit.clone()),
        ] {
            let (stop_tx, stop_rx) = oneshot::channel::<()>();
            mix_stops.push(stop_tx);
            let hs_rank = lo_hs.clone();
            #[expect(
                clippy::disallowed_methods,
                reason = "test stops and joins both sibling rank tasks"
            )]
            let task = tokio::spawn(serve_until(Arc::new(cfg), hs_rank, rank_idx, async move {
                let _ = stop_rx.await;
            }));
            mix_ranks.push(task);
        }
        let mix_transport =
            connect_handshake(&lo_hs, 2, &mix_in, &mix_out, Duration::from_secs(10))
                .await
                .expect("mixed wildcard + concrete loopback sibling handshake succeeds");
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

        let non_lo_hs = format!("tcp://0.0.0.0:{}", kv_zmq::alloc_non_ephemeral_port(1));
        assert!(
            handshake_kv_on(Some(non_lo_hs.clone()), mixed_wildcard_v4, 0, None)
                .await
                .is_none(),
            "wildcard TCP handshake omits wildcard 0.0.0.0 kv_events_config"
        );
        let hs_non_lo_concrete = handshake_kv_on(Some(non_lo_hs), mixed_explicit.clone(), 0, None)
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
            #[expect(
                clippy::disallowed_methods,
                reason = "test stops and joins the rank task"
            )]
            let rank = tokio::spawn(serve_until_with_kv(
                Arc::new(cfg),
                hs.clone(),
                engine_index,
                Some((kv_cfg, bound)),
                async move {
                    let _ = stop_rx.await;
                },
            ));
            let transport = connect_handshake(&hs, 1, &input, &output, Duration::from_secs(10))
                .await
                .expect("handshake");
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
            #[expect(
                clippy::disallowed_methods,
                reason = "test stops and joins the rank task"
            )]
            let rank = tokio::spawn(async move {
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
            let mut transport = connect_handshake(
                &format!(
                    "ipc://{}",
                    dir.path().join(format!("hs-{idx}.sock")).display()
                ),
                1,
                &input,
                &output,
                Duration::from_secs(10),
            )
            .await
            .expect("handshake");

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
        .unwrap_or_else(|_| panic!("{name} did not come to rest after {parks} park(s)"))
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
            handshake_address: address.to_string(),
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

    #[tokio::test]
    async fn a_rank_joining_while_the_last_set_ends_gets_a_group_of_its_own() {
        let address = "lockstep-registry-overlapping-waves";
        let old = lockstep_group(address, 2);
        let membership = |group: &Arc<LockstepGroup>| Membership {
            group: group.clone(),
            handshake_address: address.to_string(),
        };
        let (first_rank, second_rank) = (membership(&old), membership(&old));
        drop(first_rank);
        let new = lockstep_group(address, 2);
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
            handshake_address: address.to_string(),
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
}
