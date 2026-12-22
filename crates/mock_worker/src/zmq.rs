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
                DpControlMessage, DpControlOutput, EngineCoreFinishReason, EngineCoreOutput,
                EngineCoreOutputs, RequestBatchOutputs, StopReason, UtilityCallOutput,
                UtilityOutput,
            },
            stats::{PrefillStats, SchedulerStats},
        },
    },
    EngineId, Error,
};
use tokio::{
    sync::{
        mpsc::{self, error::TryRecvError},
        oneshot, watch,
    },
    task::{AbortHandle, JoinSet},
    time::Instant,
};

use crate::{
    bootstrap::{accept_and_close, bind},
    config::{Config, Role},
    drain::InFlight,
    engine::{Engine, GenEvent, LoadSnapshot, NewRequest},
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

/// Stops a spawned KV-event publisher cleanly via `stop`, or aborts it on drop.
struct AbortOnDrop(
    Option<oneshot::Sender<()>>,
    Option<tokio::task::JoinHandle<()>>,
);

impl AbortOnDrop {
    async fn stop(&mut self) {
        if let Some(stop) = self.0.take() {
            let _ = stop.send(());
        }
        if let Some(handle) = self.1.as_mut() {
            let _ = handle.await;
            self.1 = None;
        }
    }
}

impl Drop for AbortOnDrop {
    fn drop(&mut self) {
        if let Some(handle) = self.1.take() {
            handle.abort();
        }
    }
}

type BoundKv = (kv_zmq::KvZmqConfig, kv_zmq::BoundPublisher);

async fn close_kv(kv: Option<BoundKv>) {
    if let Some((_, bound)) = kv {
        bound.close().await;
    }
}

async fn bind_kv(cfg: &Config, rank: u32, kv: Option<BoundKv>) -> Result<Option<BoundKv>, String> {
    let active = cfg.realistic && cfg.engine.prefix_cache;
    if let Some((kv_cfg, bound)) = kv {
        if !active {
            tracing::warn!("zmq engine {rank}: ignoring pre-bound KV publisher");
            bound.close().await;
            return Ok(None);
        }
        let valid = match kv_cfg.dp_rank {
            Some(r) => u32::try_from(r) == Ok(rank),
            None => rank == 0 && cfg.zmq_count <= 1,
        };
        if !valid {
            bound.close().await;
            return Err(format!(
                "pre-bound KV dp_rank {:?} != {rank}",
                kv_cfg.dp_rank
            ));
        }
        return Ok(Some((kv_cfg, bound)));
    }
    cfg.check_kv_zmq_ports()?;
    if !active || cfg.kv_events_zmq_base_port.is_none() {
        return Ok(None);
    }
    let grpc = cfg.grpc_count.checked_mul(cfg.grpc_dp_size.max(1));
    let kv_cfg = u16::try_from(rank)
        .ok()
        .and_then(|r| cfg.kv_zmq_for(grpc?.checked_add(r)?, i32::from(r)))
        .ok_or("kv-events ZMQ port range overflows u16")?;
    let bound = kv_zmq::bind(&kv_cfg).await?;
    Ok(Some((kv_cfg, bound)))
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

/// Companion to [`serve_until`] accepting a pre-bound ZMQ KV-event publisher
/// (such as [`kv_zmq::bind_ephemeral`]) so its concrete endpoints are advertised
/// in `EngineCoreReadyResponse.kv_events_config`.
pub async fn serve_until_with_kv(
    cfg: Arc<Config>,
    handshake_address: String,
    engine_index: u32,
    kv: Option<(kv_zmq::KvZmqConfig, kv_zmq::BoundPublisher)>,
    shutdown: impl Future<Output = ()> + Send + 'static,
) {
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
    // Validate and bind the ZMQ KV publisher before registering or handshaking so
    // ready_response carries concrete endpoints and bad configs abort startup cleanly.
    let kv_pub = match bind_kv(&cfg, engine_index, kv).await {
        Ok(kv_pub) => kv_pub,
        Err(e) => {
            tracing::error!("zmq engine {engine_index}: {e}");
            return;
        }
    };
    let _stated = stated_load::register(&name, 1);
    script::register(&name);
    let mut ready = default_ready_response();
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
            close_kv(kv_pub).await;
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

    ready.kv_events_config = kv_pub.as_ref().map(|(c, b)| b.handshake_config(c));
    let mut shutdown = pin!(shutdown);
    for round in 1..=DIAL_ROUNDS {
        let waited = tokio::select! {
            waited = wait_for_endpoint(&handshake_address) => waited,
            () = &mut shutdown => {
                tracing::info!(
                    "zmq engine {engine_index}: stopping before the frontend bound {handshake_address}"
                );
                close_kv(kv_pub).await;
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
                close_kv(kv_pub).await;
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
            close_kv(kv_pub).await;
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
                close_kv(kv_pub).await;
                return;
            }
        },
    };
    tracing::info!("zmq mock engine {engine_index} connected to {handshake_address}");

    let (mut input, output) = mock.split();
    let engine = cfg
        .realistic
        .then(|| Engine::spawn_named(cfg.engine_for(&name), name.clone(), true));
    let publisher = engine.as_ref().zip(kv_pub).map(|(e, (kv, bound))| {
        let (stop, stopped) = oneshot::channel();
        #[expect(clippy::disallowed_methods, reason = "stopped on exit")]
        let handle = tokio::spawn(kv_zmq::run_until(e.clone(), kv, bound, async move {
            let _ = stopped.await;
        }));
        AbortOnDrop(Some(stop), Some(handle))
    });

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
        move |message: &mut EngineCoreOutputs| state_out(message, &name, engine.as_ref(), &open)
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
                if cfg.role == Some(Role::Prefill) {
                    open.take_in(&request_id, Some(read_at + add_delay));
                    let _ = out_tx.send(terminal_batch(
                        engine_index,
                        request_id,
                        EngineCoreFinishReason::Stop,
                    ));
                    continue;
                }
                let prompt = request.prompt_token_ids.clone().unwrap_or_default();
                let max_new = request
                    .sampling_params
                    .as_ref()
                    .map(|params| params.max_tokens)
                    .filter(|&max| max > 0)
                    .unwrap_or(cfg.output_tokens);

                let in_flight = InFlight::enter();
                let hand_over = HandOver::new(add_delay, &unfinished);
                let lands = matches!(hand_over, HandOver::Now(_)).then_some(read_at);
                open.take_in(&request_id, lands);
                let land = {
                    let (open, request_id) = (open.clone(), request_id.clone());
                    move || open.land(&request_id, Instant::now())
                };
                let scripted = match script::take_ids(&cfg, &name, &prompt) {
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
                let start = {
                    let (engine, request_id) = (engine.clone(), request_id.clone());
                    let (gen_delay, prefix) = (cfg.gen_delay, cfg.engine.output_prefix.clone());
                    move || match &engine {
                        Some(engine) => engine.submit(NewRequest {
                            request_id,
                            prompt_token_ids: prompt,
                            max_new,
                            choice: 0,
                            events: gen_tx,
                        }),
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
        // The input closed with forwarders still running: they finish on their
        // own (their outputs go nowhere once the writer fails).
        forwarders.detach_all();
    }
    if let Some(mut publisher) = publisher {
        publisher.stop().await;
    }
}

async fn forward_request(
    request_id: String,
    engine_index: u32,
    mut gen_rx: mpsc::UnboundedReceiver<GenEvent>,
    out_tx: mpsc::UnboundedSender<EngineCoreOutputs>,
    engine: Option<Engine>,
    _in_flight: InFlight,
) {
    while let Some(event) = gen_rx.recv().await {
        let load = engine
            .as_ref()
            .filter(|engine| !engine.load_muted())
            .map(|engine| to_scheduler_stats(&engine.load()));
        match event {
            GenEvent::Token { token_id, .. } => {
                let batch =
                    token_batch(engine_index, request_id.clone(), vec![token_id], None, load);
                if out_tx.send(batch).is_err() {
                    return;
                }
            }
            GenEvent::Done { finish_reason, .. } => {
                let batch = token_batch(
                    engine_index,
                    request_id,
                    Vec::new(),
                    Some(map_finish(finish_reason)),
                    load,
                );
                let _ = out_tx.send(batch);
                return;
            }
        }
    }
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
    let prompt_tokens = answer.prompt_tokens(prompt_len);
    let prefill = PrefillStats {
        num_prompt_tokens: prompt_tokens,
        num_computed_tokens: prompt_tokens,
        num_cached_tokens: answer.cached_tokens,
        ..Default::default()
    };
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
    });
}

fn token_batch(
    engine_index: u32,
    request_id: String,
    new_token_ids: Vec<u32>,
    finish_reason: Option<EngineCoreFinishReason>,
    scheduler_stats: Option<SchedulerStats>,
) -> EngineCoreOutputs {
    let finished_requests = finish_reason.map(|_| BTreeSet::from([request_id.clone()]));
    EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
        engine_index,
        outputs: vec![EngineCoreOutput {
            request_id: request_id.into(),
            new_token_ids,
            finish_reason,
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
        self.header.timestamp = batch.timestamp;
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
        self.header.timestamp = header.timestamp;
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

fn state_out(
    message: &mut EngineCoreOutputs,
    name: &str,
    engine: Option<&Engine>,
    open: &OpenRequests,
) {
    let EngineCoreOutputs::RequestBatch(batch) = message else {
        return;
    };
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

    use engine_zmq_client::{
        connect_handshake,
        protocol::{
            handshake::EngineCoreReadyResponse,
            vllm::{
                request::{EngineCoreRequest, EngineCoreRequestType},
                VllmProtocol,
            },
            EngineProtocol,
        },
        transport::{run_output_loop, send_message},
        EngineCoreClient,
    };
    use futures::StreamExt;
    use tokio::io::AsyncReadExt;

    use super::*;
    use crate::engine::{fleet_engines, EngineParams};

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
        token_batch(0, request_id.to_string(), ids, finish, stats)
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
        let step = |queue: &mut StepQueue| {
            let mut out = queue.next_step().expect("a step");
            state_out(&mut out, name, None, &open);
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
        counts.pushed(&token_batch(0, "a".to_string(), vec![4], None, None));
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
    async fn a_vllm_servicer_derives_running_window_block_size_and_per_rank_kv_capacity_from_mock_ranks(
    ) {
        use engine_servicer::{
            ServicerConfig, VllmModelInfo, VllmServicerConfig, VllmServicerServer,
        };
        use smg_grpc_client::vllm_proto::{self as vllm, vllm_engine_client::VllmEngineClient};
        use tonic::transport::Channel;

        let dir = tempfile::tempdir().expect("tempdir");
        let ipc_base = format!("ipc://{}", dir.path().join("engine").display());
        let handshake = format!("ipc://{}", dir.path().join("hs.sock").display());
        let mut servicer = ServicerConfig::new("127.0.0.1:0", &ipc_base, &handshake);
        servicer.engine_count = 2;
        let server = VllmServicerServer::start(VllmServicerConfig {
            servicer,
            model: VllmModelInfo {
                model_path: "mock-model".to_string(),
                data_parallel_size: 2,
                ..Default::default()
            },
            parallel_config: Default::default(),
            media_processor: None,
        })
        .expect("vllm servicer starts");

        let cfg = Arc::new(Config {
            context_length: 8_192,
            engine: EngineParams {
                max_running: 160,
                block_size: 64,
                kv_capacity_tokens: 131_072,
                ..EngineParams::default()
            },
            worker_kv_tokens: [("zmq:4228".to_string(), 65_536)].into(),
            ..test_config()
        });
        let (stop_tx, tasks) = spawn_ranks(cfg, &handshake, &[4_228, 4_229]);

        let deadline = Instant::now() + Duration::from_secs(10);
        while !server.engine_ready() {
            assert!(
                Instant::now() < deadline,
                "servicer did not complete handshake: {:?}",
                server.last_error()
            );
            tokio::time::sleep(Duration::from_millis(20)).await;
        }

        let channel = Channel::from_shared(format!("http://{}", server.address()))
            .expect("grpc uri")
            .timeout(Duration::from_secs(10))
            .connect()
            .await
            .expect("grpc connect");
        let mut client = VllmEngineClient::new(channel);
        let model = client
            .get_model_info(vllm::GetModelInfoRequest::default())
            .await
            .expect("get_model_info")
            .into_inner();
        assert_eq!(model.max_context_length, 8_192);
        let info = client
            .get_server_info(vllm::GetServerInfoRequest::default())
            .await
            .expect("get_server_info")
            .into_inner();
        assert_eq!((info.max_num_seqs, info.block_size), (160, 64));

        let loads = client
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

        let _ = stop_tx.send(true);
        for task in tasks {
            task.abort();
        }
        server.stop(Duration::from_secs(5)).expect("clean stop");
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

    #[tokio::test]
    async fn handshake_reports_kv_events_config_when_configured_and_none_otherwise() {
        use engine_servicer::kv_wire::WireBatch;
        use zeromq::{
            prelude::{Socket, SocketRecv, SocketSend},
            DealerSocket, ZmqMessage,
        };

        // 1. Unconfigured rank leaves kv_events_config None.
        let dir = tempfile::tempdir().unwrap();
        let ep = |name: &str| format!("ipc://{}", dir.path().join(name).display());
        let (hs0, in0, out0) = (ep("hs0.sock"), ep("in0.sock"), ep("out0.sock"));
        let (stop0, mut stopped0) = watch::channel(false);
        #[expect(
            clippy::disallowed_methods,
            reason = "test rank exits when stop0 fires"
        )]
        let rank_unconfigured = tokio::spawn(serve_until(
            Arc::new(test_config()),
            hs0.clone(),
            0,
            async move {
                let _ = stopped0.wait_for(|v| *v).await;
            },
        ));
        let transport0 = connect_handshake(&hs0, 1, &in0, &out0, Duration::from_secs(10))
            .await
            .expect("unconfigured handshake");
        let client0 = EngineCoreClient::new(transport0);
        assert!(client0.engines()[0]
            .ready_response
            .kv_events_config
            .is_none());
        let _ = stop0.send(true);
        drop(client0);
        rank_unconfigured.await.expect("unconfigured rank exits");

        // 2. Two ranks with pre-bound ephemeral publishers report distinct
        // concrete kv_events_config and serve batches from the advertised port.
        let (hs1, in1, out1) = (ep("hs1.sock"), ep("in1.sock"), ep("out1.sock"));
        let mut fast_cfg = test_config();
        fast_cfg.zmq_count = 2;
        fast_cfg.engine.timing = crate::engine::TimingModel::Linear {
            prefill_tps: 1e9,
            decode_base_ms: 0.0,
            decode_per_req_ms: 0.0,
        };
        let fast_cfg = Arc::new(fast_cfg);
        let (stop1, stopped1) = watch::channel(false);
        let mut expected = Vec::new();
        let mut tasks = Vec::new();
        for rank in 0..2u32 {
            let bound = kv_zmq::bind_ephemeral(true).await.expect("ephemeral bind");
            expected.push((
                bound.endpoint().to_string(),
                bound.replay_endpoint().expect("replay").to_string(),
            ));
            let kv_cfg = kv_zmq::KvZmqConfig {
                topic: "kv".to_string(),
                dp_rank: Some(rank as i32),
                ..kv_zmq::KvZmqConfig::default()
            };
            let mut rx = stopped1.clone();
            #[expect(
                clippy::disallowed_methods,
                reason = "test ranks exit when stop1 fires"
            )]
            tasks.push(tokio::spawn(serve_until_with_kv(
                fast_cfg.clone(),
                hs1.clone(),
                rank,
                Some((kv_cfg, bound)),
                async move {
                    let _ = rx.wait_for(|v| *v).await;
                },
            )));
        }
        let transport1 = connect_handshake(&hs1, 2, &in1, &out1, Duration::from_secs(10))
            .await
            .expect("ephemeral kv handshake");
        let client1 = EngineCoreClient::new(transport1);
        for (rank, (expected_ep, expected_replay)) in expected.iter().enumerate() {
            let engine = client1
                .engines()
                .iter()
                .find(|e| e.engine_id.engine_index() == Some(rank as u32))
                .expect("connected rank");
            let kv = engine
                .ready_response
                .kv_events_config
                .as_ref()
                .expect("kv_events_config populated");
            assert!(kv.enable_kv_cache_events);
            assert_eq!(kv.publisher, "zmq");
            assert_eq!(kv.endpoint, *expected_ep);
            assert_eq!(
                kv.replay_endpoint.as_deref(),
                Some(expected_replay.as_str())
            );
            assert_eq!(kv.topic, "kv");
            assert_eq!(kv.buffer_steps, 10_000);
        }
        assert_ne!(expected[0].0, expected[1].0);
        assert_ne!(expected[0].1, expected[1].1);

        let mut dealer = DealerSocket::new();
        dealer
            .connect(&expected[1].1)
            .await
            .expect("dealer connects to advertised replay");
        let mut request = ZmqMessage::from(Vec::new());
        request.push_back(0u64.to_be_bytes().to_vec().into());
        dealer.send(request.clone()).await.expect("probe request");
        let probe = tokio::time::timeout(Duration::from_secs(5), dealer.recv())
            .await
            .expect("probe before timeout")
            .expect("probe reply");
        assert_eq!(probe.get(2).map(|f| f.as_ref()), Some(&[0xffu8; 8][..]));

        let mut stream = client1
            .submit(EngineCoreRequest {
                request_id: "kv-r1".to_string(),
                prompt_token_ids: Some((0..32).collect()),
                data_parallel_rank: Some(1),
                ..Default::default()
            })
            .await
            .expect("submit to rank 1");
        while let Some(item) = stream.next().await {
            if item.expect("output ok").finished() {
                break;
            }
        }
        let first = tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                dealer.send(request.clone()).await.expect("replay request");
                let reply = dealer.recv().await.expect("reply");
                if reply.get(2).map(|f| f.as_ref()) != Some(&[0xffu8; 8][..]) {
                    break reply;
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("replay batch before timeout");
        let wire: WireBatch =
            rmp_serde::from_slice(first.get(3).expect("payload")).expect("decodes");
        assert_eq!(wire.dp_rank, Some(1));
        assert!(!wire.events.is_empty());
        let _ = stop1.send(true);
        drop(client1);
        for task in tasks {
            task.await.expect("rank exits");
        }

        // 3. Config-driven serve_until binds before handshake and advertises
        // concrete non-zero endpoints.
        let (hs2, in2, out2) = (ep("hs2.sock"), ep("in2.sock"), ep("out2.sock"));
        let pub_guard = std::net::TcpListener::bind("127.0.0.1:0").expect("pub port");
        let replay_guard = std::net::TcpListener::bind("127.0.0.1:0").expect("replay port");
        let pub_port = pub_guard.local_addr().expect("pub addr").port();
        let replay_port = replay_guard.local_addr().expect("replay addr").port();
        drop((pub_guard, replay_guard));
        let mut cfg2 = test_config();
        cfg2.kv_events_zmq_base_port = Some(pub_port);
        cfg2.kv_events_zmq_replay_base_port = Some(replay_port);
        cfg2.kv_events_topic = "cfg-kv".to_string();
        let (stop2, mut stopped2) = watch::channel(false);
        #[expect(
            clippy::disallowed_methods,
            reason = "test rank exits when stop2 fires"
        )]
        let rank_cfg = tokio::spawn(serve_until(Arc::new(cfg2), hs2.clone(), 0, async move {
            let _ = stopped2.wait_for(|v| *v).await;
        }));
        let transport2 = connect_handshake(&hs2, 1, &in2, &out2, Duration::from_secs(10))
            .await
            .expect("config-driven kv handshake");
        let client2 = EngineCoreClient::new(transport2);
        let kv2 = client2.engines()[0]
            .ready_response
            .kv_events_config
            .as_ref()
            .expect("config-driven kv_events_config");
        assert!(kv2.enable_kv_cache_events);
        assert_eq!(kv2.publisher, "zmq");
        assert_eq!(kv2.topic, "cfg-kv");
        assert_eq!(kv2.endpoint, format!("tcp://127.0.0.1:{pub_port}"));
        assert_eq!(
            kv2.replay_endpoint.as_deref(),
            Some(format!("tcp://127.0.0.1:{replay_port}").as_str())
        );
        let _ = stop2.send(true);
        drop(client2);
        rank_cfg.await.expect("config rank exits");
    }

    #[tokio::test]
    async fn serve_until_releases_kv_zmq_ports_on_shutdown_for_immediate_rebind() {
        use engine_servicer::kv_wire::WireBatch;
        use tokio::net::TcpListener;
        use zeromq::{
            prelude::{Socket, SocketRecv, SocketSend},
            DealerSocket, ZmqMessage,
        };

        let seed = 28_000 + (u16::try_from(std::process::id() % 1_000).unwrap_or(0) * 2);
        let pub_port = (0..1_000u16)
            .find_map(|step| {
                let start = 28_000 + ((seed - 28_000 + step * 2) % 2_000);
                let a = std::net::TcpListener::bind(("127.0.0.1", start)).ok()?;
                let b = std::net::TcpListener::bind(("127.0.0.1", start + 1)).ok()?;
                drop((a, b));
                Some(start)
            })
            .expect("two contiguous free loopback ports");
        let replay_port = pub_port + 1;

        let dir = tempfile::tempdir().unwrap();
        let ep = |name: &str| format!("ipc://{}", dir.path().join(name).display());

        let (hs0, in0, out0) = (ep("hs0.sock"), ep("in0.sock"), ep("out0.sock"));
        let mut cfg0 = test_config();
        cfg0.kv_events_zmq_base_port = Some(pub_port);
        cfg0.kv_events_zmq_replay_base_port = Some(replay_port);
        cfg0.kv_events_topic = "restart-kv".to_string();
        cfg0.engine.timing = crate::engine::TimingModel::Linear {
            prefill_tps: 1e9,
            decode_base_ms: 0.0,
            decode_per_req_ms: 0.0,
        };
        let (stop0, mut stopped0) = watch::channel(false);
        #[expect(
            clippy::disallowed_methods,
            reason = "test rank exits when stop0 fires"
        )]
        let rank0 = tokio::spawn(serve_until(Arc::new(cfg0), hs0.clone(), 0, async move {
            let _ = stopped0.wait_for(|v| *v).await;
        }));
        let transport0 = connect_handshake(&hs0, 1, &in0, &out0, Duration::from_secs(10))
            .await
            .expect("first handshake");
        let client0 = EngineCoreClient::new(transport0);
        let kv0 = client0.engines()[0]
            .ready_response
            .kv_events_config
            .as_ref()
            .expect("kv_events_config");
        assert_eq!(kv0.endpoint, format!("tcp://127.0.0.1:{pub_port}"));
        assert_eq!(
            kv0.replay_endpoint.as_deref(),
            Some(format!("tcp://127.0.0.1:{replay_port}").as_str())
        );
        assert!(
            TcpListener::bind(("127.0.0.1", pub_port)).await.is_err(),
            "PUB port must be held while rank is serving"
        );
        assert!(
            TcpListener::bind(("127.0.0.1", replay_port)).await.is_err(),
            "ROUTER port must be held while rank is serving"
        );

        let _ = stop0.send(true);
        drop(client0);
        tokio::time::timeout(Duration::from_secs(5), rank0)
            .await
            .expect("first rank exits before timeout")
            .expect("first rank task ok");

        // Immediately restart the rank on the exact same fixed PUB and ROUTER ports.
        let (hs1, in1, out1) = (ep("hs1.sock"), ep("in1.sock"), ep("out1.sock"));
        let mut cfg1 = test_config();
        cfg1.kv_events_zmq_base_port = Some(pub_port);
        cfg1.kv_events_zmq_replay_base_port = Some(replay_port);
        cfg1.kv_events_topic = "restart-kv".to_string();
        cfg1.engine.timing = crate::engine::TimingModel::Linear {
            prefill_tps: 1e9,
            decode_base_ms: 0.0,
            decode_per_req_ms: 0.0,
        };
        let (stop1, mut stopped1) = watch::channel(false);
        #[expect(
            clippy::disallowed_methods,
            reason = "test rank exits when stop1 fires"
        )]
        let rank1 = tokio::spawn(serve_until(Arc::new(cfg1), hs1.clone(), 0, async move {
            let _ = stopped1.wait_for(|v| *v).await;
        }));
        let transport1 = connect_handshake(&hs1, 1, &in1, &out1, Duration::from_secs(10))
            .await
            .expect("restarted rank binds the exact same fixed ports");
        let client1 = EngineCoreClient::new(transport1);
        let kv1 = client1.engines()[0]
            .ready_response
            .kv_events_config
            .as_ref()
            .expect("restarted kv_events_config");
        assert_eq!(kv1.endpoint, format!("tcp://127.0.0.1:{pub_port}"));
        assert_eq!(
            kv1.replay_endpoint.as_deref(),
            Some(format!("tcp://127.0.0.1:{replay_port}").as_str())
        );

        let mut dealer = DealerSocket::new();
        dealer
            .connect(&format!("tcp://127.0.0.1:{replay_port}"))
            .await
            .expect("dealer connects to restarted replay");
        let mut request = ZmqMessage::from(Vec::new());
        request.push_back(0u64.to_be_bytes().to_vec().into());
        dealer.send(request.clone()).await.expect("probe request");
        let probe = tokio::time::timeout(Duration::from_secs(5), dealer.recv())
            .await
            .expect("probe before timeout")
            .expect("probe reply");
        assert_eq!(probe.get(2).map(|f| f.as_ref()), Some(&[0xffu8; 8][..]));

        let mut stream = client1
            .submit(EngineCoreRequest {
                request_id: "restart-req".to_string(),
                prompt_token_ids: Some((0..32).collect()),
                ..Default::default()
            })
            .await
            .expect("submit to restarted rank");
        while let Some(item) = stream.next().await {
            if item.expect("output ok").finished() {
                break;
            }
        }
        let first = tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                dealer.send(request.clone()).await.expect("replay request");
                let reply = dealer.recv().await.expect("reply");
                if reply.get(2).map(|f| f.as_ref()) != Some(&[0xffu8; 8][..]) {
                    break reply;
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("restarted replay batch before timeout");
        let wire: WireBatch =
            rmp_serde::from_slice(first.get(3).expect("payload")).expect("decodes");
        assert!(!wire.events.is_empty());

        let _ = stop1.send(true);
        drop(client1);
        tokio::time::timeout(Duration::from_secs(5), rank1)
            .await
            .expect("restarted rank exits before timeout")
            .expect("restarted rank task ok");

        TcpListener::bind(("127.0.0.1", pub_port))
            .await
            .expect("PUB port immediately reusable after shutdown");
        TcpListener::bind(("127.0.0.1", replay_port))
            .await
            .expect("ROUTER port immediately reusable after shutdown");
    }

    #[tokio::test]
    async fn handshake_omits_kv_events_config_when_prefix_cache_or_realistic_disabled() {
        let dir = tempfile::tempdir().unwrap();
        let ep = |name: &str| format!("ipc://{}", dir.path().join(name).display());

        for (tag, realistic, prefix_cache) in
            [("cfg_no_cache", true, false), ("cfg_canned", false, true)]
        {
            let (hs, inp, outp) = (
                ep(&format!("hs_{tag}.sock")),
                ep(&format!("in_{tag}.sock")),
                ep(&format!("out_{tag}.sock")),
            );
            let mut cfg0 = test_config();
            cfg0.realistic = realistic;
            cfg0.engine.prefix_cache = prefix_cache;
            cfg0.kv_events_zmq_base_port = Some(19_100);
            cfg0.kv_events_zmq_replay_base_port = Some(19_110);
            let (stop0, mut stopped0) = watch::channel(false);
            #[expect(
                clippy::disallowed_methods,
                reason = "test rank exits when stop0 fires"
            )]
            let rank0 = tokio::spawn(serve_until(Arc::new(cfg0), hs.clone(), 0, async move {
                let _ = stopped0.wait_for(|v| *v).await;
            }));
            let client0 = EngineCoreClient::new(
                connect_handshake(&hs, 1, &inp, &outp, Duration::from_secs(10))
                    .await
                    .expect("disabled kv config handshake"),
            );
            assert!(
                client0.engines()[0]
                    .ready_response
                    .kv_events_config
                    .is_none(),
                "{tag} must not advertise kv_events_config"
            );
            let _ = stop0.send(true);
            drop(client0);
            rank0.await.expect("rank0 exits");
        }

        for (tag, realistic, prefix_cache) in [("no_cache", true, false), ("canned", false, true)] {
            let (hs, inp, outp) = (
                ep(&format!("hs_{tag}.sock")),
                ep(&format!("in_{tag}.sock")),
                ep(&format!("out_{tag}.sock")),
            );
            let mut cfg = test_config();
            cfg.realistic = realistic;
            cfg.engine.prefix_cache = prefix_cache;
            let bound = kv_zmq::bind_ephemeral(true).await.expect("ephemeral bind");
            let (stop, mut stopped) = watch::channel(false);
            #[expect(clippy::disallowed_methods, reason = "test rank exits when stop fires")]
            let rank = tokio::spawn(serve_until_with_kv(
                Arc::new(cfg),
                hs.clone(),
                0,
                Some((kv_zmq::KvZmqConfig::default(), bound)),
                async move {
                    let _ = stopped.wait_for(|v| *v).await;
                },
            ));
            let client = EngineCoreClient::new(
                connect_handshake(&hs, 1, &inp, &outp, Duration::from_secs(10))
                    .await
                    .expect("pre-bound ignored handshake"),
            );
            assert!(
                client.engines()[0]
                    .ready_response
                    .kv_events_config
                    .is_none(),
                "{tag} must not advertise kv_events_config"
            );
            let _ = stop.send(true);
            drop(client);
            rank.await.expect("rank exits");
        }
    }

    #[tokio::test]
    async fn abort_on_drop_stops_cleanly_or_aborts_on_drop() {
        let (done_tx, done_rx) = oneshot::channel::<&'static str>();
        let (stop, stopped) = oneshot::channel::<()>();
        #[expect(
            clippy::disallowed_methods,
            reason = "stopped and awaited by AbortOnDrop::stop"
        )]
        let handle = tokio::spawn(async move {
            if stopped.await.is_ok() {
                let _ = done_tx.send("clean");
            }
        });
        let mut guard = AbortOnDrop(Some(stop), Some(handle));
        guard.stop().await;
        guard.stop().await;
        assert_eq!(
            tokio::time::timeout(Duration::from_secs(2), done_rx)
                .await
                .expect("clean stop completes task promptly")
                .expect("clean stop sends clean"),
            "clean"
        );

        let (tx, mut rx) = oneshot::channel::<()>();
        let (stop, _stopped) = oneshot::channel::<()>();
        #[expect(clippy::disallowed_methods, reason = "aborted by AbortOnDrop on drop")]
        let handle = tokio::spawn(async move {
            let _hold = tx;
            pending::<()>().await;
        });
        drop(AbortOnDrop(Some(stop), Some(handle)));
        tokio::time::timeout(Duration::from_secs(2), &mut rx)
            .await
            .expect("drop aborts task promptly")
            .expect_err("aborted task drops tx without sending");

        let (started_tx, started_rx) = oneshot::channel::<()>();
        let (hold_tx, mut hold_rx) = oneshot::channel::<()>();
        let (stop, stopped) = oneshot::channel::<()>();
        #[expect(
            clippy::disallowed_methods,
            reason = "aborted by AbortOnDrop when guard drops after cancelled stop"
        )]
        let handle = tokio::spawn(async move {
            let _hold = hold_tx;
            let _ = started_tx.send(());
            let _ = stopped.await;
            pending::<()>().await;
        });
        started_rx.await.expect("blocked task started");
        let mut guard = AbortOnDrop(Some(stop), Some(handle));
        {
            let mut stop_fut = pin!(guard.stop());
            let waker = futures::task::noop_waker();
            let mut cx = std::task::Context::from_waker(&waker);
            assert!(stop_fut.as_mut().poll(&mut cx).is_pending());
        }
        tokio::task::yield_now().await;
        assert!(matches!(
            hold_rx.try_recv(),
            Err(oneshot::error::TryRecvError::Empty)
        ));
        drop(guard);
        tokio::time::timeout(Duration::from_secs(2), &mut hold_rx)
            .await
            .expect("drop after cancelled stop aborts task promptly")
            .expect_err("aborted task drops hold_tx without sending");
    }

    #[tokio::test]
    async fn serve_until_with_kv_rejects_mismatched_dp_rank_and_invalid_ports() {
        use tokio::net::TcpListener;

        let dir = tempfile::tempdir().unwrap();
        let hs = format!("ipc://{}", dir.path().join("never_bound.sock").display());
        let parse_port = |ep: &str| -> u16 {
            ep.strip_prefix("tcp://127.0.0.1:")
                .expect("loopback tcp")
                .parse()
                .expect("numeric port")
        };

        for (rank, zmq_count, dp_rank) in [
            (41u32, 1u16, None),
            (42u32, 2u16, Some(0)),
            (43u32, 1u16, Some(-1)),
            (0u32, 2u16, None),
        ] {
            let bound = kv_zmq::bind_ephemeral(true).await.expect("ephemeral bind");
            let pub_port = parse_port(bound.endpoint());
            let replay_port = parse_port(bound.replay_endpoint().expect("replay"));
            let mut cfg = test_config();
            cfg.zmq_count = zmq_count;
            let kv_cfg = kv_zmq::KvZmqConfig {
                dp_rank,
                ..kv_zmq::KvZmqConfig::default()
            };
            tokio::time::timeout(
                Duration::from_secs(2),
                serve_until_with_kv(
                    Arc::new(cfg),
                    hs.clone(),
                    rank,
                    Some((kv_cfg, bound)),
                    pending(),
                ),
            )
            .await
            .expect("mismatched pre-bound dp_rank must abort startup promptly");
            if rank > 0 {
                assert!(
                    !script::knows(&format!("zmq:{rank}")),
                    "rank {rank} must not register when pre-bound dp_rank disagrees"
                );
            }
            TcpListener::bind(("127.0.0.1", pub_port))
                .await
                .expect("PUB port released immediately on dp_rank mismatch");
            TcpListener::bind(("127.0.0.1", replay_port))
                .await
                .expect("ROUTER port released immediately on dp_rank mismatch");
        }

        for zmq_count in [0u16, 1u16] {
            let bound = kv_zmq::bind_ephemeral(true).await.expect("ephemeral bind");
            let mut cfg = test_config();
            cfg.zmq_count = zmq_count;
            let kv_cfg = kv_zmq::KvZmqConfig::default();
            let accepted = bind_kv(&cfg, 0, Some((kv_cfg, bound)))
                .await
                .expect("single-rank dp_rank=None accepted")
                .expect("returns pre-bound publisher");
            accepted.1.close().await;
        }

        let mut bad_cfg = test_config();
        bad_cfg.zmq_count = 2;
        bad_cfg.kv_events_zmq_base_port = Some(19_100);
        bad_cfg.kv_events_zmq_replay_base_port = Some(u16::MAX);
        tokio::time::timeout(
            Duration::from_secs(2),
            serve_until(Arc::new(bad_cfg), hs.clone(), 44, pending()),
        )
        .await
        .expect("invalid CLI KV port range must abort startup promptly");
        assert!(!script::knows("zmq:44"));

        let mut overflow_cfg = test_config();
        overflow_cfg.zmq_count = 0;
        overflow_cfg.kv_events_zmq_base_port = Some(19_100);
        overflow_cfg.kv_events_zmq_replay_base_port = Some(u16::MAX);
        tokio::time::timeout(
            Duration::from_secs(2),
            serve_until(Arc::new(overflow_cfg), hs, 45, pending()),
        )
        .await
        .expect("overflowing engine_index KV port must abort startup promptly");
        assert!(!script::knows("zmq:45"));
    }

    #[tokio::test]
    async fn serve_until_releases_kv_ports_when_stopped_before_handshake() {
        use std::future::ready;

        use tokio::net::TcpListener;

        let pub_guard = std::net::TcpListener::bind("127.0.0.1:0").expect("pub port");
        let replay_guard = std::net::TcpListener::bind("127.0.0.1:0").expect("replay port");
        let pub_port = pub_guard.local_addr().expect("pub addr").port();
        let replay_port = replay_guard.local_addr().expect("replay addr").port();
        drop((pub_guard, replay_guard));

        let dir = tempfile::tempdir().unwrap();
        let hs = format!("ipc://{}", dir.path().join("no_frontend.sock").display());
        let mut cfg = test_config();
        cfg.kv_events_zmq_base_port = Some(pub_port);
        cfg.kv_events_zmq_replay_base_port = Some(replay_port);
        let cfg = Arc::new(cfg);

        tokio::time::timeout(
            Duration::from_secs(5),
            serve_until(cfg.clone(), hs.clone(), 0, ready(())),
        )
        .await
        .expect("direct pre-handshake shutdown returns promptly");
        drop(
            std::net::TcpListener::bind(("127.0.0.1", pub_port))
                .expect("PUB port synchronously unbound on pre-handshake shutdown"),
        );
        drop(
            std::net::TcpListener::bind(("127.0.0.1", replay_port))
                .expect("ROUTER port synchronously unbound on pre-handshake shutdown"),
        );

        let (stop, mut stopped) = watch::channel(false);
        #[expect(
            clippy::disallowed_methods,
            reason = "test stops and joins rank before handshake completes"
        )]
        let rank = tokio::spawn(serve_until(cfg, hs, 0, async move {
            let _ = stopped.wait_for(|v| *v).await;
        }));

        tokio::time::timeout(Duration::from_secs(5), async {
            while TcpListener::bind(("127.0.0.1", pub_port)).await.is_ok()
                || TcpListener::bind(("127.0.0.1", replay_port)).await.is_ok()
            {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("serve_until binds fixed KV PUB and ROUTER ports before handshake");

        let _ = stop.send(true);
        tokio::time::timeout(Duration::from_secs(5), rank)
            .await
            .expect("rank exits promptly on pre-handshake shutdown")
            .expect("rank task ok");

        std::net::TcpListener::bind(("127.0.0.1", pub_port))
            .expect("PUB port released immediately on pre-handshake shutdown");
        std::net::TcpListener::bind(("127.0.0.1", replay_port))
            .expect("ROUTER port released immediately on pre-handshake shutdown");
    }

    #[tokio::test]
    async fn serve_until_with_kv_closes_prebound_kv_on_early_config_exits() {
        let dir = tempfile::tempdir().unwrap();
        let hs = format!("ipc://{}", dir.path().join("never_bound.sock").display());
        let missing = dir.path().join("missing-script.jsonl");

        let pub_guard = std::net::TcpListener::bind("127.0.0.1:0").expect("pub port");
        let replay_guard = std::net::TcpListener::bind("127.0.0.1:0").expect("replay port");
        let pub_port = pub_guard.local_addr().expect("pub addr").port();
        let replay_port = replay_guard.local_addr().expect("replay addr").port();
        drop((pub_guard, replay_guard));

        let mut zero_ctx = test_config();
        zero_ctx.context_length = 0;

        let mut zero_block = test_config();
        zero_block.engine.block_size = 0;

        let mut bad_script = test_config();
        bad_script.replay.script = Some(missing);

        for (tag, rank, cfg) in [
            ("context_length_zero", 46u32, zero_ctx),
            ("block_size_zero", 47u32, zero_block),
            ("missing_script", 48u32, bad_script),
        ] {
            let kv_cfg = kv_zmq::KvZmqConfig {
                port: pub_port,
                replay_port: Some(replay_port),
                dp_rank: Some(i32::try_from(rank).expect("rank fits i32")),
                ..kv_zmq::KvZmqConfig::default()
            };
            let bound = kv_zmq::bind(&kv_cfg).await.expect("fixed-port kv bind");
            tokio::time::timeout(
                Duration::from_secs(2),
                serve_until_with_kv(
                    Arc::new(cfg),
                    hs.clone(),
                    rank,
                    Some((kv_cfg, bound)),
                    pending(),
                ),
            )
            .await
            .unwrap_or_else(|_| panic!("{tag}: serve_until_with_kv did not return promptly"));

            drop(
                std::net::TcpListener::bind(("127.0.0.1", pub_port))
                    .unwrap_or_else(|e| panic!("{tag}: PUB port not synchronously unbound: {e}")),
            );
            drop(
                std::net::TcpListener::bind(("127.0.0.1", replay_port)).unwrap_or_else(|e| {
                    panic!("{tag}: ROUTER port not synchronously unbound: {e}")
                }),
            );
            assert!(
                !script::knows(&format!("zmq:{rank}")),
                "{tag}: rank {rank} must not register on early exit"
            );
        }
    }
}
