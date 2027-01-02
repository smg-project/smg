use std::{
    collections::{HashMap, VecDeque},
    future::{pending, ready},
    io,
    pin::Pin,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc, Weak,
    },
    time::Duration,
};

use engine_servicer::{
    kv_events::{RankSource, RelayCounts, DEFAULT_HISTORY_BYTES},
    FrameMessage, KvEventRelay, LoadSource, RelayConfig, ReplayFrameStream, SubFrameStream,
    ZmqFrameTransport,
};
use futures::{future::BoxFuture, Stream};
use kv_index::{
    compute_request_content_hashes, salt::request_content_hashes_with_seed, ContentHash,
    SequenceHash,
};
use mock_worker::{
    engine::{
        AdapterNamespace, Engine, EngineParams, GenEvent, KvCacheGroup, NewRequest,
        RequestNamespace, TimingModel,
    },
    kv_zmq::{run_frames, KvZmqConfig, ReplayRequest, Wire},
};
use openai_protocol::{common::CachePartition, model_card::ModelCard};
use parking_lot::Mutex;
use smg_grpc_client::{
    common_proto as common,
    vllm_proto::{
        self as vllm,
        vllm_engine_server::{VllmEngine, VllmEngineServer},
    },
    Channel, NoopTraceInjector, VllmEngineClient,
};
use smg_worker::{
    identity::basic::{ConnectionMode, Worker},
    kv_events::{
        port::{BatchFacts, BatchOutcome, KvCursor, KvEventSink, ResyncReason, ResyncWatch},
        KvEventCollector, KvEventFeed, KvEventHost, SubscriptionKind,
    },
    test_support::no_health_check,
    worker::WorkerType,
};
use tokio::{
    io::DuplexStream,
    sync::{mpsc, oneshot, watch, Notify},
    task::JoinSet,
    time::timeout,
};
use tokio_stream::wrappers::UnboundedReceiverStream;
use tonic::{transport::Server, Request, Response, Status};

use super::super::{
    connection_reset::wait_for, IndexSink, KvEventMonitor, KvIndex, OpenRow, RowId,
};
use crate::{
    policies::{CacheAwareConfig, CacheAwarePolicy, LoadBalancingPolicy, SelectWorkerInfo},
    routers::{common::cache_namespace::CacheNamespace, grpc::backend_client::BasicWorkerBuilder},
};

const TOPIC: &str = "kv";
pub(super) const MODEL: &str = "m";
pub(super) const BLOCK_SIZE: usize = 16;
/// Mismatched fallback so routing must rely on `block_size` learned from live events or snapshots.
const CONFIG_FALLBACK_BLOCK_SIZE: usize = 64;
const PARTIAL_TAIL_TOKENS: usize = 7;
const LIMIT: Duration = Duration::from_secs(60);

#[derive(Clone, Debug)]
pub(super) struct PromptSpec {
    pub(super) tokens: Vec<u32>,
    pub(super) lora: Option<(i64, &'static str)>,
    pub(super) cache_salt: Option<&'static str>,
}

impl PromptSpec {
    pub(super) fn new(
        tokens: Vec<u32>,
        lora: Option<(i64, &'static str)>,
        cache_salt: Option<&'static str>,
    ) -> Self {
        Self {
            tokens,
            lora,
            cache_salt,
        }
    }

    pub(super) fn full_blocks(&self) -> u32 {
        (self.tokens.len() / BLOCK_SIZE) as u32
    }

    pub(super) fn lora_name(&self) -> Option<&'static str> {
        self.lora.map(|(_, name)| name)
    }

    pub(super) fn cache_namespace(&self) -> Option<CacheNamespace> {
        CacheNamespace::derive(&CachePartition {
            cache_salt: self.cache_salt,
            extra_key: None,
            lora_path: self.lora_name(),
        })
    }

    pub(super) fn request_namespace(&self) -> Option<Arc<RequestNamespace>> {
        self.lora.map(|(id, name)| {
            Arc::new(RequestNamespace {
                lora: Some(AdapterNamespace {
                    id: Some(id),
                    name: name.to_owned(),
                }),
                media: Vec::new(),
            })
        })
    }

    pub(super) fn content_hashes(&self, block_size: usize) -> Vec<ContentHash> {
        match self.cache_namespace() {
            Some(ns) => request_content_hashes_with_seed(&self.tokens, block_size, ns.event_seed()),
            None => compute_request_content_hashes(&self.tokens, block_size),
        }
    }
}

/// Deterministic multi-turn prompt: shared system prefix, conversation history turns, and a
/// non-block-aligned tail so every full block is eligible for exact prefix cache reuse.
pub(super) fn conversation_prompt(
    system_id: u32,
    system_blocks: usize,
    conv_id: u32,
    turn: usize,
    blocks_per_turn: usize,
) -> Vec<u32> {
    let mut tokens = Vec::with_capacity(
        (system_blocks + turn * blocks_per_turn) * BLOCK_SIZE + PARTIAL_TAIL_TOKENS,
    );
    let sys_base = 10_000 + system_id * 1_000;
    tokens.extend(sys_base..sys_base + (system_blocks * BLOCK_SIZE) as u32);
    for t in 1..=turn {
        let turn_base = 1_000_000 + conv_id * 10_000 + (t as u32) * 200;
        tokens.extend(turn_base..turn_base + (blocks_per_turn * BLOCK_SIZE) as u32);
    }
    let tail_base = 9_000_000 + conv_id * 100 + (turn as u32) * 10;
    tokens.extend(tail_base..tail_base + PARTIAL_TAIL_TOKENS as u32);
    tokens
}

pub(super) fn filler_prompt(id: u32, full_blocks: usize) -> Vec<u32> {
    let base = 50_000_000 + id * 10_000;
    (base..base + (full_blocks * BLOCK_SIZE + PARTIAL_TAIL_TOKENS) as u32).collect()
}

pub(super) fn block_prefix_with_tail(full_blocks: &[u32], tail_seed: u32) -> Vec<u32> {
    let mut tokens = full_blocks.to_vec();
    let tail_base = 80_000_000 + tail_seed * 100;
    tokens.extend(tail_base..tail_base + PARTIAL_TAIL_TOKENS as u32);
    tokens
}

#[derive(Clone, Debug)]
pub(super) struct FleetConfig {
    pub(super) workers: usize,
    pub(super) capacity_blocks: u64,
    pub(super) buffer_steps: usize,
    pub(super) history_batches: usize,
    pub(super) kv_cache_groups: Vec<KvCacheGroup>,
}

impl Default for FleetConfig {
    fn default() -> Self {
        Self {
            workers: 6,
            capacity_blocks: 32,
            buffer_steps: 1_000,
            history_batches: 1_000,
            kv_cache_groups: vec![KvCacheGroup::full_attention()],
        }
    }
}

impl FleetConfig {
    fn engine_params(&self) -> EngineParams {
        EngineParams {
            block_size: BLOCK_SIZE as u32,
            kv_capacity_tokens: self.capacity_blocks * BLOCK_SIZE as u64,
            kv_cache_groups: self.kv_cache_groups.clone(),
            timing: TimingModel::Linear {
                prefill_tps: 1e9,
                decode_base_ms: 0.0,
                decode_per_req_ms: 0.0,
            },
            ..EngineParams::default()
        }
    }
}

struct FrameHub {
    live: Mutex<Vec<(String, mpsc::UnboundedSender<FrameMessage>)>>,
    replay: Mutex<mpsc::UnboundedSender<ReplayRequest>>,
    asked: AtomicUsize,
    answers: watch::Sender<bool>,
    moved: Arc<Notify>,
}

impl FrameHub {
    fn new() -> Self {
        Self {
            live: Mutex::default(),
            replay: Mutex::new(mpsc::unbounded_channel().0),
            asked: AtomicUsize::new(0),
            answers: watch::channel(true).0,
            moved: Arc::default(),
        }
    }

    fn attach(self: &Arc<Self>, engine: &Engine, wire: Wire, buffer_steps: usize) -> JoinSet<()> {
        let config = KvZmqConfig {
            topic: TOPIC.to_owned(),
            buffer_steps,
            wire,
            ..KvZmqConfig::default()
        };
        let (live_tx, mut live) = mpsc::unbounded_channel::<FrameMessage>();
        let (replay, replay_rx) = mpsc::unbounded_channel();
        let publisher =
            run_frames(engine.clone(), config, live_tx, replay_rx).expect("a wire for the engine");
        *self.replay.lock() = replay;
        let hub = Arc::clone(self);
        let mut tasks = JoinSet::new();
        tasks.spawn(publisher);
        tasks.spawn(async move {
            while let Some(frame) = live.recv().await {
                hub.live.lock().retain(|(topic, subscriber)| {
                    !frame[0].starts_with(topic.as_bytes())
                        || subscriber.send(frame.clone()).is_ok()
                });
            }
        });
        tasks
    }
}

impl ZmqFrameTransport for FrameHub {
    fn subscribe(
        &self,
        _endpoint: &str,
        topic: &str,
    ) -> BoxFuture<'_, Result<Box<dyn SubFrameStream>, Status>> {
        let (subscriber, frames) = mpsc::unbounded_channel();
        self.live.lock().push((topic.to_owned(), subscriber));
        let moved = Arc::clone(&self.moved);
        Box::pin(ready(Ok(
            Box::new(LiveFrames { frames, moved }) as Box<dyn SubFrameStream>
        )))
    }

    fn open_replay(
        &self,
        _endpoint: &str,
        from: u64,
    ) -> BoxFuture<'_, Result<Box<dyn ReplayFrameStream>, String>> {
        let (reply, page) = oneshot::channel();
        let _ = self.replay.lock().send(ReplayRequest { from, reply });
        self.asked.fetch_add(1, Ordering::Relaxed);
        self.moved.notify_waiters();
        let answers = self.answers.subscribe();
        Box::pin(ready(Ok(Box::new(ReplayPage {
            answers,
            page: Some(page),
            frames: VecDeque::new(),
        }) as Box<dyn ReplayFrameStream>)))
    }
}

struct LiveFrames {
    frames: mpsc::UnboundedReceiver<FrameMessage>,
    moved: Arc<Notify>,
}

impl SubFrameStream for LiveFrames {
    fn recv(&mut self) -> BoxFuture<'_, Result<FrameMessage, String>> {
        self.moved.notify_waiters();
        Box::pin(async move {
            match self.frames.recv().await {
                Some(frame) => Ok(frame),
                None => pending().await,
            }
        })
    }
}

struct ReplayPage {
    answers: watch::Receiver<bool>,
    page: Option<oneshot::Receiver<Vec<FrameMessage>>>,
    frames: VecDeque<FrameMessage>,
}

impl ReplayFrameStream for ReplayPage {
    fn recv(&mut self) -> BoxFuture<'_, Result<FrameMessage, String>> {
        Box::pin(async move {
            let _ = self.answers.wait_for(|open| *open).await;
            if let Some(page) = &mut self.page {
                self.frames = page.await.unwrap_or_default().into();
                self.page = None;
            }
            match self.frames.pop_front() {
                Some(frame) => Ok(frame),
                None => pending().await,
            }
        })
    }
}

struct IdleLoads;

impl LoadSource for IdleLoads {
    fn load(&self, _dp_rank: Option<i32>) -> Option<common::EngineLoad> {
        Some(common::EngineLoad {
            dp_rank_count: Some(1),
            ..Default::default()
        })
    }
}

type BoxStream<T> = Pin<Box<dyn Stream<Item = Result<T, Status>> + Send>>;

struct RelayService(Weak<KvEventRelay>);

fn unused<T>() -> Result<Response<T>, Status> {
    Err(Status::unimplemented("not part of the regret harness"))
}

#[tonic::async_trait]
impl VllmEngine for RelayService {
    type GenerateStream = BoxStream<vllm::GenerateResponse>;
    type GetTokenizerStream = BoxStream<common::GetTokenizerChunk>;
    type SubscribeKvEventsStream = BoxStream<common::KvEventBatch>;

    async fn subscribe_kv_events(
        &self,
        request: Request<common::SubscribeKvEventsRequest>,
    ) -> Result<Response<Self::SubscribeKvEventsStream>, Status> {
        let relay = self
            .0
            .upgrade()
            .ok_or_else(|| Status::unavailable("the relay is gone"))?;
        relay.subscribe(request.into_inner()).map(Response::new)
    }

    async fn generate(
        &self,
        _: Request<vllm::GenerateRequest>,
    ) -> Result<Response<Self::GenerateStream>, Status> {
        unused()
    }

    async fn embed(
        &self,
        _: Request<vllm::EmbedRequest>,
    ) -> Result<Response<vllm::EmbedResponse>, Status> {
        unused()
    }

    async fn health_check(
        &self,
        _: Request<vllm::HealthCheckRequest>,
    ) -> Result<Response<vllm::HealthCheckResponse>, Status> {
        unused()
    }

    async fn flush_cache(
        &self,
        _: Request<common::FlushCacheRequest>,
    ) -> Result<Response<common::FlushCacheResponse>, Status> {
        unused()
    }

    async fn start_profile(
        &self,
        _: Request<common::StartProfileRequest>,
    ) -> Result<Response<common::ProfileResponse>, Status> {
        unused()
    }

    async fn stop_profile(
        &self,
        _: Request<common::StopProfileRequest>,
    ) -> Result<Response<common::ProfileResponse>, Status> {
        unused()
    }

    async fn abort(
        &self,
        _: Request<vllm::AbortRequest>,
    ) -> Result<Response<vllm::AbortResponse>, Status> {
        unused()
    }

    async fn get_model_info(
        &self,
        _: Request<vllm::GetModelInfoRequest>,
    ) -> Result<Response<vllm::GetModelInfoResponse>, Status> {
        unused()
    }

    async fn get_server_info(
        &self,
        _: Request<vllm::GetServerInfoRequest>,
    ) -> Result<Response<vllm::GetServerInfoResponse>, Status> {
        unused()
    }

    async fn get_loads(
        &self,
        _: Request<vllm::GetLoadsRequest>,
    ) -> Result<Response<vllm::GetLoadsResponse>, Status> {
        unused()
    }

    async fn get_tokenizer(
        &self,
        _: Request<common::GetTokenizerRequest>,
    ) -> Result<Response<Self::GetTokenizerStream>, Status> {
        unused()
    }
}

#[derive(Clone, Debug, Default)]
struct Address(Arc<Mutex<Option<mpsc::UnboundedSender<io::Result<DuplexStream>>>>>);

impl Address {
    async fn client(&self) -> VllmEngineClient {
        let address = self.clone();
        let channel = Channel::connect_with_connector(move || {
            let (client, server) = tokio::io::duplex(64 * 1024);
            let listener = address.0.lock();
            let taken = listener
                .as_ref()
                .is_some_and(|l| l.send(Ok(server)).is_ok());
            ready(if taken {
                Ok(client)
            } else {
                Err(io::ErrorKind::ConnectionRefused.into())
            })
        })
        .await
        .expect("dial the relay's server");
        VllmEngineClient::from_channel(channel, Arc::new(NoopTraceInjector))
    }
}

struct RelayServer {
    relay: Arc<KvEventRelay>,
    shutdown: oneshot::Sender<()>,
    served: JoinSet<Result<(), tonic::transport::Error>>,
}

impl RelayServer {
    fn start(hub: &Arc<FrameHub>, address: &Address, history_batches: usize) -> Self {
        let source = RankSource {
            rank: 0,
            endpoint: "inproc://live".to_owned(),
            replay_endpoint: Some("inproc://replay".to_owned()),
            topic: None,
        };
        let mut config = RelayConfig::from_sources(vec![source], TOPIC);
        config.history_batches = history_batches;
        config.history_bytes = DEFAULT_HISTORY_BYTES;
        let transport = Arc::clone(hub) as Arc<dyn ZmqFrameTransport>;
        let relay = KvEventRelay::with_transport(config, None, transport);
        assert!(relay.set_load_source(Arc::new(IdleLoads)));
        relay.start();

        let (listener, incoming) = mpsc::unbounded_channel();
        *address.0.lock() = Some(listener);
        let (shutdown, stopping) = oneshot::channel::<()>();
        let service = VllmEngineServer::new(RelayService(Arc::downgrade(&relay)));
        let mut served = JoinSet::new();
        served.spawn(
            Server::builder()
                .add_service(service)
                .serve_with_incoming_shutdown(UnboundedReceiverStream::new(incoming), async {
                    let _ = stopping.await;
                }),
        );
        Self {
            relay,
            shutdown,
            served,
        }
    }

    async fn stop(mut self, address: &Address) {
        *address.0.lock() = None;
        drop(self.relay);
        let _ = self.shutdown.send(());
        let ended = timeout(LIMIT, self.served.join_next())
            .await
            .expect("the server ends with its relay's streams");
        ended
            .expect("one server")
            .expect("no panic")
            .expect("served");
    }
}

pub(super) struct WorkerNode {
    pub(super) url: String,
    pub(super) engine: Engine,
    hub: Arc<FrameHub>,
    _publisher: JoinSet<()>,
    address: Address,
    relay: Option<RelayServer>,
    history_batches: usize,
    first_sequence: u64,
    next_request_id: u64,
}

impl WorkerNode {
    fn start(idx: usize, wire: Wire, config: &FleetConfig) -> Self {
        let engine = Engine::spawn(config.engine_params());
        let hub = Arc::new(FrameHub::new());
        let publisher = hub.attach(&engine, wire, config.buffer_steps);
        let address = Address::default();
        let relay = RelayServer::start(&hub, &address, config.history_batches);
        Self {
            url: format!("grpc://regret-w{idx}:9000"),
            engine,
            hub,
            _publisher: publisher,
            address,
            relay: Some(relay),
            history_batches: config.history_batches,
            first_sequence: u64::from(wire == Wire::Sglang),
            next_request_id: 0,
        }
    }

    pub(super) fn ground_truth_overlap(&self, req: &PromptSpec) -> u32 {
        let ns = req.request_namespace();
        self.engine
            .cached_tokens_in(&req.tokens, req.cache_salt, ns.as_deref())
            .cached_blocks
    }

    pub(super) async fn serve(&mut self, req: &PromptSpec) -> u32 {
        let id = self.next_request_id;
        self.next_request_id += 1;
        let (events, mut answer) = mpsc::unbounded_channel();
        self.engine.submit_partitioned(
            NewRequest {
                request_id: format!("{}-r{id}", self.url),
                prompt_token_ids: req.tokens.clone(),
                max_new: 1,
                choice: 0,
                events,
            },
            req.cache_salt.map(str::to_owned),
            req.request_namespace(),
        );
        let done = async {
            while let Some(event) = answer.recv().await {
                if let GenEvent::Done { cached_tokens, .. } = event {
                    return cached_tokens;
                }
            }
            panic!("engine {} dropped request {id}", self.url);
        };
        timeout(LIMIT, done).await.expect("a served request")
    }

    fn batches(&self) -> u64 {
        u64::try_from(self.engine.load_truth().num_kv_batches).expect("a batch count")
    }

    pub(super) fn last_sequence(&self) -> Option<u64> {
        let total = self.batches() + self.first_sequence;
        total.checked_sub(1)
    }

    pub(super) fn relay(&self) -> &KvEventRelay {
        &self.relay.as_ref().expect("a running relay").relay
    }

    pub(super) fn relay_counts(&self) -> RelayCounts {
        self.relay().counts()
    }

    pub(super) async fn relay_counted(
        &self,
        what: &str,
        count: impl Fn(&RelayCounts) -> u64,
        want: u64,
    ) {
        let reached = || count(&self.relay().counts()) == want;
        wait_for(&self.hub.moved, LIMIT, what, reached).await;
    }

    pub(super) fn hold_replay(&self) {
        self.hub.asked.store(0, Ordering::Relaxed);
        self.hub.answers.send_replace(false);
    }

    pub(super) async fn replay_asked(&self) {
        wait_for(&self.hub.moved, LIMIT, "a replay request", || {
            self.hub.asked.load(Ordering::Relaxed) > 0
        })
        .await;
    }

    pub(super) fn release_replay(&self) {
        self.hub.answers.send_replace(true);
    }

    pub(super) async fn stop_relay(&mut self) {
        let relay = self.relay.take().expect("a running relay");
        relay.stop(&self.address).await;
    }

    pub(super) fn start_relay(&mut self) {
        self.relay = Some(RelayServer::start(
            &self.hub,
            &self.address,
            self.history_batches,
        ));
    }

    async fn stop(mut self) {
        if let Some(relay) = self.relay.take() {
            relay.stop(&self.address).await;
        }
    }
}

struct NotifyingRow {
    inner: OpenRow,
    moved: Arc<Notify>,
}

impl KvEventSink for NotifyingRow {
    type Batch = common::KvEventBatch;
    type Id = RowId;

    fn admit(&self, id: RowId, rank: u16, facts: BatchFacts, batch: &Self::Batch) -> BatchOutcome {
        let outcome = self.inner.admit(id, rank, facts, batch);
        self.moved.notify_waiters();
        outcome
    }

    fn reconnected(&self, id: RowId) {
        self.inner.reconnected(id);
        self.moved.notify_waiters();
    }

    fn resync(&self, id: RowId, rank: Option<u16>, reason: ResyncReason) {
        self.inner.resync(id, rank, reason);
        self.moved.notify_waiters();
    }

    fn take_resync(&self, id: RowId) -> Option<ResyncWatch> {
        self.inner.take_resync(id)
    }

    fn cursor(&self, id: RowId, rank: u16) -> Option<KvCursor> {
        self.inner.cursor(id, rank)
    }

    fn removed(&self, id: RowId) {
        self.inner.removed(id);
        self.moved.notify_waiters();
    }

    fn removed_count(&self, id: RowId) -> usize {
        let count = self.inner.removed_count(id);
        self.moved.notify_waiters();
        count
    }

    fn block_size(&self, model: &str) -> Option<u32> {
        self.inner.block_size(model)
    }

    fn set_block_size(&self, model: &str, size: u32) {
        self.inner.set_block_size(model, size);
    }
}

struct FleetHost {
    index: Arc<KvIndex>,
    sink: Arc<IndexSink>,
    rows: Mutex<HashMap<String, RowId>>,
    moved: Arc<Notify>,
}

impl KvEventHost for FleetHost {
    type Sink = NotifyingRow;
    type Ticket = Arc<KvIndex>;

    fn enroll(&self, _worker: &Arc<dyn Worker>, _model: &str) -> Arc<KvIndex> {
        Arc::clone(&self.index)
    }

    fn open(
        &self,
        ticket: Arc<KvIndex>,
        worker: &Arc<dyn Worker>,
        model: &str,
    ) -> Option<KvEventFeed<NotifyingRow>> {
        let row = self
            .sink
            .open_with_worker(
                ticket,
                model,
                worker.url(),
                worker.dp_rank(),
                Arc::clone(worker),
                None,
            )
            .ok()?;
        let id = row.id;
        self.rows.lock().insert(worker.url().to_owned(), id);
        let feed = NotifyingRow {
            inner: row,
            moved: Arc::clone(&self.moved),
        };
        self.moved.notify_waiters();
        Some((Arc::new(feed), id))
    }

    fn model_left(&self, _model: &str) {}
}

pub(super) struct GatewayView {
    monitor: Arc<KvEventMonitor>,
    index: Arc<KvIndex>,
    host: Arc<FleetHost>,
    collector: KvEventCollector<FleetHost>,
    policy: CacheAwarePolicy,
    pub(super) workers: Vec<Arc<dyn Worker>>,
}

impl GatewayView {
    pub(super) async fn attach(nodes: &[WorkerNode]) -> Self {
        let monitor = Arc::new(KvEventMonitor::new());
        let index = Arc::new(KvIndex::chain());
        monitor
            .indexers
            .insert(MODEL.to_owned(), Arc::clone(&index));
        let sink = Arc::new(IndexSink::new(Arc::clone(&monitor.block_sizes)));
        let moved = Arc::new(Notify::new());
        let host = Arc::new(FleetHost {
            index: Arc::clone(&index),
            sink,
            rows: Mutex::new(HashMap::new()),
            moved,
        });
        let collector = KvEventCollector::new(Arc::clone(&host));

        let mut workers = Vec::with_capacity(nodes.len());
        for node in nodes {
            let worker: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new(&node.url)
                    .model(ModelCard::new(MODEL))
                    .worker_type(WorkerType::Regular)
                    .connection_mode(ConnectionMode::Grpc)
                    .health_config(no_health_check())
                    .engine_connection(node.address.client().await)
                    .build(),
            );
            collector
                .on_worker_added(&worker, SubscriptionKind::Events)
                .await;
            workers.push(worker);
        }

        let policy = CacheAwarePolicy::with_config(CacheAwareConfig {
            eviction_interval_secs: 0,
            block_size: CONFIG_FALLBACK_BLOCK_SIZE,
            balance_token_usage_threshold: 1.0,
            overload_token_usage_threshold: 1.0,
            overlap_decay: 0.0,
            selection_temperature: 0.0,
            selection_accounting_ttl_ms: 0,
            ..Default::default()
        });
        policy.init_workers(&workers);
        policy.set_kv_event_monitor(Some(Arc::clone(&monitor)));

        let view = Self {
            monitor,
            index,
            host,
            collector,
            policy,
            workers,
        };
        view.settle_all(nodes).await;
        view
    }

    pub(super) fn cursor(&self, url: &str) -> Option<KvCursor> {
        let id = *self.host.rows.lock().get(url)?;
        self.host.sink.cursor(id, 0)
    }

    pub(super) fn is_degraded(&self, url: &str) -> bool {
        self.cursor(url).is_some_and(|cursor| cursor.degraded)
    }

    pub(super) async fn settle_worker(&self, node: &WorkerNode) {
        let want_seq = node.last_sequence();
        let want_inc = node.relay().incarnation();
        let what = format!("gateway settle {} at {want_seq:?}", node.url);
        wait_for(&self.host.moved, LIMIT, &what, || {
            if self.index.worker_id(&node.url).is_none() {
                return false;
            }
            match want_seq {
                None => self.host.rows.lock().contains_key(&node.url),
                Some(seq) => self.cursor(&node.url).is_some_and(|cursor| {
                    cursor.applied == seq
                        && cursor.publisher_incarnation == want_inc
                        && !cursor.replay_pending
                }),
            }
        })
        .await;
    }

    pub(super) async fn settle_all(&self, nodes: &[WorkerNode]) {
        for node in nodes {
            self.settle_worker(node).await;
        }
    }

    pub(super) fn learned_block_size(&self) -> Option<usize> {
        self.monitor.block_size(MODEL)
    }

    pub(super) fn predicted_scores(&self, req: &PromptSpec) -> Vec<u32> {
        if self.index.is_empty() {
            return vec![0; self.workers.len()];
        }
        let block_size = self
            .learned_block_size()
            .expect("block_size learned once index holds blocks");
        let hashes = req.content_hashes(block_size);
        let mut raw = Vec::new();
        self.index.score_into(&hashes, false, |worker, score| {
            raw.push((worker, score));
        });
        let mut prefixes: Vec<SequenceHash> = Vec::new();
        let mut caps = Vec::new();
        self.index
            .cap_scores_by_groups(&hashes, block_size, &mut raw, &mut prefixes, &mut caps);
        self.workers
            .iter()
            .map(|worker| {
                let Some(id) = self.index.worker_id(worker.url()) else {
                    return 0;
                };
                raw.iter()
                    .find_map(|&(wid, score)| (wid == id).then_some(score))
                    .unwrap_or(0)
            })
            .collect()
    }

    pub(super) fn uncapped_scores(&self, req: &PromptSpec) -> Vec<u32> {
        if self.index.is_empty() {
            return vec![0; self.workers.len()];
        }
        let block_size = self
            .learned_block_size()
            .expect("block_size learned once index holds blocks");
        let hashes = req.content_hashes(block_size);
        let overlap = self.index.find_matches(&hashes, false);
        self.workers
            .iter()
            .map(|worker| {
                self.index
                    .worker_id(worker.url())
                    .and_then(|id| overlap.scores.get(&id).copied())
                    .unwrap_or(0)
            })
            .collect()
    }

    pub(super) fn route(&self, req: &PromptSpec) -> usize {
        self.policy
            .select_worker(
                &self.workers,
                &SelectWorkerInfo {
                    tokens: Some(&req.tokens),
                    cache_namespace: req.cache_namespace(),
                    ..Default::default()
                },
            )
            .expect("policy selects a healthy worker")
    }

    pub(super) async fn assert_removal_frees_all(self, nodes: &[WorkerNode]) {
        for node in nodes {
            self.collector.on_worker_removed(&node.url).await;
        }
        assert_eq!(self.index.current_size(), 0);
        let stats = self.index.chain_stats().expect("chain index stats");
        assert_eq!((stats.blocks_live, stats.runs_live), (0, 0));
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct RoutingDecision {
    pub(super) routed_worker: usize,
    pub(super) oracle_best_cached_blocks: u32,
    pub(super) min_worker_cached_blocks: u32,
    pub(super) routed_cached_blocks: u32,
    pub(super) predicted_routed_blocks: u32,
    pub(super) regret: u32,
}

#[derive(Clone, Debug, Default)]
pub(super) struct RegretStats {
    pub(super) requests: usize,
    pub(super) discriminative_requests: usize,
    pub(super) total_prompt_blocks: u64,
    pub(super) total_oracle_cached_blocks: u64,
    pub(super) total_routed_cached_blocks: u64,
    pub(super) total_regret_blocks: u64,
    pub(super) nonzero_regret_requests: usize,
    pub(super) max_single_request_regret: u32,
    pub(super) hit_winners: Vec<usize>,
}

impl RegretStats {
    pub(super) fn record(&mut self, req: &PromptSpec, decision: &RoutingDecision) {
        self.requests += 1;
        if decision.oracle_best_cached_blocks > decision.min_worker_cached_blocks {
            self.discriminative_requests += 1;
        }
        self.total_prompt_blocks += u64::from(req.full_blocks());
        self.total_oracle_cached_blocks += u64::from(decision.oracle_best_cached_blocks);
        self.total_routed_cached_blocks += u64::from(decision.routed_cached_blocks);
        self.total_regret_blocks += u64::from(decision.regret);
        if decision.regret > 0 {
            self.nonzero_regret_requests += 1;
            self.max_single_request_regret = self.max_single_request_regret.max(decision.regret);
        }
        if decision.routed_cached_blocks > 0 && !self.hit_winners.contains(&decision.routed_worker)
        {
            self.hit_winners.push(decision.routed_worker);
        }
    }

    pub(super) fn true_hit_ratio(&self) -> f64 {
        self.total_routed_cached_blocks as f64 / self.total_prompt_blocks.max(1) as f64
    }

    pub(super) fn oracle_hit_ratio(&self) -> f64 {
        self.total_oracle_cached_blocks as f64 / self.total_prompt_blocks.max(1) as f64
    }
}

pub(super) struct Fleet {
    pub(super) nodes: Vec<WorkerNode>,
    pub(super) live: GatewayView,
}

impl Fleet {
    pub(super) async fn start(wire: Wire, config: FleetConfig) -> Self {
        let nodes: Vec<WorkerNode> = (0..config.workers)
            .map(|idx| WorkerNode::start(idx, wire, &config))
            .collect();
        let live = GatewayView::attach(&nodes).await;
        Self { nodes, live }
    }

    pub(super) fn ground_truth_scores(&self, req: &PromptSpec) -> Vec<u32> {
        self.nodes
            .iter()
            .map(|node| node.ground_truth_overlap(req))
            .collect()
    }

    fn probe_with_scores(
        &self,
        gateway: &GatewayView,
        req: &PromptSpec,
    ) -> (RoutingDecision, Vec<u32>, Vec<u32>) {
        let truth = self.ground_truth_scores(req);
        let predicted = gateway.predicted_scores(req);
        let routed_worker = gateway.route(req);
        let oracle_best_cached_blocks = truth.iter().copied().max().unwrap_or(0);
        let min_worker_cached_blocks = truth.iter().copied().min().unwrap_or(0);
        let routed_cached_blocks = truth[routed_worker];
        let predicted_routed_blocks = predicted[routed_worker];
        let regret = oracle_best_cached_blocks.saturating_sub(routed_cached_blocks);
        (
            RoutingDecision {
                routed_worker,
                oracle_best_cached_blocks,
                min_worker_cached_blocks,
                routed_cached_blocks,
                predicted_routed_blocks,
                regret,
            },
            truth,
            predicted,
        )
    }

    pub(super) fn probe_gateway(&self, gateway: &GatewayView, req: &PromptSpec) -> RoutingDecision {
        self.probe_with_scores(gateway, req).0
    }

    pub(super) fn probe_exact(&self, gateway: &GatewayView, req: &PromptSpec) -> RoutingDecision {
        let (decision, truth, predicted) = self.probe_with_scores(gateway, req);
        assert_eq!(
            decision.regret,
            0,
            "non-zero prefix cache-hit regret: oracle={} routed={} worker={} predicted={predicted:?} truth={truth:?}",
            decision.oracle_best_cached_blocks,
            decision.routed_cached_blocks,
            decision.routed_worker,
        );
        assert_eq!(
            predicted, truth,
            "predicted overlap scores diverged from ground truth"
        );
        decision
    }

    pub(super) async fn route_and_serve(
        &mut self,
        req: &PromptSpec,
        stats: &mut RegretStats,
    ) -> RoutingDecision {
        let decision = self.probe_exact(&self.live, req);
        let actual_cached = self.nodes[decision.routed_worker].serve(req).await;
        assert_eq!(
            actual_cached,
            decision.routed_cached_blocks * BLOCK_SIZE as u32,
            "engine cached_tokens differed from pre-dispatch ground truth"
        );
        self.live
            .settle_worker(&self.nodes[decision.routed_worker])
            .await;
        stats.record(req, &decision);
        decision
    }

    /// Routes a wave of concurrent cold requests while holding in-flight load across the wave so
    /// `CacheAwarePolicy` spreads distinct prefixes across all workers before follow-up turns run.
    pub(super) async fn route_and_serve_wave(
        &mut self,
        reqs: &[PromptSpec],
        stats: &mut RegretStats,
    ) -> Vec<RoutingDecision> {
        let mut held = Vec::with_capacity(reqs.len());
        let mut decisions = Vec::with_capacity(reqs.len());
        for req in reqs {
            let decision = self.probe_exact(&self.live, req);
            let idx = decision.routed_worker;
            self.live.workers[idx].increment_load();
            held.push(idx);
            let actual_cached = self.nodes[idx].serve(req).await;
            assert_eq!(
                actual_cached,
                decision.routed_cached_blocks * BLOCK_SIZE as u32,
                "engine cached_tokens differed from pre-dispatch ground truth"
            );
            self.live.settle_worker(&self.nodes[idx]).await;
            stats.record(req, &decision);
            decisions.push(decision);
        }
        for idx in held {
            self.live.workers[idx].decrement_load();
        }
        decisions
    }

    pub(super) async fn serve_on_worker(&mut self, worker: usize, req: &PromptSpec) -> u32 {
        let cached = self.nodes[worker].serve(req).await;
        self.live.settle_worker(&self.nodes[worker]).await;
        cached
    }

    pub(super) async fn join_snapshot_gateway(&self) -> GatewayView {
        GatewayView::attach(&self.nodes).await
    }

    pub(super) async fn shutdown(self) {
        self.live.assert_removal_frees_all(&self.nodes).await;
        for node in self.nodes {
            node.stop().await;
        }
    }
}
