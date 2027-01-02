use std::{
    collections::{BTreeSet, VecDeque},
    future::{pending, ready},
    io,
    pin::Pin,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc, Weak,
    },
    time::Duration,
};

use async_trait::async_trait;
use engine_servicer::{
    kv_events::{RankSource, RelayCounts, DEFAULT_HISTORY_BYTES},
    FrameMessage, KvEventRelay, LoadSource, RelayConfig, ReplayFrameStream, SubFrameStream,
    ZmqFrameTransport,
};
use futures::{future::BoxFuture, stream, Stream, StreamExt};
use kv_index::{compute_request_content_hashes, request_prefix_hashes};
use metrics_exporter_prometheus::{PrometheusBuilder, PrometheusHandle};
use mock_worker::{
    engine::{Engine, EngineParams, GenEvent, NewRequest, RequestNamespace, TimingModel},
    kv_zmq::{run_frames, KvZmqConfig, ReplayRequest, Wire},
};
use parking_lot::Mutex;
use smg_grand_central::{
    engine::{WireModes, WorkerId},
    store::{MemoryStore, Registrant, Signals, WorkerFacts},
    worker_host::{KvAdapter, KvHost, KvTables, Members, Objects},
};
use smg_grpc_client::{
    common_proto as common,
    vllm_proto::{
        self as vllm,
        vllm_engine_server::{VllmEngine, VllmEngineServer},
    },
    Channel, NoopTraceInjector, VllmEngineClient,
};
use smg_worker::{
    connection::engine::{EngineConnection, EngineConnector, ZmqLink},
    identity::basic::{ConnectionMode, Worker},
    kv_events::{
        port::{BatchFacts, BatchOutcome, KvCursor, KvEventSink, ResyncReason, ResyncWatch},
        KvEventCollector, KvEventFeed, KvEventHost, SubscriptionKind,
    },
    registry::WorkerRegistry,
    test_support::no_health_check,
    worker::{EngineConnectError, RuntimeType, WorkerType},
};
use tokio::{
    io::DuplexStream,
    sync::{mpsc, oneshot, watch, Notify},
    task::JoinSet,
    time::{sleep, timeout},
};
use tokio_stream::wrappers::UnboundedReceiverStream;
use tonic::{transport::Server, Request, Response, Status};

use super::super::{
    connection_reset::{wait_for, TestHost},
    series_value,
};
use crate::routers::grpc::backend_client::BasicWorkerBuilder;

pub(super) const TOPIC: &str = "kv";
const URL: &str = "grpc://fault-bed:9000";
const MODEL: &str = "m";
pub(super) const BLOCK: usize = 16;
const CAPACITY_BLOCKS: u64 = 24;
pub(super) const LIMIT: Duration = Duration::from_secs(60);

pub(super) fn engine_params() -> EngineParams {
    EngineParams {
        block_size: BLOCK as u32,
        kv_capacity_tokens: CAPACITY_BLOCKS * BLOCK as u64,
        timing: TimingModel::Linear {
            prefill_tps: 1e9,
            decode_base_ms: 0.0,
            decode_per_req_ms: 0.0,
        },
        ..EngineParams::default()
    }
}

/// Four full blocks, the first two shared by every fourth prompt, and half a block. The engine
/// recomputes the last block of a prompt that ends on a block's edge, so none does.
pub(super) fn prompt(id: u32) -> Vec<u32> {
    let (shared, own) = (id % 4 * 1_000, 1_000_000 + id * 1_000);
    (shared..shared + 32).chain(own..own + 40).collect()
}

/// Has `engine` answer one request and waits for its last token.
pub(super) async fn answer(
    engine: &Engine,
    request_id: String,
    prompt_token_ids: Vec<u32>,
    cache_salt: Option<String>,
    namespace: Option<Arc<RequestNamespace>>,
) {
    let (events, mut answer) = mpsc::unbounded_channel();
    let request = NewRequest {
        request_id: request_id.clone(),
        prompt_token_ids,
        max_new: 1,
        choice: 0,
        events,
    };
    engine.submit_partitioned(request, cache_salt, namespace);
    let done = async {
        while let Some(event) = answer.recv().await {
            if matches!(event, GenEvent::Done { .. }) {
                return;
            }
        }
        panic!("the engine dropped request {request_id}");
    };
    timeout(LIMIT, done).await.expect("a served request");
}

/// A publisher's PUB and ROUTER endpoints: a live frame goes to every subscriber there is, and a
/// request the publisher drops is never answered.
pub(in super::super) struct FrameHub {
    live: Mutex<Vec<(String, mpsc::UnboundedSender<FrameMessage>)>>,
    replay: Mutex<mpsc::UnboundedSender<ReplayRequest>>,
    asked: AtomicUsize,
    answers: watch::Sender<bool>,
    moved: Arc<Notify>,
}

impl FrameHub {
    pub(in super::super) fn new() -> Self {
        Self {
            live: Mutex::default(),
            replay: Mutex::new(mpsc::unbounded_channel().0),
            asked: AtomicUsize::new(0),
            answers: watch::channel(true).0,
            moved: Arc::default(),
        }
    }

    /// Puts `engine` behind the endpoints; dropping the set is the publisher's death.
    pub(in super::super) fn attach(
        self: &Arc<Self>,
        engine: &Engine,
        wire: Wire,
        buffer_steps: usize,
    ) -> JoinSet<()> {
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

    pub(in super::super) fn hold_replay(&self) {
        self.asked.store(0, Ordering::Relaxed);
        self.answers.send_replace(false);
    }

    pub(in super::super) async fn replay_asked(&self) {
        let asked = || self.replays_asked() > 0;
        wait_for(&self.moved, LIMIT, "a replay request", asked).await;
    }

    pub(in super::super) fn replays_asked(&self) -> usize {
        self.asked.load(Ordering::Relaxed)
    }

    pub(in super::super) fn release_replay(&self) {
        self.answers.send_replace(true);
    }

    pub(in super::super) async fn wait_moved(&self, what: &str, reached: impl FnMut() -> bool) {
        wait_for(&self.moved, LIMIT, what, reached).await;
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
        // A publisher that is gone drops the request, which then stays unanswered.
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
        // The relay asks for a frame once it is done with the one before, so its counts are current.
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

/// The loads of so many idle ranks.
struct IdleLoads(u32);

impl LoadSource for IdleLoads {
    fn load(&self, _dp_rank: Option<i32>) -> Option<common::EngineLoad> {
        Some(common::EngineLoad {
            dp_rank_count: Some(self.0),
            ..Default::default()
        })
    }
}

type BoxStream<T> = Pin<Box<dyn Stream<Item = Result<T, Status>> + Send>>;

/// Holds the relay weakly: a relay that is dropped ends the streams it serves.
struct RelayService {
    relay: Weak<KvEventRelay>,
    ranks: u32,
    closed: watch::Receiver<bool>,
    cadence: (Duration, Duration),
    snapshot_cuts: Arc<AtomicUsize>,
}

/// Streams sequence-zero load records and idle heartbeats until the relay stops.
fn load_records(
    relay: Weak<KvEventRelay>,
    ranks: u32,
    closed: watch::Receiver<bool>,
    (interval, backoff): (Duration, Duration),
) -> BoxStream<common::KvEventBatch> {
    let state = (relay, closed, 0_u32, 0_u64, 0_u32);
    Box::pin(stream::unfold(
        state,
        move |(relay, mut closed, mut rank, mut sample, mut beats)| async move {
            if rank == 0 && beats > 0 {
                let wait = if beats > 2 { backoff } else { interval };
                tokio::select! {
                    biased;
                    _ = closed.wait_for(|done| *done) => return None,
                    () = sleep(wait) => {}
                }
            }
            if ranks == 0 || *closed.borrow() || relay.upgrade().is_none() {
                return None;
            }
            sample += 1;
            let dp_rank = i32::try_from(rank).expect("a rank");
            let batch = common::KvEventBatch {
                sequence_number: 0,
                timestamp: 0.0,
                events: Vec::new(),
                dp_rank: Some(dp_rank),
                snapshot: None,
                load: Some(common::EngineLoad {
                    dp_rank_count: Some(ranks),
                    load_only: true,
                    sample,
                    ..Default::default()
                }),
                publisher_incarnation: 0,
                replayed: false,
            };
            rank += 1;
            if rank == ranks {
                rank = 0;
                beats = beats.saturating_add(1);
            }
            Some((Ok(batch), (relay, closed, rank, sample, beats)))
        },
    ))
}

/// Ends the stream after the first chunk of a snapshot, as long as there are `cuts` left.
fn cut_snapshot(
    stream: impl Stream<Item = Result<common::KvEventBatch, Status>> + Send + 'static,
    cuts: Arc<AtomicUsize>,
) -> BoxStream<common::KvEventBatch> {
    let mut cut = false;
    Box::pin(stream.take_while(move |item| {
        let ended = cut;
        let first = |batch: &common::KvEventBatch| {
            let chunk = batch.snapshot.as_ref();
            chunk.is_some_and(|chunk| chunk.index == 0 && chunk.count > 1)
        };
        cut = !ended
            && item.as_ref().is_ok_and(first)
            && cuts
                .try_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_sub(1))
                .is_ok();
        ready(!ended)
    }))
}

fn unused<T>() -> Result<Response<T>, Status> {
    Err(Status::unimplemented("not part of the bed"))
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
        let relay = self.relay.upgrade();
        let relay = relay.ok_or_else(|| Status::unavailable("the relay is gone"))?;
        let request = request.into_inner();
        if request.loads_only {
            let stream = load_records(
                Arc::downgrade(&relay),
                self.ranks,
                self.closed.clone(),
                self.cadence,
            );
            return Ok(Response::new(stream));
        }
        let stream = relay.subscribe(request)?;
        let cuts = Arc::clone(&self.snapshot_cuts);
        Ok(Response::new(cut_snapshot(stream, cuts)))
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

/// Where the relay's gRPC server listens; a dial while it is down is refused.
#[derive(Clone, Debug, Default)]
pub(in super::super) struct Address(
    Arc<Mutex<Option<mpsc::UnboundedSender<io::Result<DuplexStream>>>>>,
);

impl Address {
    pub(super) fn dial(&self) -> io::Result<DuplexStream> {
        let (client, server) = tokio::io::duplex(64 * 1024);
        let listener = self.0.lock();
        let taken = listener
            .as_ref()
            .is_some_and(|l| l.send(Ok(server)).is_ok());
        if taken {
            Ok(client)
        } else {
            Err(io::ErrorKind::ConnectionRefused.into())
        }
    }

    pub(in super::super) async fn client(&self) -> VllmEngineClient {
        let address = self.clone();
        let channel = Channel::connect_with_connector(move || ready(address.dial()))
            .await
            .expect("dial the relay's server");
        VllmEngineClient::from_channel(channel, Arc::new(NoopTraceInjector))
    }
}

#[async_trait]
impl EngineConnector for Address {
    async fn connect_grpc(
        &self,
        _base_url: &str,
        _runtime: RuntimeType,
    ) -> Result<Arc<dyn EngineConnection>, EngineConnectError> {
        Ok(Arc::new(self.client().await))
    }

    async fn connect_zmq(&self, _link: ZmqLink) -> Result<Arc<dyn EngineConnection>, String> {
        Err("the bed serves gRPC".to_owned())
    }

    async fn dial_grpc(&self, _base_url: &str, _timeout: Duration) -> Result<(), String> {
        Ok(())
    }
}

pub(in super::super) struct RelayServer {
    pub(super) relay: Arc<KvEventRelay>,
    /// How many snapshots from now on the server ends after their first chunk.
    pub(super) snapshot_cuts: Arc<AtomicUsize>,
    closed: watch::Sender<bool>,
    shutdown: oneshot::Sender<()>,
    served: JoinSet<Result<(), tonic::transport::Error>>,
}

impl RelayServer {
    pub(in super::super) fn start(
        hub: &Arc<FrameHub>,
        address: &Address,
        history_batches: usize,
    ) -> Self {
        let source = RankSource {
            rank: 0,
            endpoint: "inproc://live".to_owned(),
            replay_endpoint: Some("inproc://replay".to_owned()),
            topic: None,
        };
        let mut config = RelayConfig::from_sources(vec![source], TOPIC);
        config.history_batches = history_batches;
        config.history_bytes = DEFAULT_HISTORY_BYTES;
        Self::serve(config, None, Arc::clone(hub) as _, address)
    }

    pub(in super::super) fn relay(&self) -> &KvEventRelay {
        &self.relay
    }

    /// Serves a relay of `config` that reads its publishers through `transport`.
    pub(super) fn serve(
        config: RelayConfig,
        live_batches: Option<usize>,
        transport: Arc<dyn ZmqFrameTransport>,
        address: &Address,
    ) -> Self {
        let ranks = u32::try_from(config.sources.len()).expect("a rank count");
        let cadence = (config.heartbeat_interval, config.heartbeat_backoff);
        let relay = KvEventRelay::with_transport(config, live_batches, transport);
        assert!(relay.set_load_source(Arc::new(IdleLoads(ranks))));
        relay.start();

        let (listener, incoming) = mpsc::unbounded_channel();
        *address.0.lock() = Some(listener);
        let (closed, closed_rx) = watch::channel(false);
        let (shutdown, stopping) = oneshot::channel::<()>();
        let snapshot_cuts = Arc::<AtomicUsize>::default();
        let service = VllmEngineServer::new(RelayService {
            relay: Arc::downgrade(&relay),
            ranks,
            closed: closed_rx,
            cadence,
            snapshot_cuts: Arc::clone(&snapshot_cuts),
        });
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
            snapshot_cuts,
            closed,
            shutdown,
            served,
        }
    }

    pub(in super::super) async fn stop(mut self, address: &Address) {
        *address.0.lock() = None;
        self.closed.send_replace(true);
        drop(self.relay);
        let _ = self.shutdown.send(());
        let ended = timeout(LIMIT, self.served.join_next()).await;
        let served = ended.expect("the server ends with its relay's streams");
        served
            .expect("one server")
            .expect("no panic")
            .expect("served");
    }
}

struct Gateway {
    host: Arc<TestHost>,
    collector: KvEventCollector<TestHost>,
}

impl Gateway {
    async fn start(address: &Address, metrics: &Arc<PrometheusHandle>) -> Self {
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(URL)
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Grpc)
                .health_config(no_health_check())
                .engine_connection(address.client().await)
                .build(),
        );
        let label = format!("worker=\"{URL}\"");
        let host = Arc::new(TestHost::new(Arc::clone(metrics), label));
        let collector = KvEventCollector::new(Arc::clone(&host));
        let events = SubscriptionKind::Events;
        collector.on_worker_added(&worker, events).await;
        Self { host, collector }
    }
}

/// Grand Central's sink, telling `moved` of every call that can move a cursor.
struct CentralSink {
    inner: Arc<KvAdapter>,
    moved: Arc<Notify>,
}

impl KvEventSink for CentralSink {
    type Batch = common::KvEventBatch;
    type Id = WorkerId;

    fn admit(
        &self,
        id: WorkerId,
        rank: u16,
        facts: BatchFacts,
        batch: &Self::Batch,
    ) -> BatchOutcome {
        let outcome = self.inner.admit(id, rank, facts, batch);
        self.moved.notify_waiters();
        outcome
    }

    fn reconnected(&self, id: WorkerId) {
        self.inner.reconnected(id);
    }

    fn resync(&self, id: WorkerId, rank: Option<u16>, reason: ResyncReason) {
        self.inner.resync(id, rank, reason);
        self.moved.notify_waiters();
    }

    fn take_resync(&self, id: WorkerId) -> Option<ResyncWatch> {
        self.inner.take_resync(id)
    }

    fn cursor(&self, id: WorkerId, rank: u16) -> Option<KvCursor> {
        self.inner.cursor(id, rank)
    }

    fn removed(&self, id: WorkerId) {
        self.inner.removed(id);
    }

    fn removed_count(&self, id: WorkerId) -> usize {
        self.inner.removed_count(id)
    }

    fn block_size(&self, model: &str) -> Option<u32> {
        self.inner.block_size(model)
    }

    fn set_block_size(&self, model: &str, size: u32) {
        self.inner.set_block_size(model, size);
    }
}

struct CentralHost {
    inner: KvHost<Members>,
    moved: Arc<Notify>,
}

impl KvEventHost for CentralHost {
    type Sink = CentralSink;
    type Ticket = <KvHost<Members> as KvEventHost>::Ticket;

    fn enroll(&self, worker: &Arc<dyn Worker>, model: &str) -> Self::Ticket {
        self.inner.enroll(worker, model)
    }

    fn open(
        &self,
        ticket: Self::Ticket,
        worker: &Arc<dyn Worker>,
        model: &str,
    ) -> Option<KvEventFeed<CentralSink>> {
        let (inner, id) = self.inner.open(ticket, worker, model)?;
        let moved = Arc::clone(&self.moved);
        Some((Arc::new(CentralSink { inner, moved }), id))
    }

    fn model_left(&self, model: &str) {
        self.inner.model_left(model);
    }
}

struct Central {
    _store: MemoryStore,
    tables: Arc<KvTables>,
    row: WorkerId,
    collector: KvEventCollector<CentralHost>,
    moved: Arc<Notify>,
}

impl Central {
    async fn start(address: &Address) -> Self {
        let (store, tables) = (MemoryStore::new(), Arc::new(KvTables::default()));
        let registry = Arc::new(WorkerRegistry::<Members>::new());
        let objects = Objects::new(Arc::clone(&registry))
            .with_kv_tables(Arc::clone(&tables))
            .with_connector(Arc::new(address.clone()));
        let objects = Arc::new(objects);
        let facts = WorkerFacts {
            key: URL.to_owned(),
            engine: URL.to_owned(),
            incarnation: 1,
            wire_modes: WireModes::GRPC,
            models: vec![MODEL.to_owned()],
            dp_size: 1,
            signals: Signals {
                events: true,
                ..Signals::default()
            },
            ..WorkerFacts::default()
        };
        let laid = objects.upsert(&store, facts, Registrant::Control);
        let row = laid.expect("a row for the worker").id();
        let worker = registry.get_by_url(URL).expect("an object for the row");
        let moved = Arc::<Notify>::default();
        let collector = KvEventCollector::new(Arc::new(CentralHost {
            inner: KvHost::new(objects),
            moved: Arc::clone(&moved),
        }));
        let events = SubscriptionKind::Events;
        collector.on_worker_added(&worker, events).await;
        Self {
            _store: store,
            tables,
            row,
            collector,
            moved,
        }
    }

    fn cursor(&self) -> Option<KvCursor> {
        self.tables.cursor(self.row, 0)
    }

    fn blocks(&self) -> usize {
        self.tables.indexed_blocks(self.row, 0)
    }

    fn score(&self, hashes: &[u64]) -> u32 {
        self.tables
            .overlaps(MODEL, hashes)
            .into_iter()
            .find_map(|(row, blocks)| (row == self.row).then_some(blocks))
            .unwrap_or(0)
    }
}

#[derive(Clone, Copy)]
pub(super) struct Setup {
    /// The batches the publisher keeps for replay.
    pub(super) buffer_steps: usize,
    /// The batches the relay keeps for a gateway that resumes.
    pub(super) history_batches: usize,
}

impl Default for Setup {
    fn default() -> Self {
        Self {
            buffer_steps: 1_000,
            history_batches: 1_000,
        }
    }
}

/// Both followers' scores of every prompt served so far, and how many blocks Grand Central holds.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct Lookups {
    scores: Vec<u32>,
    central_scores: Vec<u32>,
    central: usize,
}

/// One engine, its relay, and a gateway and a Grand Central that both follow it.
pub(super) struct Bed {
    pub(super) engine: Engine,
    pub(super) wire: Wire,
    setup: Setup,
    _publisher: JoinSet<()>,
    hub: Arc<FrameHub>,
    address: Address,
    relay: Option<RelayServer>,
    metrics: Arc<PrometheusHandle>,
    gateway: Gateway,
    central: Central,
    /// The wire's sequence for batch 1 of the engine's own count.
    first_sequence: u64,
    /// How many of the numbered prompts have been served.
    served: u32,
}

/// Runs `script` on a new bed for each wire and then checks that the worker's removal frees every
/// block.
pub(super) async fn on_both_wires(setup: Setup, script: impl AsyncFn(&mut Bed)) {
    for wire in [Wire::Vllm, Wire::Sglang] {
        let recorder = PrometheusBuilder::new().build_recorder();
        let _guard = metrics::set_default_local_recorder(&recorder);
        let mut bed = Bed::start(wire, setup, Arc::new(recorder.handle())).await;
        script(&mut bed).await;
        bed.assert_removal_frees_all().await;
    }
}

impl Bed {
    /// A bed whose engine has filled its cache and evicted, with both indexes equal to it.
    async fn start(wire: Wire, setup: Setup, metrics: Arc<PrometheusHandle>) -> Self {
        let engine = Engine::spawn(engine_params());
        let hub = Arc::new(FrameHub::new());
        let publisher = hub.attach(&engine, wire, setup.buffer_steps);
        let address = Address::default();
        let relay = RelayServer::start(&hub, &address, setup.history_batches);
        let gateway = Gateway::start(&address, &metrics).await;
        let central = Central::start(&address).await;
        let mut bed = Self {
            engine,
            wire,
            setup,
            _publisher: publisher,
            hub,
            address,
            relay: Some(relay),
            metrics,
            gateway,
            central,
            first_sequence: u64::from(wire == Wire::Sglang),
            served: 0,
        };
        bed.serve(12).await;
        assert!(
            bed.cached(0) < 4,
            "the first prompt's own blocks are evicted"
        );
        bed.settle().await;
        bed.assert_exact();
        bed
    }

    /// Serves `count` new prompts one after another; the engine publishes one batch for each.
    pub(super) async fn serve(&mut self, count: u32) {
        for id in self.served..self.served + count {
            answer(&self.engine, format!("r{id}"), prompt(id), None, None).await;
        }
        self.served += count;
    }

    /// The engine's own count of its KV batches, which a publisher restart moves.
    fn batches(&self) -> u64 {
        u64::try_from(self.engine.load_truth().num_kv_batches).expect("a count")
    }

    pub(super) fn last_sequence(&self) -> u64 {
        self.batches() + self.first_sequence - 1
    }

    pub(super) async fn restart_publisher_at(&mut self, sequence: u64) {
        self.engine
            .restart_publisher_at(sequence)
            .await
            .expect("a restarted publisher");
        self.first_sequence = u64::from(sequence > 0);
    }

    /// Another engine process with a cold cache takes over the endpoints, counting from `sequence`.
    pub(super) async fn replace_engine_at(&mut self, sequence: u64) {
        self.engine = Engine::spawn(engine_params());
        if self.wire == Wire::Sglang {
            // `restart_publisher_at` suppresses `run_frames`'s startup clear; queue it explicitly.
            self.engine.reset();
        }
        self.restart_publisher_at(sequence).await;
        let steps = self.setup.buffer_steps;
        self._publisher = self.hub.attach(&self.engine, self.wire, steps);
    }

    /// Ends the relay and its server; the followers redial until [`Self::start_relay`].
    pub(super) async fn stop_relay(&mut self) {
        let relay = self.relay.take().expect("a running relay");
        relay.stop(&self.address).await;
    }

    pub(super) fn start_relay(&mut self) {
        let history = self.setup.history_batches;
        self.relay = Some(RelayServer::start(&self.hub, &self.address, history));
    }

    fn relay(&self) -> &KvEventRelay {
        &self.relay.as_ref().expect("a running relay").relay
    }

    pub(super) async fn stop_followers(&self) {
        self.gateway.collector.stop().await;
        self.central.collector.stop().await;
    }

    /// Another gateway and another Grand Central, which hold nothing yet.
    pub(super) async fn start_followers(&mut self) {
        self.gateway = Gateway::start(&self.address, &self.metrics).await;
        self.central = Central::start(&self.address).await;
    }

    /// Holds the publisher's replay answers back until [`Self::release_replay`].
    pub(super) fn hold_replay(&self) {
        self.hub.hold_replay();
    }

    pub(super) async fn replay_asked(&self) {
        self.hub.replay_asked().await;
    }

    /// The replay requests since [`Self::hold_replay`].
    pub(super) fn replays_asked(&self) -> usize {
        self.hub.replays_asked()
    }

    pub(super) fn release_replay(&self) {
        self.hub.release_replay();
    }

    /// Waits until the relay's `count`, read each time it is ready for another live frame, is
    /// `want`.
    pub(super) async fn relay_counted(
        &self,
        what: &str,
        count: impl Fn(&RelayCounts) -> u64,
        want: u64,
    ) {
        let reached = || count(&self.relay().counts()) == want;
        self.hub.wait_moved(what, reached).await;
    }

    pub(super) fn relay_counts(&self) -> RelayCounts {
        self.relay().counts()
    }

    /// Waits until both followers' cursors stand on the engine's last batch in the relay's present
    /// incarnation.
    pub(super) async fn settle(&self) {
        let last = self.last_sequence();
        self.settle_at(last).await;
    }

    pub(super) async fn settle_at(&self, sequence: u64) {
        let there = |cursor: Option<KvCursor>| {
            cursor.is_some_and(|cursor| {
                cursor.applied == sequence
                    && cursor.publisher_incarnation == self.relay().incarnation()
                    && !cursor.replay_pending
            })
        };
        let host = &self.gateway.host;
        let what = format!("the gateway at sequence {sequence}");
        host.wait_for_within(LIMIT, &what, |host| there(host.cursor(0)))
            .await;
        let what = format!("Grand Central at sequence {sequence}");
        let central = || there(self.central.cursor());
        wait_for(&self.central.moved, LIMIT, &what, central).await;
    }

    pub(super) fn served(&self) -> u32 {
        self.served
    }

    pub(super) fn cached(&self, id: u32) -> u32 {
        self.engine.cached_tokens_for(&prompt(id)).cached_blocks
    }

    pub(super) fn score(&self, id: u32) -> u32 {
        let query = compute_request_content_hashes(&prompt(id), BLOCK);
        let scores = self.gateway.host.index().find_matches(&query, false).scores;
        scores.into_values().max().unwrap_or(0)
    }

    pub(super) fn central_score(&self, id: u32) -> u32 {
        let query: Vec<u64> = compute_request_content_hashes(&prompt(id), BLOCK)
            .into_iter()
            .map(|hash| hash.0)
            .collect();
        self.central.score(&query)
    }

    pub(super) fn lookups(&self) -> Lookups {
        Lookups {
            scores: (0..self.served).map(|id| self.score(id)).collect(),
            central_scores: (0..self.served).map(|id| self.central_score(id)).collect(),
            central: self.central.blocks(),
        }
    }

    /// The lookups `before` holds are answered the same now.
    pub(super) fn assert_still_answers(&self, before: &Lookups) {
        let mut now = self.lookups();
        now.scores.truncate(before.scores.len());
        now.central_scores.truncate(before.central_scores.len());
        assert_eq!(&now, before, "lookups during the fault");
    }

    /// The engine's blocks under the index's prefix hashes, which are not the engine's own keys.
    fn truth(&self) -> BTreeSet<u64> {
        let held: BTreeSet<u64> = self.engine.cache_keys().into_iter().collect();
        let named = (0..self.served).flat_map(|id| {
            let tokens = prompt(id);
            let query = compute_request_content_hashes(&tokens, BLOCK);
            Engine::block_keys(&tokens, BLOCK)
                .into_iter()
                .zip(request_prefix_hashes(&query))
        });
        let truth: BTreeSet<u64> = named
            .filter(|(key, _)| held.contains(key))
            .map(|(_, prefix)| prefix.0)
            .collect();
        assert_eq!(truth.len(), held.len(), "a block of no served prompt");
        truth
    }

    fn indexed(&self) -> BTreeSet<u64> {
        let blocks = self.gateway.host.index().debug_blocks();
        blocks.into_iter().map(|(.., hash)| hash.0).collect()
    }

    /// The gateway's blocks that the engine does not hold.
    pub(super) fn phantoms(&self) -> usize {
        self.indexed().difference(&self.truth()).count()
    }

    /// The engine's blocks that the gateway does not hold.
    pub(super) fn missing(&self) -> usize {
        self.truth().difference(&self.indexed()).count()
    }

    pub(super) fn assert_no_phantom(&self) {
        assert_eq!(self.phantoms(), 0, "blocks the engine does not hold");
        for id in 0..=self.served {
            let cached = self.cached(id);
            assert!(self.score(id) <= cached, "prompt {id} overrated");
            assert!(
                self.central_score(id) <= cached,
                "Grand Central prompt {id} overrated"
            );
        }
        assert!(self.central.blocks() <= self.truth().len());
    }

    pub(super) fn assert_none_missing(&self) {
        assert_eq!(self.missing(), 0, "blocks only the engine holds");
        for id in 0..=self.served {
            let cached = self.cached(id);
            assert!(self.score(id) >= cached, "prompt {id} underrated");
            assert!(
                self.central_score(id) >= cached,
                "Grand Central prompt {id} underrated"
            );
        }
        assert!(self.central.blocks() >= self.truth().len());
    }

    /// Both followers report whether the rank's state is known in full, the gateway's gauge too.
    pub(super) fn assert_degraded(&self, gateway: bool, central: bool) {
        let ranks = self.gateway.host.degraded_ranks();
        assert_eq!(ranks, usize::from(gateway), "the gateway's degraded ranks");
        let gauge = series_value(&self.metrics, "smg_kv_event_degraded_ranks", &[URL]);
        assert_eq!(gauge, Some(f64::from(u8::from(gateway))), "the gauge");
        let cursor = self.central.cursor().expect("a cursor");
        assert_eq!(cursor.degraded, central, "Grand Central's cursor");
    }

    /// No phantom, none missing, not degraded.
    pub(super) fn assert_exact(&self) {
        self.assert_no_phantom();
        self.assert_none_missing();
        self.assert_degraded(false, false);
    }

    async fn assert_removal_frees_all(&self) {
        assert!(!self.indexed().is_empty(), "blocks to free");
        self.gateway.collector.on_worker_removed(URL).await;
        self.central.collector.on_worker_removed(URL).await;
        let index = self.gateway.host.index();
        assert_eq!(index.current_size(), 0);
        let stats = index.chain_stats().expect("the chain index");
        assert_eq!((stats.blocks_live, stats.runs_live), (0, 0));
        assert_eq!(self.central.blocks(), 0);
        assert!((0..self.served).all(|id| self.central_score(id) == 0));
    }
}
