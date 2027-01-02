//! Faults of the connection between the relay's server and a gateway, and of one rank of several.

use std::{
    collections::BTreeSet,
    future::poll_fn,
    io, mem,
    pin::Pin,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
    task::{ready, Context, Poll, Waker},
    time::Duration,
};

use engine_servicer::{
    kv_events::{RankSource, RelayCounts, DEFAULT_HISTORY_BYTES},
    RelayConfig, ReplayFrameStream, SubFrameStream, ZmqFrameTransport,
};
use futures::future::BoxFuture;
use kv_index::{request_prefix_hashes, salt::namespaced_request_content_hashes, ContentHash};
use metrics_exporter_prometheus::{PrometheusBuilder, PrometheusHandle};
use mock_worker::{
    engine::{AdapterNamespace, Engine, EngineParams, KvCacheGroup, RequestNamespace},
    kv_zmq::Wire,
};
use parking_lot::Mutex;
use smg_grpc_client::{Channel, NoopTraceInjector, VllmEngineClient};
use smg_worker::{
    identity::basic::{ConnectionMode, StallReason, Worker},
    kv_events::{port::ResyncReason, KvEventCollector, SubscriptionKind},
    test_support::{no_health_check, LoadReaders, WorkerMonitor, WorkerRegistry},
    worker::WorkerType,
};
use tokio::{
    io::{AsyncRead, AsyncWrite, DuplexStream, ReadBuf},
    sync::Notify,
    task::JoinSet,
    time::{sleep, timeout, Instant},
};
use tonic::Status;

use super::{
    super::{
        connection_reset::{wait_for, TestHost},
        series_value,
    },
    harness::{answer, engine_params, prompt, Address, FrameHub, RelayServer, BLOCK, LIMIT, TOPIC},
};
use crate::{kv_events::index_backend::KvIndex, routers::grpc::backend_client::BasicWorkerBuilder};

const URL: &str = "grpc://line-a:9000";
const OTHER_URL: &str = "grpc://line-b:9000";
/// Silence after which a worker that pushes load records is taken for unreachable.
const STALE: Duration = Duration::from_secs(15);
const HEAL_LIMIT: Duration = Duration::from_secs(8);
const STEP: Duration = Duration::from_millis(50);

/// What a line does with the bytes the server sends.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum Replies {
    #[default]
    Flow,
    Held,
    Lost,
}

#[derive(Default)]
struct LineState {
    requests_held: bool,
    replies: Replies,
    resets: u64,
    wakers: Vec<Waker>,
}

/// The network between one gateway and the relay's server.
#[derive(Default)]
pub(super) struct Line {
    state: Mutex<LineState>,
    dials: AtomicUsize,
    dialed: Notify,
}

impl Line {
    fn change(&self, change: impl FnOnce(&mut LineState)) {
        let wakers = {
            let mut state = self.state.lock();
            change(&mut state);
            mem::take(&mut state.wakers)
        };
        wakers.into_iter().for_each(Waker::wake);
    }

    /// Reads the state and has the next change wake the caller.
    fn watch<T>(&self, cx: &Context<'_>, read: impl FnOnce(&LineState) -> T) -> T {
        let mut state = self.state.lock();
        if !state.wakers.iter().any(|w| w.will_wake(cx.waker())) {
            state.wakers.push(cx.waker().clone());
        }
        read(&state)
    }

    /// Holds reads, writes, and dials until healed; the server sees EOF only if the client drops.
    pub(super) fn partition(&self) {
        self.change(|state| {
            state.requests_held = true;
            state.replies = Replies::Held;
        });
    }

    /// The server hears the gateway; the gateway does not hear the server.
    pub(super) fn silence(&self, replies: Replies) {
        self.change(|state| state.replies = replies);
    }

    pub(super) fn heal(&self) {
        self.change(|state| {
            state.requests_held = false;
            state.replies = Replies::Flow;
        });
    }

    /// Fails every connection there is; the next dial opens another.
    pub(super) fn reset(&self) {
        self.change(|state| state.resets += 1);
    }

    pub(super) fn dials(&self) -> usize {
        self.dials.load(Ordering::Relaxed)
    }

    async fn dial(self: Arc<Self>, address: Address) -> io::Result<LineIo> {
        self.dials.fetch_add(1, Ordering::Relaxed);
        self.dialed.notify_waiters();
        let resets = poll_fn(|cx| {
            self.watch(cx, |state| {
                if state.requests_held {
                    Poll::Pending
                } else {
                    Poll::Ready(state.resets)
                }
            })
        })
        .await;
        Ok(LineIo {
            io: address.dial()?,
            line: self,
            resets,
        })
    }
}

/// The gateway's end of one connection over a [`Line`].
struct LineIo {
    io: DuplexStream,
    line: Arc<Line>,
    /// The line's resets when this connection was opened.
    resets: u64,
}

impl LineIo {
    fn watch<T>(&self, cx: &Context<'_>, read: impl FnOnce(&LineState) -> T) -> io::Result<T> {
        self.line.watch(cx, |state| {
            if state.resets == self.resets {
                Ok(read(state))
            } else {
                Err(io::ErrorKind::ConnectionReset.into())
            }
        })
    }
}

impl AsyncRead for LineIo {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        match self.watch(cx, |state| state.replies)? {
            Replies::Flow => Pin::new(&mut self.io).poll_read(cx, buf),
            Replies::Held => Poll::Pending,
            Replies::Lost => loop {
                let mut lost = [0; 4096];
                let mut lost = ReadBuf::new(&mut lost);
                ready!(Pin::new(&mut self.io).poll_read(cx, &mut lost))?;
                if lost.filled().is_empty() {
                    return Poll::Ready(Ok(()));
                }
            },
        }
    }
}

impl AsyncWrite for LineIo {
    fn poll_write(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        if self.watch(cx, |state| state.requests_held)? {
            return Poll::Pending;
        }
        Pin::new(&mut self.io).poll_write(cx, buf)
    }

    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.io).poll_flush(cx)
    }

    fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.io).poll_shutdown(cx)
    }
}

/// Each rank's publisher, behind an endpoint that is the rank's number.
struct RankHubs(Vec<Arc<FrameHub>>);

impl RankHubs {
    fn at(&self, endpoint: &str) -> &FrameHub {
        &self.0[endpoint.parse::<usize>().expect("a rank's endpoint")]
    }
}

impl ZmqFrameTransport for RankHubs {
    fn subscribe(
        &self,
        endpoint: &str,
        topic: &str,
    ) -> BoxFuture<'_, Result<Box<dyn SubFrameStream>, Status>> {
        self.at(endpoint).subscribe(endpoint, topic)
    }

    fn open_replay(
        &self,
        endpoint: &str,
        from: u64,
    ) -> BoxFuture<'_, Result<Box<dyn ReplayFrameStream>, String>> {
        self.at(endpoint).open_replay(endpoint, from)
    }
}

/// A prompt and the cache namespace it is asked in.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct Query {
    pub(super) tokens: Vec<u32>,
    pub(super) lora: Option<&'static str>,
    pub(super) salt: Option<&'static str>,
}

impl Query {
    pub(super) fn plain(tokens: Vec<u32>) -> Self {
        Self {
            tokens,
            ..Self::default()
        }
    }

    fn hashes(&self) -> Vec<ContentHash> {
        namespaced_request_content_hashes(&self.tokens, BLOCK, self.lora, self.salt)
    }

    fn namespace(&self) -> Option<Arc<RequestNamespace>> {
        let lora = Some(AdapterNamespace {
            id: Some(7),
            name: self.lora?.to_owned(),
        });
        Some(Arc::new(RequestNamespace {
            lora,
            media: Vec::new(),
        }))
    }

    pub(super) fn cached_blocks(&self, engine: &Engine) -> u32 {
        let namespace = self.namespace();
        let truth = engine.cached_tokens_in(&self.tokens, self.salt, namespace.as_deref());
        truth.cached_blocks
    }
}

/// A prompt of `blocks` blocks of its own and half a block.
pub(super) fn long_query(id: u32, blocks: usize) -> Query {
    let first = 50_000_000 + id * 100_000;
    Query::plain((first..).take(blocks * BLOCK + BLOCK / 2).collect())
}

#[derive(Clone)]
pub(super) struct Layout {
    pub(super) wire: Wire,
    pub(super) ranks: usize,
    pub(super) capacity_blocks: u64,
    pub(super) groups: Vec<KvCacheGroup>,
    /// The batches of each rank the relay keeps for a gateway that resumes.
    pub(super) history_batches: usize,
    /// The live batches a stream may fall behind; `None` is the relay's own default.
    pub(super) live_batches: Option<usize>,
}

impl Default for Layout {
    fn default() -> Self {
        Self {
            wire: Wire::Vllm,
            ranks: 1,
            capacity_blocks: 24,
            groups: vec![KvCacheGroup::full_attention()],
            history_batches: 1_000,
            live_batches: None,
        }
    }
}

pub(super) struct Rank {
    pub(super) engine: Engine,
    _publisher: JoinSet<()>,
    /// The wire's sequence for batch 1 of the engine's own count.
    first_sequence: u64,
    pub(super) served: Vec<Query>,
}

impl Rank {
    pub(super) fn last_sequence(&self) -> u64 {
        let batches = self.engine.load_truth().num_kv_batches;
        u64::try_from(batches).expect("a count") + self.first_sequence - 1
    }

    /// The prompts served and one more that shares its first two blocks with others.
    fn probes(&self) -> impl Iterator<Item = Query> + '_ {
        let unserved = Query::plain(prompt(900_000));
        self.served.iter().cloned().chain([unserved])
    }

    /// The engine's main blocks under the index's prefix hashes.
    fn blocks(&self) -> BTreeSet<u64> {
        let held: BTreeSet<u64> = self.engine.cache_keys().into_iter().collect();
        let mut blocks = BTreeSet::new();
        for query in &self.served {
            let hashes = request_prefix_hashes(&query.hashes()).into_iter();
            if query.lora.is_none() && query.salt.is_none() {
                let keys = Engine::block_keys(&query.tokens, BLOCK).into_iter();
                let named = keys.zip(hashes).filter(|(key, _)| held.contains(key));
                blocks.extend(named.map(|(_, hash)| hash.0));
            } else {
                let depth = query.cached_blocks(&self.engine) as usize;
                blocks.extend(hashes.take(depth).map(|hash| hash.0));
            }
        }
        assert_eq!(blocks.len(), held.len(), "a block of no served prompt");
        blocks
    }
}

/// An engine of one or more ranks and its relay, to which gateways connect over lines.
pub(super) struct Site {
    layout: Layout,
    pub(super) ranks: Vec<Rank>,
    hubs: Arc<RankHubs>,
    address: Address,
    relay: RelayServer,
    pub(super) metrics: Arc<PrometheusHandle>,
}

impl Site {
    fn start(layout: Layout, metrics: Arc<PrometheusHandle>) -> Self {
        let hubs: Vec<_> = (0..layout.ranks)
            .map(|_| Arc::new(FrameHub::new()))
            .collect();
        let ranks = hubs.iter().map(|hub| Self::rank(&layout, hub)).collect();
        let sources = (0_i32..).zip(&hubs).map(|(rank, _)| RankSource {
            rank,
            endpoint: rank.to_string(),
            replay_endpoint: Some(rank.to_string()),
            topic: None,
        });
        let mut config = RelayConfig::from_sources(sources.collect(), TOPIC);
        config.history_batches = layout.history_batches;
        config.history_bytes = DEFAULT_HISTORY_BYTES;
        let (hubs, address) = (Arc::new(RankHubs(hubs)), Address::default());
        let transport = Arc::clone(&hubs) as Arc<dyn ZmqFrameTransport>;
        let relay = RelayServer::serve(config, layout.live_batches, transport, &address);
        Self {
            layout,
            ranks,
            hubs,
            address,
            relay,
            metrics,
        }
    }

    fn rank(layout: &Layout, hub: &Arc<FrameHub>) -> Rank {
        let engine = Engine::spawn(EngineParams {
            kv_capacity_tokens: layout.capacity_blocks * BLOCK as u64,
            kv_cache_groups: layout.groups.clone(),
            ..engine_params()
        });
        let publisher = hub.attach(&engine, layout.wire, 1_000);
        Rank {
            engine,
            _publisher: publisher,
            first_sequence: u64::from(layout.wire == Wire::Sglang),
            served: Vec::new(),
        }
    }

    pub(super) async fn ask(&mut self, rank: usize, query: Query) {
        let served = &mut self.ranks[rank];
        let id = format!("r{rank}-{}", served.served.len());
        let (salt, namespace) = (query.salt.map(str::to_owned), query.namespace());
        answer(&served.engine, id, query.tokens.clone(), salt, namespace).await;
        served.served.push(query);
    }

    /// Asks `rank` for `count` new prompts one after another; it publishes one batch for each.
    /// Prompts of every rank begin with the same few pairs of blocks.
    pub(super) async fn serve(&mut self, rank: usize, count: u32) {
        for _ in 0..count {
            let next = u32::try_from(rank * 1_000 + self.ranks[rank].served.len());
            let query = Query::plain(prompt(next.expect("a prompt's number")));
            self.ask(rank, query).await;
        }
    }

    /// The engine drops its cache, and its publisher starts over from 0.
    pub(super) async fn restart_cleared(&mut self, rank: usize) {
        let rank = &mut self.ranks[rank];
        rank.engine.reset();
        rank.engine
            .restart_publisher_at(0)
            .await
            .expect("a restarted publisher");
        rank.first_sequence = 0;
    }

    /// Another process with a cold cache takes over the rank's endpoints, counting from its start.
    fn replace_engine(&mut self, rank: usize) {
        let replaced = Self::rank(&self.layout, &self.hubs.0[rank]);
        let served = mem::replace(&mut self.ranks[rank], replaced).served;
        self.ranks[rank].served = served;
    }

    pub(super) fn relay_counts(&self) -> RelayCounts {
        self.relay.relay.counts()
    }

    fn cut_next_snapshot(&self) {
        self.relay.snapshot_cuts.store(1, Ordering::Relaxed);
    }

    pub(super) async fn client(&self, line: &Arc<Line>) -> VllmEngineClient {
        let (address, line) = (self.address.clone(), Arc::clone(line));
        let connector = move || Arc::clone(&line).dial(address.clone());
        let channel = Channel::connect_with_connector(connector).await;
        let channel = channel.expect("dial the relay's server");
        VllmEngineClient::from_channel(channel, Arc::new(NoopTraceInjector))
    }

    pub(super) async fn worker(&self, url: &str, line: &Arc<Line>) -> BasicWorkerBuilder {
        BasicWorkerBuilder::new(url)
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .health_config(no_health_check())
            .engine_connection(self.client(line).await)
    }

    /// A gateway with an open connection and no subscription yet.
    async fn connect(&self, url: &'static str) -> Gateway {
        let line = Arc::<Line>::default();
        let worker: Arc<dyn Worker> = Arc::new(self.worker(url, &line).await.build());
        let monitor = watch_liveness(&[&worker]);
        let label = format!("worker=\"{url}\"");
        let host = Arc::new(TestHost::new(Arc::clone(&self.metrics), label));
        let collector = KvEventCollector::new(Arc::clone(&host));
        collector.set_load_sink(&monitor);
        Gateway {
            url,
            line,
            worker,
            host,
            collector,
            monitor,
        }
    }

    /// A gateway that follows the relay from nothing.
    pub(super) async fn follow(&self, url: &'static str) -> Gateway {
        let gateway = self.connect(url).await;
        gateway.subscribe().await;
        gateway
    }

    /// Waits until the gateway has applied every rank's last batch.
    pub(super) async fn settle(&self, gateway: &Gateway) {
        for (rank, sequence) in (0..).zip(self.ranks.iter().map(Rank::last_sequence)) {
            let what = format!("{} at sequence {sequence} of rank {rank}", gateway.url);
            let there = |host: &TestHost| {
                host.cursor(rank).is_some_and(|cursor| {
                    cursor.applied == sequence
                        && cursor.publisher_incarnation == self.relay.relay.incarnation()
                        && !cursor.replay_pending
                })
            };
            gateway.host.wait_for_within(LIMIT, &what, there).await;
        }
    }

    pub(super) fn blocks(&self) -> BTreeSet<u64> {
        self.ranks.iter().flat_map(Rank::blocks).collect()
    }

    /// The score of every prompt served so far.
    pub(super) fn lookups(&self, index: &KvIndex) -> Vec<u32> {
        let served = self.ranks.iter().flat_map(|rank| &rank.served);
        served.map(|query| score(index, query)).collect()
    }

    /// The index holds the blocks the ranks hold, and scores a prompt as the best of them does.
    pub(super) fn assert_index(&self, index: &KvIndex) {
        let (held, indexed) = (self.blocks(), indexed(index));
        assert_eq!(indexed.difference(&held).count(), 0, "phantom blocks");
        assert_eq!(held.difference(&indexed).count(), 0, "missing blocks");
        for query in self.ranks.iter().flat_map(Rank::probes) {
            let cached = self.ranks.iter().map(|r| query.cached_blocks(&r.engine));
            assert_eq!(Some(score(index, &query)), cached.max(), "{query:?}");
        }
    }

    /// The index is exact, no rank is degraded and the worker is in service.
    pub(super) fn assert_exact(&self, gateway: &Gateway) {
        self.assert_index(gateway.host.index());
        assert_eq!(gateway.host.degraded_ranks(), 0);
        let gauge = "smg_kv_event_degraded_ranks";
        assert_eq!(
            series_value(&self.metrics, gauge, &[gateway.url]),
            Some(0.0)
        );
        assert_eq!(gateway.worker.stall_reason(), None);
    }
}

/// Registers `workers` with a monitor that judges their liveness and polls none of them.
pub(super) fn watch_liveness(workers: &[&Arc<dyn Worker>]) -> Arc<WorkerMonitor> {
    let registry = Arc::new(WorkerRegistry::new());
    for worker in workers {
        let id = registry.register(Arc::clone(worker));
        id.expect("a registered worker");
    }
    let loads = Arc::new(LoadReaders::Blind);
    let monitor = Arc::new(WorkerMonitor::new(registry, loads, 60, false, true));
    monitor.start_event_loop();
    monitor
}

pub(super) fn indexed(index: &KvIndex) -> BTreeSet<u64> {
    let blocks = index.debug_blocks().into_iter();
    blocks.map(|(.., hash)| hash.0).collect()
}

/// How many leading blocks of `query` the index credits, after the cap of the cache groups.
pub(super) fn score(index: &KvIndex, query: &Query) -> u32 {
    let hashes = query.hashes();
    let mut overlap = index.find_matches(&hashes, false);
    index.cap_by_groups(&hashes, BLOCK, &mut overlap);
    overlap.scores.into_values().max().unwrap_or(0)
}

pub(super) struct Gateway {
    url: &'static str,
    pub(super) line: Arc<Line>,
    pub(super) worker: Arc<dyn Worker>,
    host: Arc<TestHost>,
    collector: KvEventCollector<TestHost>,
    monitor: Arc<WorkerMonitor>,
}

impl Gateway {
    async fn subscribe(&self) {
        let events = SubscriptionKind::Events;
        self.collector.on_worker_added(&self.worker, events).await;
    }

    pub(super) fn index(&self) -> &KvIndex {
        self.host.index()
    }

    fn resyncs(&self) -> Vec<ResyncReason> {
        let resyncs = self.host.resyncs().into_iter();
        let reasons = resyncs.map(|(reason, ..)| reason);
        reasons.filter(|&r| r != ResyncReason::Snapshot).collect()
    }

    /// Lets `time` pass, in which the worker stays as reachable as it is and lookups answer alike.
    async fn hold_for(&self, site: &Site, time: Duration) {
        let (stall, before) = (self.worker.stall_reason(), site.lookups(self.index()));
        let end = Instant::now() + time;
        while Instant::now() < end {
            sleep(STEP).await;
            assert_eq!(self.worker.stall_reason(), stall);
            assert_eq!(site.lookups(self.index()), before);
        }
    }

    pub(super) async fn stop(self) {
        self.collector.on_worker_removed(self.url).await;
        assert_eq!(self.index().current_size(), 0);
        let stats = self.index().chain_stats().expect("the chain index");
        assert_eq!((stats.blocks_live, stats.runs_live), (0, 0));
        self.monitor.stop().await;
    }
}

/// Waits for the worker's stall to come or go, and says how long that took.
pub(super) async fn until_stalled(worker: &Arc<dyn Worker>, stalled: bool) -> Duration {
    let start = Instant::now();
    let changed = async {
        while worker.stall_reason().is_some() != stalled {
            sleep(STEP).await;
        }
    };
    let what = format!("the worker's stall to be {stalled}");
    timeout(LIMIT, changed).await.expect(&what);
    start.elapsed()
}

/// The worker is given up on once it has been silent for the stale threshold, no earlier.
pub(super) async fn assert_goes_stale(worker: &Arc<dyn Worker>) -> Duration {
    assert_eq!(worker.stall_reason(), None);
    let silent = until_stalled(worker, true).await;
    assert_eq!(worker.stall_reason(), Some(StallReason::Unreachable));
    assert!(silent >= STALE && silent < STALE + Duration::from_secs(1));
    silent
}

pub(super) async fn assert_clears_on_heal(worker: &Arc<dyn Worker>) {
    let cleared = until_stalled(worker, false).await;
    assert!(
        cleared < HEAL_LIMIT,
        "worker stayed stalled for {cleared:?} after heal"
    );
}

/// Runs `script` on a new site whose ranks have each served twelve prompts and a gateway that
/// equals them, and then checks that the worker's removal frees every block.
pub(super) async fn on(layout: Layout, script: impl AsyncFn(&mut Site, &Gateway)) {
    let recorder = PrometheusBuilder::new().build_recorder();
    let _guard = metrics::set_default_local_recorder(&recorder);
    let mut site = Site::start(layout, Arc::new(recorder.handle()));
    let gateway = site.follow(URL).await;
    for rank in 0..site.ranks.len() {
        site.serve(rank, 12).await;
    }
    site.settle(&gateway).await;
    site.assert_exact(&gateway);
    script(&mut site, &gateway).await;
    gateway.stop().await;
}

#[tokio::test(start_paused = true)]
async fn a_reset_connection_is_replaced_and_nothing_is_missed() {
    for ranks in [1, 2] {
        let layout = Layout {
            ranks,
            ..Layout::default()
        };
        on(layout, async |site, gateway| {
            let before = site.lookups(gateway.index());
            let (dials, refused) = (gateway.line.dials(), site.relay_counts().out_of_range);
            gateway.line.partition();
            gateway.line.reset();
            wait_for(&gateway.line.dialed, LIMIT, "redial after reset", || {
                gateway.line.dials() > dials
            })
            .await;
            assert_eq!(site.lookups(gateway.index()), before);
            for rank in 0..ranks {
                site.serve(rank, 3).await;
            }
            gateway.line.heal();
            site.settle(gateway).await;
            site.assert_exact(gateway);
            assert_eq!(gateway.line.dials(), dials + 1);
            // A cursor names one rank's sequence, so with two every rank starts over.
            let several = ranks > 1;
            let refused = site.relay_counts().out_of_range - refused;
            assert_eq!(refused, u64::from(several));
            let resyncs = [ResyncReason::OutOfRange];
            assert_eq!(gateway.resyncs(), resyncs[..usize::from(several)]);
        })
        .await;
    }
}

#[tokio::test(start_paused = true)]
async fn a_five_second_partition_neither_stalls_the_worker_nor_costs_the_stream() {
    on(Layout::default(), async |site, gateway| {
        let dials = gateway.line.dials();
        let subscribed = site.relay_counts().served_from_history;
        let before_blocks = indexed(gateway.index());
        let before_cursor = gateway.host.cursor(0).expect("a cursor").applied;
        gateway.line.partition();
        site.serve(0, 6).await;
        gateway.hold_for(site, Duration::from_secs(5)).await;
        assert_eq!(indexed(gateway.index()), before_blocks);
        assert_eq!(
            gateway.host.cursor(0).map(|cursor| cursor.applied),
            Some(before_cursor)
        );
        assert_ne!(
            indexed(gateway.index()),
            site.blocks(),
            "nothing passes the partition"
        );

        gateway.line.heal();
        site.settle(gateway).await;
        site.assert_exact(gateway);
        assert_eq!(gateway.line.dials(), dials);
        assert_eq!(site.relay_counts().served_from_history, subscribed);
        assert_eq!(gateway.resyncs(), []);
    })
    .await;
}

#[tokio::test(start_paused = true)]
async fn a_gateway_that_subscribes_into_a_partition_retries_until_it_heals() {
    on(Layout::default(), async |site, gateway| {
        let late = site.connect(OTHER_URL).await;
        late.line.partition();
        late.subscribe().await;
        site.serve(0, 3).await;
        // The first call to go unanswered for its two seconds is a failed contact.
        let unanswered = until_stalled(&late.worker, true).await;
        assert!(unanswered >= Duration::from_secs(2) && unanswered < Duration::from_secs(3));
        late.hold_for(site, Duration::from_secs(5) - unanswered)
            .await;
        assert_eq!(late.host.cursor(0), None);
        site.settle(gateway).await;
        site.assert_exact(gateway);

        late.line.heal();
        assert_clears_on_heal(&late.worker).await;
        site.settle(&late).await;
        site.assert_exact(&late);
        assert_eq!(late.resyncs(), []);
        late.stop().await;
    })
    .await;
}

#[tokio::test(start_paused = true)]
async fn a_sixty_second_partition_marks_the_worker_stale_until_a_snapshot_rebuilds_it() {
    let layout = Layout {
        history_batches: 4,
        ..Layout::default()
    };
    on(layout, async |site, gateway| {
        let (dials, counts) = (gateway.line.dials(), site.relay_counts());
        site.serve(0, 1).await;
        site.settle(gateway).await;
        gateway.line.partition();
        site.serve(0, 8).await;
        let silent = assert_goes_stale(&gateway.worker).await;
        let rest = Duration::from_secs(60) - silent;
        gateway.hold_for(site, rest).await;
        // The keepalive gave the connection up, and the dials after it went unanswered.
        assert!(gateway.line.dials() > dials);

        gateway.line.heal();
        assert_clears_on_heal(&gateway.worker).await;
        site.settle(gateway).await;
        site.assert_exact(gateway);
        assert_eq!(gateway.resyncs(), [ResyncReason::OutOfRange]);
        let now = site.relay_counts();
        assert_eq!(now.served_snapshots, counts.served_snapshots + 1);
    })
    .await;
}

/// `history_batches` decides whether what a slow gateway missed is still there for it.
async fn slow_gateway(history_batches: usize, resyncs: &[ResyncReason]) {
    let layout = Layout {
        capacity_blocks: 600,
        history_batches,
        live_batches: Some(2),
        ..Layout::default()
    };
    on(layout, async |site, gateway| {
        let slow = site.follow(OTHER_URL).await;
        site.settle(&slow).await;
        let (before, counts) = (site.lookups(slow.index()), site.relay_counts());
        slow.line.silence(Replies::Held);
        // More than the connection's windows and buffers take in before the server has to wait.
        for id in 0..40 {
            site.ask(0, long_query(id, 240)).await;
            site.settle(gateway).await;
        }
        site.assert_exact(gateway);
        let still = site.lookups(slow.index());
        assert_eq!(still[..before.len()], before);

        slow.line.heal();
        site.settle(&slow).await;
        site.assert_exact(&slow);
        assert_eq!(slow.resyncs(), resyncs);
        assert_eq!(gateway.resyncs(), []);
        let now = site.relay_counts();
        assert_eq!(
            now.served_from_history, counts.served_from_history,
            "refilled in place without opening a history-resume stream"
        );
        assert_eq!(
            now.served_snapshots,
            counts.served_snapshots + u64::from(!resyncs.is_empty())
        );
        let lagged = now.subscribers_lagged - counts.subscribers_lagged;
        assert!(lagged > 0, "the slow stream fell behind the live channel");
        slow.stop().await;
    })
    .await;
}

#[tokio::test(start_paused = true)]
async fn a_slow_gateway_is_refilled_from_the_history() {
    slow_gateway(1_000, &[]).await;
}

#[tokio::test(start_paused = true)]
async fn a_gateway_slower_than_the_history_rebuilds_from_a_snapshot() {
    slow_gateway(4, &[ResyncReason::DataLoss]).await;
}

#[tokio::test(start_paused = true)]
async fn a_stream_whose_bytes_are_lost_recovers_at_the_next_batch() {
    on(Layout::default(), async |site, gateway| {
        let dials = gateway.line.dials();
        site.serve(0, 1).await;
        site.settle(gateway).await;
        let subscribed = site.relay_counts().served_from_history;
        let before_cursor = gateway.host.cursor(0).expect("a cursor").applied;
        gateway.line.silence(Replies::Lost);
        site.serve(0, 4).await;
        // Short of the twenty silent seconds that end the stream.
        assert_goes_stale(&gateway.worker).await;

        gateway.line.heal();
        assert_clears_on_heal(&gateway.worker).await;
        assert_eq!(site.relay_counts().served_from_history, subscribed);
        assert_eq!(
            gateway.host.cursor(0).map(|cursor| cursor.applied),
            Some(before_cursor)
        );
        // The next batch shows the gap.
        site.serve(0, 1).await;
        site.settle(gateway).await;
        site.assert_exact(gateway);
        assert_eq!(gateway.line.dials(), dials);
        assert_eq!(site.relay_counts().served_from_history, subscribed + 1);
        assert_eq!(
            series_value(
                &site.metrics,
                "smg_kv_event_gaps_total",
                &[gateway.url, "replay_requested"],
            ),
            Some(1.0)
        );
        assert_eq!(gateway.resyncs(), []);
    })
    .await;
}

#[tokio::test(start_paused = true)]
async fn a_silent_stream_is_replaced_once_a_new_ones_headers_arrive() {
    on(Layout::default(), async |site, gateway| {
        site.serve(0, 1).await;
        site.settle(gateway).await;
        let subscribed = site.relay_counts().served_from_history;
        gateway.line.silence(Replies::Held);
        site.serve(0, 4).await;
        let silent = assert_goes_stale(&gateway.worker).await;
        gateway
            .hold_for(site, Duration::from_secs(30) - silent)
            .await;
        // The silent stream was given up, and the server has answered others unheard.
        assert!(site.relay_counts().served_from_history > subscribed);

        gateway.line.heal();
        assert_clears_on_heal(&gateway.worker).await;
        site.settle(gateway).await;
        site.assert_exact(gateway);
        assert_eq!(gateway.resyncs(), []);
    })
    .await;
}

#[tokio::test(start_paused = true)]
async fn one_restarted_rank_is_freed_while_the_other_goes_on() {
    let layout = Layout {
        ranks: 2,
        ..Layout::default()
    };
    on(layout, async |site, gateway| {
        site.replace_engine(1);
        for _ in 0..3 {
            site.serve(0, 1).await;
            let sequence = site.ranks[0].last_sequence();
            let applied = |host: &TestHost| host.cursor(0).is_some_and(|c| c.applied == sequence);
            gateway
                .host
                .wait_for_within(LIMIT, "rank 0's batch", applied)
                .await;
            for query in &site.ranks[0].served {
                let cached = query.cached_blocks(&site.ranks[0].engine);
                assert!(score(gateway.index(), query) >= cached);
            }
        }
        assert_eq!(gateway.resyncs(), []);
        let gone = site.ranks[1]
            .served
            .last()
            .expect("a served prompt")
            .clone();
        assert_eq!(score(gateway.index(), &gone), 4);

        // The new process's first batch tells of the restart, and both ranks are rebuilt.
        site.serve(1, 3).await;
        site.serve(0, 1).await;
        site.settle(gateway).await;
        site.assert_exact(gateway);
        assert!(score(gateway.index(), &gone) <= 2);
        assert_eq!(gateway.resyncs(), [ResyncReason::DataLoss]);
        assert_eq!(site.relay_counts().publisher_restarts, 1);
        assert_eq!(site.relay_counts().gap_batches_lost, 0);
    })
    .await;
}

#[tokio::test(start_paused = true)]
async fn a_snapshot_cut_after_its_first_chunk_is_asked_for_again() {
    for ranks in [1, 2] {
        let layout = Layout {
            ranks,
            capacity_blocks: 3_000,
            history_batches: 4,
            ..Layout::default()
        };
        on(layout, async |site, gateway| {
            // One rank's snapshot takes a second chunk past 2,048 blocks.
            site.ask(0, long_query(0, 2_100)).await;
            site.settle(gateway).await;
            let served = site.relay_counts().served_snapshots;
            site.cut_next_snapshot();
            gateway.line.reset();
            for rank in 0..ranks {
                site.serve(rank, 8).await;
            }
            site.settle(gateway).await;
            site.assert_exact(gateway);
            assert_eq!(site.relay_counts().served_snapshots, served + 2);
            let resyncs = [ResyncReason::OutOfRange, ResyncReason::SnapshotAbandoned];
            assert_eq!(gateway.resyncs(), resyncs);
        })
        .await;
    }
}
