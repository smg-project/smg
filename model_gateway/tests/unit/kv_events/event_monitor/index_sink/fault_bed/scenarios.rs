//! The bed's faults over cache groups, ranks, namespaces, media, the policy's three kinds of
//! index, and real sockets.

use std::{collections::BTreeMap, sync::Arc, time::Duration};

use engine_servicer::{
    kv_events::{RankSource, DEFAULT_HISTORY_BYTES},
    vllm::VllmModelInfo,
    KvEventRelay, RelayConfig, ServicerConfig, VllmInProcessServicer, VllmServicerConfig,
};
use futures::StreamExt;
use metrics_exporter_prometheus::PrometheusBuilder;
use mock_worker::{
    config::Config,
    engine::{BlockMedia, EngineParams, KvCacheGroup, RequestNamespace},
    kv_zmq::{bind_ephemeral, KvZmqConfig, Wire},
    zmq::serve_until_with_kv,
};
use openai_protocol::model_card::ModelCard;
use smg_grpc_client::{
    common_proto::{kv_block_extra_key::Key, kv_cache_event::Data, KvBlocksStored},
    vllm_proto::{
        generate_request::Input, generate_response, GenerateRequest, SamplingParams, TokenizedInput,
    },
    VllmEngineClient,
};
use smg_worker::{
    identity::basic::{ConnectionMode, StallReason, Worker},
    kv_events::{KvEventCollector, SubscriptionKind},
    test_support::no_health_check,
    worker::{RuntimeType, WorkerType},
};
use tokio::{
    net::TcpListener,
    sync::{oneshot, watch},
    task::JoinSet,
    time::{sleep, timeout},
};

use super::{
    super::{connection_reset::TestHost, series_value},
    harness::{answer, engine_params, prompt, BLOCK, LIMIT, TOPIC},
    transport_faults::{
        assert_clears_on_heal, assert_goes_stale, indexed, long_query, on, score, watch_liveness,
        Gateway, Layout, Line, Query, Replies, Site,
    },
};
use crate::{
    kv_events::event_monitor::KvEventMonitor,
    policies::{CacheAwareConfig, CacheAwarePolicy, LoadBalancingPolicy, SelectWorkerInfo},
    routers::grpc::backend_client::BasicWorkerBuilder,
};

/// Loses `queries.len()` batches of `rank` that its publisher can replay, and shows the gap.
async fn lose_and_replay(site: &mut Site, gateway: &Gateway, rank: usize, queries: Vec<Query>) {
    let lost = u32::try_from(queries.len()).expect("a count");
    let recovered = site.relay_counts().gap_batches_recovered;
    site.ranks[rank].engine.fault_drop(lost);
    for query in queries {
        site.ask(rank, query).await;
    }
    site.serve(rank, 1).await;
    site.settle(gateway).await;
    let recovered = site.relay_counts().gap_batches_recovered - recovered;
    assert_eq!(recovered, u64::from(lost));
    site.assert_exact(gateway);
}

async fn restart_cleared(site: &mut Site, gateway: &Gateway, rank: usize, queries: Vec<Query>) {
    site.restart_cleared(rank).await;
    for query in queries {
        site.ask(rank, query).await;
    }
    site.settle(gateway).await;
    assert_eq!(site.relay_counts().publisher_restarts, 1);
    site.assert_exact(gateway);
}

fn plain(ids: impl IntoIterator<Item = u32>) -> Vec<Query> {
    let prompts = ids.into_iter().map(prompt);
    prompts.map(Query::plain).collect()
}

/// Full attention alone, and with a window of two blocks beside it.
fn group_layouts() -> [Layout; 2] {
    let window = KvCacheGroup {
        kind: "sliding_window".to_owned(),
        sliding_window: 2 * BLOCK as u32,
    };
    [
        Layout::default(),
        Layout {
            groups: vec![KvCacheGroup::full_attention(), window],
            ..Layout::default()
        },
    ]
}

/// A window keeps a prompt's last blocks alone, so a prompt that shares only the first two finds
/// them in the main group and may not use them.
fn assert_window_caps(site: &Site, gateway: &Gateway, layout: &Layout) {
    let query = Query::plain(prompt(900_000));
    let main = site.blocks();
    let shared = kv_index::compute_request_content_hashes(&query.tokens[..2 * BLOCK], BLOCK);
    let hashes = kv_index::request_prefix_hashes(&shared);
    assert!(hashes.iter().all(|hash| main.contains(&hash.0)));
    let want = if layout.groups.len() > 1 { 0 } else { 2 };
    assert_eq!(score(gateway.index(), &query), want);
}

#[tokio::test(start_paused = true)]
async fn lost_batches_are_replayed_with_and_without_a_window_group() {
    for layout in group_layouts() {
        on(layout.clone(), async |site, gateway| {
            lose_and_replay(site, gateway, 0, plain(100..104)).await;
            assert_window_caps(site, gateway, &layout);
        })
        .await;
    }
}

#[tokio::test(start_paused = true)]
async fn a_publisher_restart_rebuilds_with_and_without_a_window_group() {
    for layout in group_layouts() {
        on(layout.clone(), async |site, gateway| {
            restart_cleared(site, gateway, 0, plain(100..105)).await;
            assert_window_caps(site, gateway, &layout);
        })
        .await;
    }
}

#[tokio::test(start_paused = true)]
async fn a_long_partition_rebuilds_with_and_without_a_window_group() {
    for layout in group_layouts() {
        let layout = Layout {
            history_batches: 4,
            ..layout
        };
        on(layout.clone(), async |site, gateway| {
            let snapshots = site.relay_counts().served_snapshots;
            gateway.line.partition();
            site.serve(0, 8).await;
            sleep(Duration::from_secs(60)).await;
            assert_eq!(
                gateway.worker.stall_reason(),
                Some(StallReason::Unreachable)
            );
            gateway.line.heal();
            assert_clears_on_heal(&gateway.worker).await;
            site.settle(gateway).await;
            assert_eq!(site.relay_counts().served_snapshots, snapshots + 1);
            site.assert_exact(gateway);
            assert_window_caps(site, gateway, &layout);
        })
        .await;
    }
}

#[tokio::test(start_paused = true)]
async fn lost_batches_of_one_rank_leave_the_other_rank_alone() {
    let layout = Layout {
        ranks: 2,
        ..Layout::default()
    };
    on(layout, async |site, gateway| {
        site.serve(0, 2).await;
        lose_and_replay(site, gateway, 1, plain(1_100..1_104)).await;
        let counts = site.relay_counts();
        assert_eq!((counts.publisher_gaps, counts.gap_batches_lost), (1, 0));
        site.serve(0, 2).await;
        site.settle(gateway).await;
        site.assert_exact(gateway);
    })
    .await;
}

const NAMESPACES: [(Option<&str>, Option<&str>); 4] = [
    (None, None),
    (None, Some("tenant-1")),
    (Some("adapter-a"), None),
    (Some("adapter-a"), Some("tenant-1")),
];

/// Prompt `id` once in each namespace.
fn in_every_namespace(id: u32) -> Vec<Query> {
    let query = |(lora, salt)| Query {
        tokens: prompt(id),
        lora,
        salt,
    };
    NAMESPACES.map(query).into()
}

/// Prompt `id`, served in every namespace, is found in each and in no other.
fn assert_apart(gateway: &Gateway, id: u32) {
    for query in in_every_namespace(id) {
        assert_eq!(score(gateway.index(), &query), 4, "{query:?}");
    }
    for (lora, salt) in [
        (Some("adapter-b"), None),
        (None, Some("tenant-2")),
        (Some("adapter-a"), Some("tenant-2")),
        (Some("tenant-1"), None),
    ] {
        let tokens = prompt(id);
        let query = Query { tokens, lora, salt };
        assert_eq!(score(gateway.index(), &query), 0, "{query:?}");
    }
}

#[tokio::test(start_paused = true)]
async fn namespaces_stay_apart_through_a_replay_a_restart_and_a_new_gateway() {
    let layout = Layout {
        capacity_blocks: 40,
        ..Layout::default()
    };
    on(layout, async |site, gateway| {
        lose_and_replay(site, gateway, 0, in_every_namespace(100)).await;
        assert_apart(gateway, 100);

        restart_cleared(site, gateway, 0, in_every_namespace(101)).await;
        assert_apart(gateway, 101);
        assert!(in_every_namespace(100)
            .iter()
            .all(|query| score(gateway.index(), query) == 0));

        for query in in_every_namespace(102) {
            site.ask(0, query).await;
        }
        let new = site.follow("grpc://line-c:9000").await;
        site.settle(&new).await;
        site.assert_exact(&new);
        assert_apart(&new, 101);
        assert_apart(&new, 102);
        new.stop().await;
    })
    .await;
}

/// Every block the relay sends a gateway that starts now, up to the engine's last batch.
async fn stored_on_the_stream(site: &Site, last: u64) -> Vec<KvBlocksStored> {
    let client = site.client(&Arc::<Line>::default()).await;
    let read = async {
        let mut stream = client.subscribe_kv_events(0).await.expect("a stream");
        let mut stored = Vec::new();
        loop {
            let batch = stream.message().await.expect("a batch").expect("a batch");
            for event in batch.events {
                if let Some(Data::Stored(blocks)) = event.data {
                    stored.push(blocks);
                }
            }
            if batch.sequence_number == last {
                return stored;
            }
        }
    };
    timeout(LIMIT, read).await.expect("the engine's last batch")
}

/// Observed gap, not a promise: the SGLang wire names an adapter by `lora_id` alone, so its blocks
/// reach the gateway with no name, and the index keeps them where a plain prompt finds them.
#[tokio::test(start_paused = true)]
async fn an_sglang_adapters_blocks_arrive_with_an_id_and_no_name() {
    let layout = Layout {
        wire: Wire::Sglang,
        ..Layout::default()
    };
    on(layout, async |site, gateway| {
        let adapter = Query {
            tokens: prompt(100),
            lora: Some("adapter-a"),
            salt: None,
        };
        site.ask(0, adapter.clone()).await;
        site.settle(gateway).await;

        let last = site.ranks[0].last_sequence();
        let stored = stored_on_the_stream(site, last).await;
        let with_id = |stored: &&KvBlocksStored| {
            let mut blocks = stored.blocks.iter();
            blocks.all(|block| block.lora_id == Some(7))
        };
        let named: Vec<_> = stored.iter().filter(with_id).collect();
        assert_eq!(named.iter().map(|s| s.blocks.len()).sum::<usize>(), 4);
        assert!(named.iter().all(|stored| stored.lora_name.is_none()));

        let same_tokens = Query::plain(prompt(100));
        let engine = &site.ranks[0].engine;
        assert_eq!(adapter.cached_blocks(engine), 4);
        assert_eq!(score(gateway.index(), &adapter), 0);
        assert!(same_tokens.cached_blocks(engine) <= 2);
        assert_eq!(score(gateway.index(), &same_tokens), 4);
    })
    .await;
}

/// The index does not read media keys, so this holds the stream and the engine alone to them.
#[tokio::test(start_paused = true)]
async fn replayed_batches_keep_their_media_keys() {
    let image = |identifier: &str| {
        let media = BlockMedia {
            identifier: identifier.to_owned(),
            offset: 20,
            length: 20,
        };
        Arc::new(RequestNamespace {
            lora: None,
            media: vec![media],
        })
    };
    on(Layout::default(), async |site, gateway| {
        let engine = site.ranks[0].engine.clone();
        engine.reset();
        engine.fault_drop(2);
        for name in ["image-a", "image-b"] {
            let namespace = Some(image(name));
            answer(&engine, name.to_owned(), prompt(100), None, namespace).await;
        }
        answer(&engine, "text".to_owned(), prompt(101), None, None).await;
        site.settle(gateway).await;
        assert_eq!(site.relay_counts().gap_batches_recovered, 2);

        let last = site.ranks[0].last_sequence();
        let mut keys = BTreeMap::<String, Vec<i64>>::new();
        for block in stored_on_the_stream(site, last)
            .await
            .into_iter()
            .flat_map(|stored| stored.blocks)
        {
            for key in block.extra_keys {
                match key.key.expect("a key") {
                    Key::Multimodal(key) => {
                        keys.entry(key.identifier).or_default().push(key.offset);
                    }
                    other => panic!("no such key was sent: {other:?}"),
                }
            }
        }
        // The image starts 4 tokens into the second block and 12 before the third.
        let offsets = |name: &str| (name.to_owned(), vec![4, -12]);
        let want = BTreeMap::from([offsets("image-a"), offsets("image-b")]);
        assert_eq!(keys, want);

        let cached = |namespace: Option<&RequestNamespace>| {
            let truth = engine.cached_tokens_in(&prompt(100), None, namespace);
            truth.cached_blocks
        };
        for (name, blocks) in [("image-a", 4), ("image-b", 4), ("image-c", 1)] {
            assert_eq!(cached(Some(&image(name))), blocks, "{name}");
        }
        assert_eq!(cached(None), 1, "only the block before the image is shared");
    })
    .await;
}

/// A model's workers and a prompt that the policy routes among them.
struct Pool {
    workers: [Arc<dyn Worker>; 2],
    by_text: bool,
}

impl Pool {
    /// The first worker has a request in flight, so that only a cached prefix brings it another.
    fn new(first: Arc<dyn Worker>, spare: BasicWorkerBuilder, by_text: bool) -> Self {
        let health = no_health_check();
        let model = ModelCard::new(first.model_id());
        let spare = spare.health_config(health).model(model).build();
        first.increment_load();
        let workers = [first, Arc::new(spare) as Arc<dyn Worker>];
        Self { workers, by_text }
    }

    fn pick(&self, policy: &CacheAwarePolicy, id: u32) -> usize {
        self.route(policy, &prompt(id))
    }

    fn route(&self, policy: &CacheAwarePolicy, tokens: &[u32]) -> usize {
        let text = format!("{tokens:?}");
        let info = SelectWorkerInfo {
            tokens: (!self.by_text).then_some(tokens),
            request_text: self.by_text.then_some(&text),
            ..SelectWorkerInfo::default()
        };
        let picked = policy.select_worker(&self.workers, &info);
        picked.expect("a worker in service")
    }

    /// Has the first worker take prompt `id`, though it has a request more than the other.
    fn place(&self, policy: &CacheAwarePolicy, id: u32) {
        self.workers[1].increment_load();
        self.workers[1].increment_load();
        assert_eq!(self.pick(policy, id), 0);
        self.workers[1].decrement_load();
        self.workers[1].decrement_load();
        assert_eq!(
            self.pick(policy, id),
            0,
            "prompt {id} stays with its prefix"
        );
    }
}

fn grpc(url: &str) -> BasicWorkerBuilder {
    BasicWorkerBuilder::new(url).connection_mode(ConnectionMode::Grpc)
}

/// Waits until the monitor's index of the model `events` holds the engine's blocks.
async fn index_catches_up(site: &Site, monitor: &KvEventMonitor) {
    let exact = async {
        while monitor
            .get_indexer("events")
            .is_none_or(|index| indexed(&index) != site.blocks())
        {
            sleep(Duration::from_millis(10)).await;
        }
    };
    timeout(LIMIT, exact).await.expect("the engine's blocks");
}

/// The policy over an event index, a token tree and a text tree, while `cut` keeps the relay's
/// server from the gateway for `outage`.
async fn policy_rides_out(cut: impl Fn(&Line), outage: Duration) {
    let layout = Layout {
        history_batches: 4,
        ..Layout::default()
    };
    on(layout, async |site, gateway| {
        let line = &gateway.line;
        let events: Arc<dyn Worker> = Arc::new(
            site.worker("grpc://events:9000", line)
                .await
                .model(ModelCard::new("events"))
                .build(),
        );
        let loads: Arc<dyn Worker> = Arc::new(
            site.worker("grpc://loads:9000", line)
                .await
                .model(ModelCard::new("tokens"))
                .build(),
        );
        let http = BasicWorkerBuilder::new("http://text:8000")
            .worker_type(WorkerType::Regular)
            .health_config(no_health_check())
            .model(ModelCard::new("text"));
        let http: Arc<dyn Worker> = Arc::new(http.build());

        let liveness = watch_liveness(&[&events, &loads, &http]);
        let monitor = Arc::new(KvEventMonitor::new());
        monitor.set_load_sink(&liveness);
        for (worker, kind) in [
            (&events, SubscriptionKind::Events),
            (&loads, SubscriptionKind::Loads),
        ] {
            monitor.on_worker_added(worker, kind).await;
        }
        index_catches_up(site, &monitor).await;
        let metrics = Arc::clone(&site.metrics);
        let loads_batches = |disposition: &str| {
            series_value(
                &metrics,
                "smg_kv_event_batches_total",
                &["grpc://loads:9000", disposition],
            )
            .unwrap_or(0.0)
        };
        until("the load-only worker's first record", || {
            loads_batches("load_only") >= 1.0
        })
        .await;
        let loads_before = loads_batches("load_only");
        assert_eq!(loads_batches("not_indexed"), 0.0);

        let policy = CacheAwarePolicy::with_config(CacheAwareConfig {
            eviction_interval_secs: 0,
            block_size: BLOCK,
            ..CacheAwareConfig::default()
        });
        policy.set_kv_event_monitor(Some(Arc::clone(&monitor)));
        let by_events = Pool::new(Arc::clone(&events), grpc("grpc://events-2:9000"), false);
        let by_tokens = Pool::new(Arc::clone(&loads), grpc("grpc://tokens-2:9000"), false);
        let by_text = Pool::new(http, BasicWorkerBuilder::new("http://text-2:8000"), true);
        for pool in [&by_events, &by_tokens, &by_text] {
            policy.init_workers(&pool.workers);
        }
        for id in [200, 201] {
            by_tokens.place(&policy, id);
            by_text.place(&policy, id);
        }
        // Prompt 11 is cached, and no request for it has gone through the policy.
        assert_eq!(by_events.pick(&policy, 11), 0);
        assert_eq!(by_events.route(&policy, &long_query(9, 4).tokens), 1);

        cut(line);
        assert_eq!(by_events.pick(&policy, 11), 0);
        let silent = assert_goes_stale_together(&events, &loads).await;
        site.serve(0, 6).await;
        assert_eq!(by_events.pick(&policy, 11), 1);
        assert_eq!(by_tokens.pick(&policy, 200), 1);
        assert_eq!(by_text.pick(&policy, 200), 0, "a text worker has no stream");
        sleep(outage - silent).await;
        assert_ne!(
            indexed(&monitor.get_indexer("events").expect("an index")),
            site.blocks()
        );
        assert_eq!(by_events.pick(&policy, 11), 1);
        assert_eq!(by_text.pick(&policy, 201), 0);

        line.heal();
        tokio::join!(
            assert_clears_on_heal(&events),
            assert_clears_on_heal(&loads)
        );
        assert!(loads_batches("load_only") > loads_before);
        assert_eq!(loads_batches("not_indexed"), 0.0);
        index_catches_up(site, &monitor).await;
        site.assert_index(&monitor.get_indexer("events").expect("an index"));
        assert_eq!(by_events.pick(&policy, 17), 0);
        assert_eq!(by_tokens.pick(&policy, 201), 0);
        assert_eq!(by_text.pick(&policy, 201), 0);

        monitor.stop().await;
        liveness.stop().await;
        site.settle(gateway).await;
    })
    .await;
}

async fn assert_goes_stale_together(events: &Arc<dyn Worker>, loads: &Arc<dyn Worker>) -> Duration {
    let (events, loads) = tokio::join!(assert_goes_stale(events), assert_goes_stale(loads));
    events.max(loads)
}

#[tokio::test(start_paused = true)]
async fn every_routing_index_rides_out_a_sixty_second_partition() {
    policy_rides_out(Line::partition, Duration::from_secs(60)).await;
}

#[tokio::test(start_paused = true)]
async fn every_routing_index_rides_out_a_silent_stream() {
    let silence = |line: &Line| line.silence(Replies::Held);
    policy_rides_out(silence, Duration::from_secs(30)).await;
}

/// Waits until `done`.
async fn until(what: &str, mut done: impl FnMut() -> bool) {
    let waited = async {
        while !done() {
            sleep(Duration::from_millis(5)).await;
        }
    };
    timeout(LIMIT, waited).await.expect(what);
}

/// One answer of `rank` for `tokens`, through the servicer.
async fn generate(client: &VllmEngineClient, rank: i32, id: String, tokens: Vec<u32>) {
    let prompt_tokens = u32::try_from(tokens.len()).expect("a prompt length");
    let request = GenerateRequest {
        request_id: id,
        input: Some(Input::Tokenized(TokenizedInput {
            original_text: String::new(),
            input_ids: tokens,
        })),
        sampling_params: Some(SamplingParams {
            max_tokens: Some(1),
            ..SamplingParams::default()
        }),
        stream: true,
        data_parallel_rank: Some(rank),
        ..GenerateRequest::default()
    };
    let mut answer = client.generate(request).await.expect("an answer");
    let mut complete = None;
    while let Some(part) = answer.next().await {
        let part = part.expect("a part of the answer").response;
        if let Some(generate_response::Response::Complete(done)) = part {
            complete = Some(done);
        }
    }
    let complete = complete.expect("the answer ends with its last token");
    assert_eq!(complete.finish_reason, "length");
    assert_eq!(complete.prompt_tokens, prompt_tokens);
    assert_eq!(complete.completion_tokens, 1);
    answer.mark_completed();
}

#[tokio::test]
async fn two_ranks_events_reach_the_index_over_real_sockets() {
    let recorder = PrometheusBuilder::new().build_recorder();
    let _guard = metrics::set_default_local_recorder(&recorder);
    let dir = tempfile::tempdir().expect("a directory");
    let ipc = |name: &str| format!("ipc://{}", dir.path().join(name).display());

    let config = Arc::new(Config {
        realistic: true,
        zmq_count: 2,
        engine: EngineParams {
            kv_capacity_tokens: 1_000 * BLOCK as u64,
            ..engine_params()
        },
        ..Config::default()
    });
    let (stop_ranks, stopped) = watch::channel(false);
    let (mut ranks, mut sources) = (JoinSet::new(), Vec::new());
    for rank in 0..2 {
        let bound = bind_ephemeral(true).await.expect("a publisher's sockets");
        let endpoint = bound.endpoint().to_owned();
        let replay = bound.replay_endpoint().expect("a replay socket").to_owned();
        sources.push(RankSource {
            rank,
            endpoint,
            replay_endpoint: Some(replay),
            topic: None,
        });
        let kv = KvZmqConfig {
            topic: TOPIC.to_owned(),
            ..KvZmqConfig::default()
        };
        let mut stopped = stopped.clone();
        let stop = async move {
            let _ = stopped.wait_for(|stopped| *stopped).await;
        };
        let index = u32::try_from(rank).expect("a rank");
        let kv = Some((kv, bound));
        ranks.spawn(serve_until_with_kv(
            Arc::clone(&config),
            ipc("handshake"),
            index,
            kv,
            stop,
        ));
    }

    let mut relay_config = RelayConfig::from_sources(sources, TOPIC);
    relay_config.history_bytes = DEFAULT_HISTORY_BYTES;
    let relay = KvEventRelay::new(relay_config);
    let servicer = VllmInProcessServicer::new(
        VllmServicerConfig {
            servicer: ServicerConfig {
                engine_count: 2,
                ..ServicerConfig::new("127.0.0.1:0", ipc("engine"), ipc("handshake"))
            },
            model: VllmModelInfo {
                model_path: "mock".to_owned(),
                is_generation: true,
                data_parallel_size: 2,
                ..VllmModelInfo::default()
            },
            parallel_config: BTreeMap::default(),
            media_processor: None,
        },
        Some(relay),
    )
    .expect("a servicer");
    let handle = servicer.handle();
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("a listener");
    let address = listener.local_addr().expect("an address").to_string();
    let (stop, stopping) = oneshot::channel::<()>();
    let mut server = JoinSet::new();
    server.spawn(servicer.serve_with_incoming_shutdown(
        VllmInProcessServicer::tcp_incoming(listener),
        async {
            let _ = stopping.await;
            Duration::from_secs(1)
        },
    ));
    until("both ranks' handshakes", || handle.engine_ready()).await;

    let url = format!("grpc://{address}");
    let worker = grpc(&url).runtime_type(RuntimeType::Vllm);
    let worker = worker.health_config(no_health_check()).build();
    let worker: Arc<dyn Worker> = Arc::new(worker);
    let label = format!("worker=\"{url}\"");
    let host = Arc::new(TestHost::new(Arc::new(recorder.handle()), label));
    let collector = KvEventCollector::new(Arc::clone(&host));
    let events = SubscriptionKind::Events;
    collector.on_worker_added(&worker, events).await;
    let client = VllmEngineClient::connect(&url).await.expect("a connection");
    let asked: Vec<(i32, u32)> = (0..6).flat_map(|id| [(0, id), (1, 1_000 + id)]).collect();
    for &(rank, id) in &asked {
        generate(&client, rank, format!("r{rank}-{id}"), prompt(id)).await;
    }
    // Six batches a rank, numbered from 0.
    let there = |host: &TestHost| {
        let applied = |rank| host.cursor(rank).is_some_and(|c| c.applied == 5);
        applied(0) && applied(1)
    };
    host.wait_for_within(LIMIT, "both ranks' last batches", there)
        .await;
    for (_, id) in asked {
        assert_eq!(score(host.index(), &Query::plain(prompt(id))), 4);
    }
    // Two blocks of each prompt are its own, and there are four pairs that they share.
    assert_eq!(indexed(host.index()).len(), 12 * 2 + 4 * 2);
    assert_eq!(host.degraded_ranks(), 0);

    collector.on_worker_removed(&url).await;
    assert_eq!(host.index().current_size(), 0);
    drop((client, worker, collector, host));
    stop.send(()).expect("a running server");
    let ended = timeout(LIMIT, server.join_next()).await;
    let served = ended.expect("the servicer stops").expect("one server");
    served
        .expect("no panic")
        .expect("state, streams and IPC sockets released");
    stop_ranks.send_replace(true);
    timeout(LIMIT, ranks.join_all())
        .await
        .expect("the ranks stop");
    drop(handle);

    let left = dir.path().read_dir().expect("the directory").count();
    assert_eq!(left, 0, "IPC sockets left");
}
