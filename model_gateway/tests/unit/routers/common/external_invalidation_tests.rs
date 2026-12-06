use std::sync::{Arc, Mutex};

use bytes::Bytes;
use kv_index::compute_request_content_hashes;
use openai_protocol::{model_card::ModelCard, worker::HealthCheckConfig};
use smg_grand_central::{
    document::{AppliedSpec, PolicySpec},
    engine::{
        CacheIndexes, Candidate, Constraints, Filter, InProcess, RequestFacts, Scorer, TieBand,
        WorkerId,
    },
    stages::{Lifecycle, StageRegistry},
    tracking::{EventSet, Lease, Outcome},
};
use smg_grpc_client::{
    common_proto::{
        kv_cache_event::Data, KvBlock, KvBlocksStored, KvCacheCleared, KvCacheEvent, KvCacheTier,
        KvEventBatch,
    },
    vllm_proto as vllm,
};
use smg_worker::identity::basic::{ConnectionMode, RuntimeType, Worker, WorkerType};

use crate::{
    config::{PdPairingMode, PolicyConfig, RoutingKeyOverrideConfig},
    policies::{
        kv_index::{
            event_monitor::{bench_support::IndexFeed, KvEventMonitor},
            index_backend::KvIndex,
        },
        PolicyRegistry,
    },
    routers::{
        common::{
            pair_index::PdWire,
            placement::{select_pair, select_single, PlacementInputs, RequestEnd, Stated},
            snapshot::{RoutingPool, WorkerRegistry, WorkerRegistryExt},
        },
        grpc::{
            backend_client::BasicWorkerBuilder,
            proto_wrapper::{PrefillCachedTokens, ProtoGenerateComplete, ProtoStream},
            regular::streaming::tests::eof::scripted_stream,
        },
        http::usage::{
            self, CachedPart, StreamUsageObserver, TenantUsageTarget, CHAT_COMPLETIONS_ROUTE,
            MESSAGES_ROUTE, RESPONSES_ROUTE,
        },
    },
};

const EXT_MODEL: &str = "ext-e2e-model";
const BLOCK_SIZE: usize = 16;

#[derive(Debug)]
struct AllowedWorker {
    name: &'static str,
    allowed: WorkerId,
}

impl Filter for AllowedWorker {
    fn name(&self) -> &'static str {
        self.name
    }

    fn keep(&self, _: &RequestFacts<'_>, candidate: &Candidate, _: &Constraints<'_>) -> bool {
        candidate.id == self.allowed
    }
}

#[derive(Debug)]
struct OutcomeWatcher {
    outcomes: Arc<Mutex<Vec<(u32, u32, u32)>>>,
}

impl Lifecycle for OutcomeWatcher {
    fn hears(&self) -> EventSet {
        EventSet::LEASE
    }

    fn on_completed(&self, _: &Lease, outcome: &Outcome) {
        self.outcomes.lock().expect("outcome lock").push((
            outcome.tokens_in,
            outcome.tokens_out,
            outcome.tokens_cached,
        ));
    }
}

impl Scorer for OutcomeWatcher {
    fn name(&self) -> &'static str {
        "watch"
    }

    fn score(&self, _: &RequestFacts<'_>, _: &[Candidate], _: &[u32], out: &mut [f32]) -> TieBand {
        out.fill(0.0);
        TieBand::NORMALIZED
    }
}

fn build_worker(
    url: &str,
    worker_type: WorkerType,
    connection_mode: ConnectionMode,
    connector: Option<&str>,
) -> Arc<dyn Worker> {
    let mut builder = BasicWorkerBuilder::new(url)
        .model(ModelCard::new(EXT_MODEL))
        .worker_type(worker_type)
        .connection_mode(connection_mode)
        .runtime_type(RuntimeType::Vllm)
        .health_config(HealthCheckConfig {
            disable_health_check: true,
            ..Default::default()
        });
    if let Some(connector) = connector {
        builder = builder.kv_connector(connector);
    }
    Arc::new(builder.build())
}

fn proto_block(hash: i64, tokens: &[u32]) -> KvBlock {
    KvBlock {
        block_hash: hash,
        token_ids: tokens.to_vec(),
        block_size: tokens.len() as i32,
        ..Default::default()
    }
}

fn batch_of(events: Vec<Data>) -> KvEventBatch {
    KvEventBatch {
        events: events
            .into_iter()
            .enumerate()
            .map(|(i, data)| KvCacheEvent {
                event_id: (i + 1) as u64,
                data: Some(data),
            })
            .collect(),
        ..Default::default()
    }
}

fn complete_frame(
    prompt_tokens: u32,
    completion_tokens: u32,
    cached_tokens: u32,
) -> vllm::GenerateResponse {
    let complete = vllm::GenerateComplete {
        index: 0,
        finish_reason: "stop".to_owned(),
        prompt_tokens,
        completion_tokens,
        cached_tokens,
        ..Default::default()
    };
    vllm::GenerateResponse {
        response: Some(vllm::generate_response::Response::Complete(complete)),
    }
}

struct ExtEnv {
    registry: WorkerRegistry,
    policies: PolicyRegistry,
    index: Arc<KvIndex>,
    outcomes: Arc<Mutex<Vec<(u32, u32, u32)>>>,
}

fn setup_single_env(connection_mode: ConnectionMode, cold_url: &str, warm_url: &str) -> ExtEnv {
    let registry = WorkerRegistry::new();
    registry
        .register(build_worker(
            cold_url,
            WorkerType::Regular,
            connection_mode,
            None,
        ))
        .expect("cold registers");
    registry
        .register(build_worker(
            warm_url,
            WorkerType::Regular,
            connection_mode,
            None,
        ))
        .expect("warm registers");

    let index = Arc::new(KvIndex::chain_with_external(1024));
    let monitor = Arc::new(KvEventMonitor::with_external_tier(1024));
    monitor.set_index(EXT_MODEL, Arc::clone(&index));

    let outcomes = Arc::new(Mutex::new(Vec::new()));
    let watched = Arc::clone(&outcomes);
    let cold_id = WorkerId::from_address(cold_url);
    let warm_id = WorkerId::from_address(warm_url);

    let mut stages = StageRegistry::builtin().asking_by_placing_calls();
    stages
        .filter("only-cold", move || {
            Box::new(AllowedWorker {
                name: "only-cold",
                allowed: cold_id,
            })
        })
        .expect("cold filter");
    stages
        .filter("only-warm", move || {
            Box::new(AllowedWorker {
                name: "only-warm",
                allowed: warm_id,
            })
        })
        .expect("warm filter");
    stages
        .scorer("watch", move || {
            Box::new(OutcomeWatcher {
                outcomes: Arc::clone(&watched),
            })
        })
        .expect("watch scorer");

    let doc: PolicySpec = serde_json::from_str(
        r#"{"apiVersion":"smg.policy/v1","generation":1,
            "profiles":{
              "cold":{"filter":["healthy","only-cold"],"score":["watch"],"pick":"best"},
              "warm":{"filter":["healthy","only-warm"],"score":["watch"],"pick":"best"}},
            "bindings":[
              {"match":{"model":"*","uncached_tokens":{"min":32}},"profile":"cold"},
              {"match":{"model":"*"},"profile":"warm"}]}"#,
    )
    .expect("valid policy spec");
    let spec = AppliedSpec::validate_in(&doc, &stages, &[]).expect("spec validates");
    let engine = InProcess::new(spec);
    engine
        .affinity()
        .set_indexes(Arc::clone(&monitor) as Arc<dyn CacheIndexes>);

    let policies = PolicyRegistry::for_engine(
        PolicyConfig::RoundRobin,
        RoutingKeyOverrideConfig::default(),
    );
    policies.set_engine(Box::leak(Box::new(engine)));
    policies.set_kv_event_monitor(Some(monitor));

    ExtEnv {
        registry,
        policies,
        index,
        outcomes,
    }
}

fn setup_pair_env(
    connection_mode: ConnectionMode,
    cold_url: &str,
    warm_url: &str,
    decode_url: &str,
) -> ExtEnv {
    let registry = WorkerRegistry::new();
    let connector = (connection_mode == ConnectionMode::Grpc).then_some("nixl");
    registry
        .register(build_worker(
            cold_url,
            WorkerType::Prefill,
            connection_mode,
            connector,
        ))
        .expect("cold prefill registers");
    registry
        .register(build_worker(
            warm_url,
            WorkerType::Prefill,
            connection_mode,
            connector,
        ))
        .expect("warm prefill registers");
    registry
        .register(build_worker(
            decode_url,
            WorkerType::Decode,
            connection_mode,
            connector,
        ))
        .expect("decode registers");

    let index = Arc::new(KvIndex::chain_with_external(1024));
    let monitor = Arc::new(KvEventMonitor::with_external_tier(1024));
    monitor.set_index(EXT_MODEL, Arc::clone(&index));

    let outcomes = Arc::new(Mutex::new(Vec::new()));
    let watched = Arc::clone(&outcomes);
    let cold_id = WorkerId::from_address(cold_url);
    let warm_id = WorkerId::from_address(warm_url);

    let mut stages = StageRegistry::builtin().asking_by_placing_calls();
    stages
        .filter("only-cold-p", move || {
            Box::new(AllowedWorker {
                name: "only-cold-p",
                allowed: cold_id,
            })
        })
        .expect("cold prefill filter");
    stages
        .filter("only-warm-p", move || {
            Box::new(AllowedWorker {
                name: "only-warm-p",
                allowed: warm_id,
            })
        })
        .expect("warm prefill filter");
    stages
        .scorer("watch", move || {
            Box::new(OutcomeWatcher {
                outcomes: Arc::clone(&watched),
            })
        })
        .expect("watch scorer");

    let doc: PolicySpec = serde_json::from_str(
        r#"{"apiVersion":"smg.policy/v1","generation":1,
            "profiles":{
              "cold_p":{"filter":["healthy","only-cold-p"],"score":["watch"],"pick":"best"},
              "warm_p":{"filter":["healthy","only-warm-p"],"score":["watch"],"pick":"best"},
              "dec":{"filter":["healthy"],"pick":"round-robin"}},
            "bindings":[
              {"match":{"model":"*","uncached_tokens":{"min":48}},"plan":"pd-pair","profiles":{"prefill":"cold_p","decode":"dec"}},
              {"match":{"model":"*"},"plan":"pd-pair","profiles":{"prefill":"warm_p","decode":"dec"}}]}"#,
    )
    .expect("valid pair policy spec");
    let spec = AppliedSpec::validate_in(&doc, &stages, &[]).expect("pair spec validates");
    let engine = InProcess::new(spec);
    engine
        .affinity()
        .set_indexes(Arc::clone(&monitor) as Arc<dyn CacheIndexes>);

    let mut policies = PolicyRegistry::for_engine(
        PolicyConfig::RoundRobin,
        RoutingKeyOverrideConfig::default(),
    );
    if connection_mode == ConnectionMode::Http {
        policies = policies.with_pd_pairing_mode(PdPairingMode::Off);
    }
    policies.set_engine(Box::leak(Box::new(engine)));
    policies.set_kv_event_monitor(Some(monitor));

    ExtEnv {
        registry,
        policies,
        index,
        outcomes,
    }
}

fn seed_external_blocks(index: &KvIndex, writer_url: &str, tokens: &[u32], clear_device: bool) {
    let mut feed = IndexFeed::new(index, writer_url).expect("writer interned");
    let hashes = compute_request_content_hashes(tokens, BLOCK_SIZE);
    let blocks: Vec<KvBlock> = tokens
        .chunks(BLOCK_SIZE)
        .zip(&hashes)
        .map(|(chunk, hash)| proto_block(hash.0 as i64, chunk))
        .collect();
    let mut events = vec![
        Data::Stored(KvBlocksStored {
            blocks: blocks.clone(),
            tier: Some(KvCacheTier::Device as i32),
            ..Default::default()
        }),
        Data::Stored(KvBlocksStored {
            blocks,
            tier: Some(KvCacheTier::External as i32),
            ..Default::default()
        }),
    ];
    if clear_device {
        events.push(Data::Cleared(KvCacheCleared::default()));
    }
    feed.apply(index, &batch_of(events));
}

#[tokio::test]
async fn grpc_single_external_write_through_evict_and_lazy_invalidation_lifecycle() {
    let cold_url = "grpc://cold:8000";
    let warm_url = "grpc://warm:8000";
    let env = setup_single_env(ConnectionMode::Grpc, cold_url, warm_url);
    let tokens: Vec<u32> = (0..64).collect();

    let place_single = || {
        select_single(
            &env.registry,
            &env.policies,
            EXT_MODEL,
            RoutingPool::GrpcPipelineRegular,
            None,
            PlacementInputs {
                tokens: Some(&tokens),
                ..Default::default()
            },
            Stated::nothing,
        )
        .expect("single placement")
    };

    // Cold before L3 write -> uncached_tokens == 64 -> cold pool.
    assert_eq!(place_single().url(), cold_url);

    // Worker writes 4 blocks onto Device + External, then evicts local Device.
    seed_external_blocks(&env.index, warm_url, &tokens, true);
    assert!(env.index.is_empty(), "local Device blocks were cleared");
    assert_eq!(env.index.external_block_count(), 4);

    // 1. Warm L3 hit + 100% block-aligned hit (64 prompt tokens, 48 cached) ->
    //    must trigger zero false invalidations.
    let placed = place_single();
    assert_eq!(placed.url(), warm_url);
    let guard = placed.guard(None);
    let end = RequestEnd::of(&guard);
    assert!(end.reads_cached_tokens());
    let (mut stream, _srv) = scripted_stream(vec![complete_frame(64, 5, 48)], "0").await;
    stream.report_through(end);
    while stream.next().await.is_some() {}
    drop((stream, guard));
    assert_eq!(env.index.external_block_count(), 4);
    assert_eq!(
        env.index
            .chain_stats()
            .expect("chain stats")
            .external_invalidations,
        0
    );

    // 2. Failed gRPC stream ("13" Internal) reporting cached=0 must NOT invalidate.
    let placed = place_single();
    assert_eq!(placed.url(), warm_url);
    let guard = placed.guard(None);
    let (mut stream, _srv) = scripted_stream(vec![complete_frame(64, 5, 0)], "13").await;
    stream.report_through(RequestEnd::of(&guard));
    while stream.next().await.is_some() {}
    drop((stream, guard));
    assert_eq!(env.index.external_block_count(), 4);

    // 3. Simulated silent L3 eviction: clean Complete reports explicit cached=0 ->
    //    passive lazy invalidation clears all 4 external blocks.
    let placed = place_single();
    assert_eq!(placed.url(), warm_url);
    let guard = placed.guard(None);
    let (mut stream, _srv) = scripted_stream(vec![complete_frame(64, 5, 0)], "0").await;
    stream.report_through(RequestEnd::of(&guard));
    while stream.next().await.is_some() {}
    drop((stream, guard));
    assert_eq!(env.index.external_block_count(), 0);
    assert!(
        env.index
            .chain_stats()
            .expect("chain stats")
            .external_invalidations
            > 0
    );

    // 4. Immediate next request sees uncached_tokens == 64 and routes to cold pool.
    assert_eq!(place_single().url(), cold_url);

    // gRPC `ReportedStream` reports the backend's `Complete` token counts unchanged: the 100%-hit
    // request reported `(64, 5, 48)` and the evicted request reported `(64, 5, 0)`.
    let outcomes = env.outcomes.lock().expect("outcome lock");
    assert!(outcomes.contains(&(64, 5, 48)));
    assert!(outcomes.contains(&(64, 5, 0)));
}

#[tokio::test]
async fn grpc_pd_pair_decode_offload_and_prefill_cached_zero_invalidation() {
    let cold_url = "grpc://cold-p:8000";
    let warm_url = "grpc://warm-p:8000";
    let decode_url = "grpc://decode:8001";
    let env = setup_pair_env(ConnectionMode::Grpc, cold_url, warm_url, decode_url);
    let tokens: Vec<u32> = (0..64).collect();
    let pairs = env
        .registry
        .get_routing_snapshot(EXT_MODEL)
        .pd_pairs(PdWire::Grpc, env.policies.pd_pairing_mode());

    let place_pair = || {
        select_pair(
            &env.registry,
            &env.policies,
            EXT_MODEL,
            &pairs,
            None,
            None,
            PlacementInputs {
                tokens: Some(&tokens),
                ..Default::default()
            },
            Stated::nothing,
            None,
        )
        .expect("pair placement")
    };

    // Cold before L3 write -> cold prefill.
    assert_eq!(place_pair().prefill.url(), cold_url);

    // Decode worker offloads 4 blocks onto L3; local prefill pool holds 0 blocks.
    seed_external_blocks(&env.index, decode_url, &tokens, true);
    assert!(env.index.is_empty());
    assert_eq!(env.index.external_block_count(), 4);

    // 1. Live pair stream without prefill Complete (`noted == u32::MAX` sentinel):
    //    decode reports cached=64 (transferred KV) -> must NOT read decode or invalidate.
    let pair = place_pair();
    assert_eq!(pair.prefill.url(), warm_url);
    let guards = (pair.prefill.guard(None), pair.decode.guard(None));
    let (mut prefill, _p_srv) = scripted_stream(Vec::new(), "0").await;
    let (mut decode, _d_srv) = scripted_stream(vec![complete_frame(64, 5, 64)], "0").await;
    ProtoStream::report_pair_through(&mut prefill, &mut decode, RequestEnd::of(&guards.1));
    while prefill.next().await.is_some() {}
    while decode.next().await.is_some() {}
    drop((prefill, decode, guards, pair));
    assert_eq!(env.index.external_block_count(), 4);

    // 2. Live pair stream where prefill explicitly reports cached=0 while decode
    //    reports transferred cached=64 -> `noted` records 0 (!= u32::MAX) and invalidates.
    let pair = place_pair();
    assert_eq!(pair.prefill.url(), warm_url);
    let guards = (pair.prefill.guard(None), pair.decode.guard(None));
    let (mut prefill, _p_srv) = scripted_stream(vec![complete_frame(64, 1, 0)], "0").await;
    let (mut decode, _d_srv) = scripted_stream(vec![complete_frame(64, 5, 64)], "0").await;
    ProtoStream::report_pair_through(&mut prefill, &mut decode, RequestEnd::of(&guards.1));
    while prefill.next().await.is_some() {}
    while decode.next().await.is_some() {}
    drop((prefill, decode, guards, pair));
    assert_eq!(env.index.external_block_count(), 0);
    assert_eq!(place_pair().prefill.url(), cold_url);

    // 3. Stamped `decode_side(PrefillCachedTokens)` path after prefill drain with explicit 0.
    seed_external_blocks(&env.index, decode_url, &tokens, true);
    assert_eq!(env.index.external_block_count(), 4);
    let pair = place_pair();
    assert_eq!(pair.prefill.url(), warm_url);
    let guards = (pair.prefill.guard(None), pair.decode.guard(None));
    let mut stamp = PrefillCachedTokens::default();
    stamp.note(&ProtoGenerateComplete::Vllm(Box::new(
        vllm::GenerateComplete {
            index: 0,
            finish_reason: "stop".to_owned(),
            prompt_tokens: 64,
            completion_tokens: 1,
            cached_tokens: 0,
            ..Default::default()
        },
    )));
    assert!(!stamp.is_empty());
    let (mut prefill, _p_srv) = scripted_stream(Vec::new(), "0").await;
    let (decode, _d_srv) = scripted_stream(vec![complete_frame(64, 5, 64)], "0").await;
    let mut decode = decode.decode_side(stamp);
    ProtoStream::report_pair_through(&mut prefill, &mut decode, RequestEnd::of(&guards.1));
    while decode.next().await.is_some() {}
    drop((prefill, decode, guards, pair));
    assert_eq!(env.index.external_block_count(), 0);
    assert_eq!(place_pair().prefill.url(), cold_url);
}

#[test]
fn http_usage_hooks_and_pd_prefill_invalidation_preserve_token_limits() {
    let cold_url = "http://cold:8000";
    let warm_url = "http://warm:8000";
    let single_env = setup_single_env(ConnectionMode::Http, cold_url, warm_url);
    let tokens: Vec<u32> = (0..64).collect();
    let callers = single_env.policies.callers();
    assert!(!callers.limits_tokens());
    assert!(
        !usage::asks_frame(CHAT_COMPLETIONS_ROUTE, callers),
        "external-tier invalidation must never mutate client stream_options"
    );

    let place_http_single = || {
        select_single(
            &single_env.registry,
            &single_env.policies,
            EXT_MODEL,
            RoutingPool::HttpRegular,
            None,
            PlacementInputs {
                tokens: Some(&tokens),
                ..Default::default()
            },
            Stated::nothing,
        )
        .expect("http single placement")
    };

    // 1. Single HTTP SSE stream (`StreamUsageObserver::for_stream`) with explicit cached_tokens=0.
    seed_external_blocks(&single_env.index, warm_url, &tokens, true);
    let placed = place_http_single();
    assert_eq!(placed.url(), warm_url);
    let guard = placed.guard(None);
    let end = RequestEnd::of(&guard);
    assert!(usage::end_takes(&end, callers));
    let mut observer = StreamUsageObserver::for_stream(
        None,
        CHAT_COMPLETIONS_ROUTE,
        &end,
        callers,
        CachedPart::Stated,
        false,
    )
    .expect("reads_cached end triggers observer without token limits");
    let sse = Bytes::from_static(
        b"data: {\"choices\":[],\"usage\":{\"prompt_tokens\":64,\"completion_tokens\":8,\"prompt_tokens_details\":{\"cached_tokens\":0}}}\n\n",
    );
    assert!(observer.read(sse).is_some());
    observer.state(&end);
    end.report(200, || true);
    drop((observer, end, guard));
    assert_eq!(single_env.index.external_block_count(), 0);
    assert_eq!(place_http_single().url(), cold_url);

    // Outcome tokens must stay zero across every HTTP request when limits_tokens is off.
    let single_outcomes = single_env.outcomes.lock().expect("outcomes");
    assert!(!single_outcomes.is_empty());
    assert!(single_outcomes.iter().all(|&t| t == (0, 0, 0)));
    drop(single_outcomes);

    // 2. Single HTTP buffered (`usage::read_whole`) distinguishes unreported from explicit 0.
    seed_external_blocks(&single_env.index, warm_url, &tokens, true);
    let target = TenantUsageTarget::new(
        Arc::from("tenant-a"),
        EXT_MODEL,
        CHAT_COMPLETIONS_ROUTE,
        "chat",
    );
    let placed = place_http_single();
    assert_eq!(placed.url(), warm_url);
    let guard = placed.guard(None);
    let end = RequestEnd::of(&guard);
    let unreported =
        br#"{"usage":{"prompt_tokens":64,"completion_tokens":8,"prompt_tokens_details":null}}"#;
    usage::read_whole(
        CHAT_COMPLETIONS_ROUTE,
        unreported,
        Some(&target),
        &end,
        callers,
        Some(1),
        CachedPart::Stated,
    );
    end.report(200, || true);
    drop((end, guard));
    assert_eq!(single_env.index.external_block_count(), 4);

    let placed = place_http_single();
    assert_eq!(placed.url(), warm_url);
    let guard = placed.guard(None);
    let end = RequestEnd::of(&guard);
    let explicit_zero = br#"{"usage":{"prompt_tokens":64,"completion_tokens":8,"prompt_tokens_details":{"cached_tokens":0}}}"#;
    usage::read_whole(
        CHAT_COMPLETIONS_ROUTE,
        explicit_zero,
        Some(&target),
        &end,
        callers,
        Some(1),
        CachedPart::Stated,
    );
    end.report(200, || true);
    drop((end, guard));
    assert_eq!(single_env.index.external_block_count(), 0);
    assert_eq!(place_http_single().url(), cold_url);

    // 3. HTTP PD pair: decode passes `CachedPart::NotRead` (must not read decode's 48),
    //    while prefill calls `usage::note_prefill_cached` across Responses
    //    (partial 32 -> 2 blocks), Chat (explicit 0 -> 0 blocks), and Messages
    //    (`cache_read_input_tokens: 0` -> 0 blocks).
    let cold_p = "http://cold-p:8000";
    let warm_p = "http://warm-p:8000";
    let dec = "http://decode:8001";
    let pair_env = setup_pair_env(ConnectionMode::Http, cold_p, warm_p, dec);
    let pairs = pair_env
        .registry
        .get_routing_snapshot(EXT_MODEL)
        .pd_pairs(PdWire::Http, pair_env.policies.pd_pairing_mode());
    let pair_callers = pair_env.policies.callers();

    let place_http_pair = || {
        select_pair(
            &pair_env.registry,
            &pair_env.policies,
            EXT_MODEL,
            &pairs,
            None,
            None,
            PlacementInputs {
                tokens: Some(&tokens),
                ..Default::default()
            },
            Stated::nothing,
            None,
        )
        .expect("http pair placement")
    };

    seed_external_blocks(&pair_env.index, dec, &tokens, true);
    assert_eq!(pair_env.index.external_block_count(), 4);

    // Partial silent eviction on `/v1/responses` (32 cached tokens = 2 blocks < 3 verifiable).
    let pair = place_http_pair();
    assert_eq!(pair.prefill.url(), warm_p);
    let prefill_guard = pair.prefill.guard(None);
    let decode_guard = pair.decode.guard(None);
    let prefill_end = RequestEnd::of(&prefill_guard);
    assert!(prefill_end.reads_cached_tokens());
    let responses_prefill = br#"{"usage":{"input_tokens":64,"output_tokens":1,"input_tokens_details":{"cached_tokens":32}}}"#;
    usage::note_prefill_cached(RESPONSES_ROUTE, responses_prefill, &prefill_end);
    prefill_end.report(200, || true);
    let decode_end = RequestEnd::of(&decode_guard);
    usage::read_whole(
        RESPONSES_ROUTE,
        br#"{"usage":{"input_tokens":64,"output_tokens":5,"input_tokens_details":{"cached_tokens":48}}}"#,
        None,
        &decode_end,
        pair_callers,
        Some(1),
        CachedPart::NotRead,
    );
    decode_end.report(200, || true);
    drop((prefill_end, decode_end, prefill_guard, decode_guard, pair));
    assert_eq!(pair_env.index.external_block_count(), 2);

    // Full eviction on `/v1/chat/completions` (explicit cached_tokens = 0).
    let pair = place_http_pair();
    assert_eq!(pair.prefill.url(), warm_p);
    let prefill_guard = pair.prefill.guard(None);
    let decode_guard = pair.decode.guard(None);
    let prefill_end = RequestEnd::of(&prefill_guard);
    usage::note_prefill_cached(CHAT_COMPLETIONS_ROUTE, explicit_zero, &prefill_end);
    prefill_end.report(200, || true);
    let decode_end = RequestEnd::of(&decode_guard);
    decode_end.report(200, || true);
    drop((prefill_end, decode_end, prefill_guard, decode_guard, pair));
    assert_eq!(pair_env.index.external_block_count(), 0);
    assert_eq!(place_http_pair().prefill.url(), cold_p);

    // Full eviction on `/v1/messages` (`cache_read_input_tokens: 0`).
    seed_external_blocks(&pair_env.index, dec, &tokens, true);
    let pair = place_http_pair();
    assert_eq!(pair.prefill.url(), warm_p);
    let prefill_guard = pair.prefill.guard(None);
    let decode_guard = pair.decode.guard(None);
    let prefill_end = RequestEnd::of(&prefill_guard);
    let messages_prefill = br#"{"usage":{"input_tokens":64,"cache_read_input_tokens":0,"cache_creation_input_tokens":0,"output_tokens":1}}"#;
    usage::note_prefill_cached(MESSAGES_ROUTE, messages_prefill, &prefill_end);
    prefill_end.report(200, || true);
    let decode_end = RequestEnd::of(&decode_guard);
    decode_end.report(200, || true);
    drop((prefill_end, decode_end, prefill_guard, decode_guard, pair));
    assert_eq!(pair_env.index.external_block_count(), 0);
    assert_eq!(place_http_pair().prefill.url(), cold_p);
}
