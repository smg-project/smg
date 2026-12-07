use std::{
    collections::HashSet,
    sync::{Arc, Mutex},
};

use bytes::Bytes;
use kv_index::compute_request_content_hashes;
use openai_protocol::{model_card::ModelCard, worker::HealthCheckConfig};
use parking_lot::RwLock;
use smg_grand_central::{
    document::{AppliedSpec, PolicySpec},
    engine::{
        chain_block_hash, CacheIndexes, Candidate, Constraints, Filter, HashSeeds, InProcess,
        PromptHashes, RequestFacts, Scorer, TieBand, WorkerId,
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
use tokio::sync::oneshot;

use crate::{
    app_context::AppContextBuilder,
    config::{PdPairingMode, PolicyConfig, RouterConfig, RoutingKeyOverrideConfig},
    policies::{
        kv_index::{
            event_monitor::{bench_support::IndexFeed, KvEventMonitor},
            index_backend::KvIndex,
        },
        ExternalPrefixCache, ExternalPrefixCaches, PolicyRegistry,
    },
    routers::{
        common::{
            pair_index::PdWire,
            placement::{
                select_pair, select_single,
                tests::{heard_pair, Heard},
                PlacementInputs, RequestEnd, Stated,
            },
            prefill_admission::PrefillLoadGuard,
            snapshot::{RoutingPool, WorkerRegistry, WorkerRegistryExt},
        },
        grpc::{
            backend_client::BasicWorkerBuilder,
            common::response_collection::{drain_prefill, CollectedAnswer, StreamedAnswer},
            proto_wrapper::{PrefillCachedTokens, ProtoGenerateComplete, ProtoStream},
            regular::streaming::tests::eof::{gated_stream, scripted_stream},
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

/// Custom in-memory external KV mirror emulating an out-of-band external store client
/// without any `kv_events` stream.
#[derive(Default)]
struct InMemoryExternalMirror {
    entries: RwLock<HashSet<u64>>,
    invalidations: Mutex<Vec<usize>>,
}

impl InMemoryExternalMirror {
    fn insert_tokens(&self, tokens: &[u32], block_size: u32) {
        let hashes = PromptHashes::hash_token_blocks(tokens, block_size, HashSeeds::PLAIN.event);
        let mut entries = self.entries.write();
        let mut parent = None;
        for block_hash in hashes {
            let key = chain_block_hash(parent, block_hash);
            entries.insert(key);
            parent = Some(key);
        }
    }

    fn entry_count(&self) -> usize {
        self.entries.read().len()
    }

    fn take_invalidations(&self) -> Vec<usize> {
        std::mem::take(&mut *self.invalidations.lock().expect("invalidation lock"))
    }
}

impl ExternalPrefixCache for InMemoryExternalMirror {
    fn holds_a_block(&self) -> bool {
        !self.entries.read().is_empty()
    }

    fn prefix_blocks(&self, block_hashes: &[u64], _block_size: u32) -> u32 {
        let entries = self.entries.read();
        let mut parent = None;
        let mut matched = 0u32;
        for &block_hash in block_hashes {
            let key = chain_block_hash(parent, block_hash);
            if !entries.contains(&key) {
                break;
            }
            matched += 1;
            parent = Some(key);
        }
        matched
    }

    fn invalidate_from(&self, block_hashes: &[u64], from_block: usize) {
        self.invalidations
            .lock()
            .expect("invalidation lock")
            .push(from_block);
        if from_block >= block_hashes.len() {
            return;
        }
        let mut entries = self.entries.write();
        let mut parent = None;
        for (idx, &block_hash) in block_hashes.iter().enumerate() {
            let key = chain_block_hash(parent, block_hash);
            if idx >= from_block {
                entries.remove(&key);
            }
            parent = Some(key);
        }
    }
}

struct PerModelExternalMirror {
    model: String,
    block_size: u32,
    cache: Arc<InMemoryExternalMirror>,
}

impl ExternalPrefixCaches for PerModelExternalMirror {
    fn cache(&self, model: &str) -> Option<Arc<dyn ExternalPrefixCache>> {
        (model == self.model).then(|| Arc::clone(&self.cache) as Arc<dyn ExternalPrefixCache>)
    }

    fn block_size(&self, model: &str) -> Option<u32> {
        (model == self.model).then_some(self.block_size)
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
    monitor: Arc<KvEventMonitor>,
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
        .expect("cold worker registers");
    registry
        .register(build_worker(
            warm_url,
            WorkerType::Regular,
            connection_mode,
            None,
        ))
        .expect("warm worker registers");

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
              {"match":{"model":"*","uncached_tokens":{"min":48}},"profile":"cold"},
              {"match":{"model":"*"},"profile":"warm"}]}"#,
    )
    .expect("valid single policy spec");
    let spec = AppliedSpec::validate_in(&doc, &stages, &[]).expect("single spec validates");
    let engine = InProcess::new(spec);
    engine
        .affinity()
        .set_indexes(Arc::clone(&monitor) as Arc<dyn CacheIndexes>);

    let policies = PolicyRegistry::for_engine(
        PolicyConfig::RoundRobin,
        RoutingKeyOverrideConfig::default(),
    );
    policies.set_engine(Box::leak(Box::new(engine)));
    policies.set_kv_event_monitor(Some(Arc::clone(&monitor)));

    ExtEnv {
        registry,
        policies,
        index,
        monitor,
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
    policies.set_kv_event_monitor(Some(Arc::clone(&monitor)));

    ExtEnv {
        registry,
        policies,
        index,
        monitor,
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

    // Cold before external write -> uncached_tokens == 64 -> cold pool.
    assert_eq!(place_single().url(), cold_url);

    // Worker writes 4 blocks onto Device + External, then evicts local Device.
    seed_external_blocks(&env.index, warm_url, &tokens, true);
    assert!(env.index.is_empty(), "local Device blocks were cleared");
    assert_eq!(env.index.external_block_count(), 4);

    // 1. Warm external hit + 100% block-aligned hit (64 prompt tokens, 48 cached) ->
    //    must trigger zero false invalidations.
    let placed = place_single();
    assert_eq!(placed.url(), warm_url);
    let guard = placed.guard(None);
    assert!(RequestEnd::reads_cached_of(&guard));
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

    // 2. Clean gRPC stream reporting `cached_tokens = 0` must NOT invalidate, because proto3
    //    `uint32 cached_tokens` cannot distinguish explicit `0` from omitted/unpopulated.
    let placed = place_single();
    assert_eq!(placed.url(), warm_url);
    let guard = placed.guard(None);
    let (mut stream, _srv) = scripted_stream(vec![complete_frame(64, 5, 0)], "0").await;
    stream.report_through(RequestEnd::of(&guard));
    while stream.next().await.is_some() {}
    drop((stream, guard));
    assert_eq!(env.index.external_block_count(), 4);

    // 3. Failed gRPC stream ("13" Internal) reporting `cached_tokens = 16` must NOT invalidate.
    let placed = place_single();
    assert_eq!(placed.url(), warm_url);
    let guard = placed.guard(None);
    let (mut stream, _srv) = scripted_stream(vec![complete_frame(64, 5, 16)], "13").await;
    stream.report_through(RequestEnd::of(&guard));
    while stream.next().await.is_some() {}
    drop((stream, guard));
    assert_eq!(env.index.external_block_count(), 4);

    // 4. Simulated partial external eviction: clean Complete reports explicit `cached_tokens = 16`
    //    (1 block hit < 4 predicted blocks) -> invalidates from block 1, leaving 1 block!
    let placed = place_single();
    assert_eq!(placed.url(), warm_url);
    let guard = placed.guard(None);
    let (mut stream, _srv) = scripted_stream(vec![complete_frame(64, 5, 16)], "0").await;
    stream.report_through(RequestEnd::of(&guard));
    while stream.next().await.is_some() {}
    drop((stream, guard));
    assert_eq!(env.index.external_block_count(), 1);
    assert!(
        env.index
            .chain_stats()
            .expect("chain stats")
            .external_invalidations
            > 0
    );

    // 5. Immediate next request sees uncached_tokens == 48 and routes to cold pool.
    assert_eq!(place_single().url(), cold_url);

    // gRPC `ReportedStream` reports the backend's `Complete` token counts unchanged: `(64, 5, 48)`,
    // `(64, 5, 0)`, and `(64, 5, 16)` (plus failed stream had `0` on `13`).
    let outcomes = env.outcomes.lock().expect("outcome lock");
    assert!(outcomes.contains(&(64, 5, 48)));
    assert!(outcomes.contains(&(64, 5, 0)));
    assert!(outcomes.contains(&(64, 5, 16)));

    // PolicySpec with `match.uncached_tokens` and no `prefix-affinity` scorer must subscribe
    // Regular workers to KV events iff `monitor.indexes_external()` is true.
    let regular = env
        .registry
        .get_by_url(warm_url)
        .expect("warm regular worker");
    assert!(env.policies.worker_needs_kv_events(regular.as_ref()));
    env.policies
        .set_kv_event_monitor(Some(Arc::new(KvEventMonitor::with_external_tier(0))));
    assert!(!env.policies.worker_needs_kv_events(regular.as_ref()));
    env.policies.set_kv_event_monitor(Some(env.monitor));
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

    // Cold before external write -> cold prefill.
    assert_eq!(place_pair().prefill.url(), cold_url);

    // Decode worker offloads 4 blocks onto external tier; local prefill pool holds 0 blocks.
    seed_external_blocks(&env.index, decode_url, &tokens, true);
    assert!(env.index.is_empty());
    assert_eq!(env.index.external_block_count(), 4);

    // 1. Live pair stream without prefill Complete (`noted == u32::MAX` sentinel):
    //    decode reports cached=64 (transferred KV) -> must NOT read decode or invalidate.
    let pair = place_pair();
    assert_eq!(pair.prefill.url(), warm_url);
    let guards = (pair.prefill.guard(None), pair.decode.guard(None));
    assert!(RequestEnd::reads_cached_of(&guards.0));
    assert!(!RequestEnd::reads_cached_of(&guards.1));
    let (mut prefill, _p_srv) = scripted_stream(Vec::new(), "0").await;
    let (mut decode, _d_srv) = scripted_stream(vec![complete_frame(64, 5, 64)], "0").await;
    ProtoStream::report_pair_through_with_prefill(
        &mut prefill,
        &mut decode,
        RequestEnd::of(&guards.1),
        RequestEnd::of(&guards.0),
    );
    // Parallel PD prefill dispatches report 200 on FirstItem::Response while the
    // prefill stream continues draining `Complete` frames into `prefill_end`.
    RequestEnd::of(&guards.0).report(200, || true);
    while prefill.next().await.is_some() {}
    while decode.next().await.is_some() {}
    drop((prefill, decode, guards, pair));
    assert_eq!(env.index.external_block_count(), 4);

    // 2. Parallel PD pair stream where prefill `Complete` reports `cached=0` does NOT clear,
    //    and where prefill `Complete` reports explicit `cached=16` (> 0) while decode reports
    //    `cached=64` (transferred KV): prefill notes 16 onto `prefill_end` -> invalidates blocks 1..4!
    let pair = place_pair();
    assert_eq!(pair.prefill.url(), warm_url);
    let guards = (pair.prefill.guard(None), pair.decode.guard(None));
    let (mut prefill, _p_srv) = scripted_stream(vec![complete_frame(64, 1, 0)], "0").await;
    let (mut decode, _d_srv) = scripted_stream(vec![complete_frame(64, 5, 64)], "0").await;
    ProtoStream::report_pair_through_with_prefill(
        &mut prefill,
        &mut decode,
        RequestEnd::of(&guards.1),
        RequestEnd::of(&guards.0),
    );
    RequestEnd::of(&guards.0).report(200, || true);
    while prefill.next().await.is_some() {}
    while decode.next().await.is_some() {}
    drop((prefill, decode, guards, pair));
    assert_eq!(env.index.external_block_count(), 4);

    let pair = place_pair();
    assert_eq!(pair.prefill.url(), warm_url);
    let guards = (pair.prefill.guard(None), pair.decode.guard(None));
    let (mut prefill, _p_srv) = scripted_stream(vec![complete_frame(64, 1, 16)], "0").await;
    let (mut decode, _d_srv) = scripted_stream(vec![complete_frame(64, 5, 64)], "0").await;
    ProtoStream::report_pair_through_with_prefill(
        &mut prefill,
        &mut decode,
        RequestEnd::of(&guards.1),
        RequestEnd::of(&guards.0),
    );
    // Parallel PD prefill dispatches report 200 on FirstItem::Response while the
    // prefill stream continues draining `Complete` frames into `prefill_end`.
    RequestEnd::of(&guards.0).report(200, || true);
    while prefill.next().await.is_some() {}
    while decode.next().await.is_some() {}
    drop((prefill, decode, guards, pair));
    assert_eq!(env.index.external_block_count(), 1);
    assert_eq!(place_pair().prefill.url(), cold_url);

    // 3. Sequential PD path (drained prefill `PrefillCachedTokens` + prefill guard report +
    //    decode stamp): prefill notes explicit `cached=16` (> 0), decode reports `cached=48` ->
    //    invalidates suffix 1..4 without mistaking decode's `48` for prefill hit.
    seed_external_blocks(&env.index, decode_url, &tokens, true);
    assert_eq!(env.index.external_block_count(), 4);

    let pair = place_pair();
    assert_eq!(pair.prefill.url(), warm_url);
    let prefill_guard = pair.prefill.guard(None);
    let decode_guard = pair.decode.guard(None);
    let mut stamped = PrefillCachedTokens::default();
    let prefill_complete = ProtoGenerateComplete::Vllm(Box::new(vllm::GenerateComplete {
        index: 0,
        finish_reason: "stop".to_owned(),
        prompt_tokens: 64,
        completion_tokens: 1,
        cached_tokens: 16,
        ..Default::default()
    }));
    stamped.note(&prefill_complete);
    let prefill_end = RequestEnd::of(&prefill_guard);
    if prefill_end.reads_cached_tokens() {
        if let Some(cached) = stamped.least().filter(|&cached| cached != 0) {
            prefill_end.note_cached_tokens(cached);
        }
    }
    prefill_end.report(200, || true);
    drop((prefill_end, prefill_guard));

    let (mut prefill_dummy, _p_srv) = scripted_stream(Vec::new(), "0").await;
    let (decode_inner, _d_srv) = scripted_stream(vec![complete_frame(64, 5, 48)], "0").await;
    let mut decode = decode_inner.decode_side(stamped);
    ProtoStream::report_pair_through(
        &mut prefill_dummy,
        &mut decode,
        RequestEnd::of(&decode_guard),
    );
    while decode.next().await.is_some() {}
    drop((prefill_dummy, decode, decode_guard, pair));

    assert_eq!(env.index.external_block_count(), 1);
    assert_eq!(place_pair().prefill.url(), cold_url);

    // Pair PolicySpec with `match.uncached_tokens` and no `prefix-affinity` scorer must
    // subscribe both Prefill and Decode workers iff `monitor.indexes_external()` is true.
    let prefill_w = env
        .registry
        .get_by_url(warm_url)
        .expect("warm prefill worker");
    let decode_w = env.registry.get_by_url(decode_url).expect("decode worker");
    assert!(env.policies.worker_needs_kv_events(prefill_w.as_ref()));
    assert!(env.policies.worker_needs_kv_events(decode_w.as_ref()));
    env.policies
        .set_kv_event_monitor(Some(Arc::new(KvEventMonitor::with_external_tier(0))));
    assert!(!env.policies.worker_needs_kv_events(prefill_w.as_ref()));
    assert!(!env.policies.worker_needs_kv_events(decode_w.as_ref()));
    env.policies.set_kv_event_monitor(Some(env.monitor));
}

#[tokio::test]
async fn http_single_sse_buffered_and_pd_prefill_lazy_invalidation() {
    let cold_url = "http://cold:8000";
    let warm_url = "http://warm:8000";
    let single_env = setup_single_env(ConnectionMode::Http, cold_url, warm_url);
    let tokens: Vec<u32> = (0..64).collect();
    let callers = single_env.policies.callers();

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

    seed_external_blocks(&single_env.index, warm_url, &tokens, true);
    assert_eq!(single_env.index.external_block_count(), 4);

    // 1. HTTP SSE (`asked = false`): asks_frame remains false when tokens aren't limited,
    //    yet `usage::end_takes` reads `end.reads_cached_tokens()` and invalidates on `cached_tokens = 0`.
    assert!(!usage::asks_frame(CHAT_COMPLETIONS_ROUTE, callers));
    let placed = place_http_single();
    assert_eq!(placed.url(), warm_url);
    let guard = placed.guard(None);
    assert!(RequestEnd::reads_cached_of(&guard));
    let end = RequestEnd::of(&guard);
    assert!(usage::end_takes(&end, callers));
    let target = TenantUsageTarget::new(
        Arc::from("tenant-a"),
        EXT_MODEL,
        CHAT_COMPLETIONS_ROUTE,
        "http",
    );
    let mut observer = StreamUsageObserver::for_stream(
        Some(target.clone()),
        CHAT_COMPLETIONS_ROUTE,
        &end,
        callers,
        CachedPart::Stated,
        false,
    )
    .expect("observer created for external invalidation");
    let sse_chunk = Bytes::from_static(
        b"data: {\"usage\":{\"prompt_tokens\":64,\"completion_tokens\":8,\"prompt_tokens_details\":{\"cached_tokens\":0}}}\n\ndata: [DONE]\n\n",
    );
    observer.feed(&sse_chunk);
    observer.state(&end);
    observer.finish_clean();
    end.report(200, || true);
    drop((end, guard));
    assert_eq!(single_env.index.external_block_count(), 0);
    assert_eq!(place_http_single().url(), cold_url);

    // 2. HTTP buffered single (`usage::read_whole`): omitted `cached_tokens` does NOT invalidate,
    //    while explicit `cached_tokens: 0` invalidates.
    seed_external_blocks(&single_env.index, warm_url, &tokens, true);
    let placed = place_http_single();
    assert_eq!(placed.url(), warm_url);
    let guard = placed.guard(None);
    assert!(RequestEnd::reads_cached_of(&guard));
    let end = RequestEnd::of(&guard);
    let unreported = br#"{"usage":{"prompt_tokens":64,"completion_tokens":8}}"#;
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
    assert!(RequestEnd::reads_cached_of(&prefill_guard));
    assert!(!RequestEnd::reads_cached_of(&decode_guard));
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

#[tokio::test]
async fn custom_external_prefix_cache_via_app_context_builder_routes_and_invalidates_without_kv_events(
) {
    let cold_url = "http://custom-cold:8000";
    let warm_url = "http://custom-warm:8000";
    let cold_id = WorkerId::from_address(cold_url);
    let warm_id = WorkerId::from_address(warm_url);

    let mut stages = StageRegistry::builtin().asking_by_placing_calls();
    stages
        .filter("only-custom-cold", move || {
            Box::new(AllowedWorker {
                name: "only-custom-cold",
                allowed: cold_id,
            })
        })
        .expect("cold filter");
    stages
        .filter("only-custom-warm", move || {
            Box::new(AllowedWorker {
                name: "only-custom-warm",
                allowed: warm_id,
            })
        })
        .expect("warm filter");

    let public_doc: PolicySpec = serde_json::from_str(
        r#"{"apiVersion":"smg.policy/v1","generation":1,
            "profiles":{
              "cold":{"filter":["healthy"],"pick":"round-robin"},
              "warm":{"filter":["healthy"],"pick":"round-robin"}},
            "bindings":[
              {"match":{"model":"*","uncached_tokens":{"min":48}},"profile":"cold"},
              {"match":{"model":"*"},"profile":"warm"}]}"#,
    )
    .expect("valid public policy spec");

    let doc: PolicySpec = serde_json::from_str(
        r#"{"apiVersion":"smg.policy/v1","generation":1,
            "profiles":{
              "cold":{"filter":["healthy","only-custom-cold"],"pick":"best"},
              "warm":{"filter":["healthy","only-custom-warm"],"pick":"best"}},
            "bindings":[
              {"match":{"model":"*","uncached_tokens":{"min":48}},"profile":"cold"},
              {"match":{"model":"*"},"profile":"warm"}]}"#,
    )
    .expect("valid custom policy spec");

    let public_config = RouterConfig {
        grand_central: true,
        kv_events_external_tier: false,
        health_check: crate::config::HealthCheckConfig {
            disable_health_check: true,
            ..Default::default()
        },
        policy_spec: Some(public_doc),
        ..RouterConfig::default()
    };
    let config = RouterConfig {
        policy_spec: Some(doc),
        ..public_config.clone()
    };

    let mirror = Arc::new(InMemoryExternalMirror::default());

    // 1. Public `AppContextBuilder::from_config(...)` + `.with_external_prefix_cache(...)`
    //    post-engine attachment works with `kv_events_external_tier = false` and HTTP workers.
    let public_ctx = AppContextBuilder::from_config(public_config, 30, None, None)
        .await
        .expect("from_config builds")
        .with_external_prefix_cache(Arc::clone(&mirror) as Arc<dyn ExternalPrefixCache>)
        .build()
        .expect("AppContext builds with single ExternalPrefixCache");
    let worker = build_worker(
        "http://public-http:8000",
        WorkerType::Regular,
        ConnectionMode::Http,
        None,
    );
    public_ctx
        .worker_registry
        .register(worker)
        .expect("worker registers");
    assert!(!public_ctx
        .kv_event_monitor
        .as_ref()
        .expect("monitor present")
        .indexes_external());
    let tokens_16: Vec<u32> = (100..164).collect();
    let place_public = || {
        select_single(
            &public_ctx.worker_registry,
            &public_ctx.policy_registry,
            EXT_MODEL,
            RoutingPool::HttpRegular,
            None,
            PlacementInputs {
                tokens: Some(&tokens_16),
                ..Default::default()
            },
            Stated::nothing,
        )
        .expect("public placement")
    };
    let placed_cold = place_public();
    let cold_guard = placed_cold.guard(None);
    assert!(!RequestEnd::reads_cached_of(&cold_guard));
    drop((cold_guard, placed_cold));

    mirror.insert_tokens(&tokens_16, 16);
    assert_eq!(mirror.entry_count(), 4);
    let placed_warm = place_public();
    let warm_guard = placed_warm.guard(None);
    assert!(RequestEnd::reads_cached_of(&warm_guard));
    let end = RequestEnd::of(&warm_guard);
    let callers = public_ctx.policy_registry.callers();
    usage::read_whole(
        CHAT_COMPLETIONS_ROUTE,
        br#"{"usage":{"prompt_tokens":64,"completion_tokens":4,"prompt_tokens_details":{"cached_tokens":0}}}"#,
        None,
        &end,
        callers,
        Some(1),
        CachedPart::Stated,
    );
    end.report(200, || true);
    drop((end, warm_guard, placed_warm));
    assert_eq!(mirror.take_invalidations(), vec![0]);
    assert_eq!(mirror.entry_count(), 0);
    let after_evict = place_public();
    let after_guard = after_evict.guard(None);
    assert!(!RequestEnd::reads_cached_of(&after_guard));
    drop((after_guard, after_evict));

    // 2. Per-model `ExternalPrefixCaches` with custom `block_size = 32` routes between
    //    `custom-cold` and `custom-warm` HTTP workers with zero `kv_events` and self-heals
    //    across HTTP buffered completion.
    let model_mirror = Arc::new(InMemoryExternalMirror::default());
    let per_model = Arc::new(PerModelExternalMirror {
        model: EXT_MODEL.to_string(),
        block_size: 32,
        cache: Arc::clone(&model_mirror),
    });
    let routed_ctx = Box::pin(AppContextBuilder::from_config_with_extensions(
        config,
        30,
        None,
        None,
        None,
        Some(stages),
    ))
    .await
    .expect("from_config_with_extensions builds")
    .with_external_prefix_caches(per_model)
    .build()
    .expect("AppContext builds with per-model ExternalPrefixCaches");
    routed_ctx
        .worker_registry
        .register(build_worker(
            cold_url,
            WorkerType::Regular,
            ConnectionMode::Http,
            None,
        ))
        .expect("cold registers");
    routed_ctx
        .worker_registry
        .register(build_worker(
            warm_url,
            WorkerType::Regular,
            ConnectionMode::Http,
            None,
        ))
        .expect("warm registers");

    // 96 tokens = 3 blocks of 32 tokens.
    let tokens_32: Vec<u32> = (1..=96).collect();
    let place_routed = || {
        select_single(
            &routed_ctx.worker_registry,
            &routed_ctx.policy_registry,
            EXT_MODEL,
            RoutingPool::HttpRegular,
            None,
            PlacementInputs {
                tokens: Some(&tokens_32),
                ..Default::default()
            },
            Stated::nothing,
        )
        .expect("routed placement")
    };

    assert_eq!(place_routed().url(), cold_url);
    model_mirror.insert_tokens(&tokens_32, 32);
    assert_eq!(model_mirror.entry_count(), 3);

    // Warm hit routes to `custom-warm` (`uncached_tokens = 0 < 48`).
    let placed = place_routed();
    assert_eq!(placed.url(), warm_url);
    let guard = placed.guard(None);
    assert!(RequestEnd::reads_cached_of(&guard));
    let end = RequestEnd::of(&guard);
    let routed_callers = routed_ctx.policy_registry.callers();
    // Buffered 200 reporting explicit `cached_tokens = 32` (1 block < 2 verifiable blocks)
    // invalidates from block 1, leaving 1 block (32 tokens) -> remaining uncached = 64 >= 48 -> cold.
    usage::read_whole(
        CHAT_COMPLETIONS_ROUTE,
        br#"{"usage":{"prompt_tokens":96,"completion_tokens":4,"prompt_tokens_details":{"cached_tokens":32}}}"#,
        None,
        &end,
        routed_callers,
        Some(1),
        CachedPart::Stated,
    );
    end.report(200, || true);
    drop((end, guard, placed));

    assert_eq!(model_mirror.take_invalidations(), vec![1]);
    assert_eq!(model_mirror.entry_count(), 1);
    assert_eq!(place_routed().url(), cold_url);
}

#[tokio::test]
async fn server_extensions_and_parallel_http_pd_non_logprob_invalidates_stream_and_buffered() {
    use axum::{body::Body, http::StatusCode, routing::post, Router};
    use openai_protocol::completion::CompletionRequest;

    use crate::{
        config::RoutingMode,
        routers::{http::pd_router::PDRouter, RouterTrait, TenantRequestMeta},
        server::{build_app_context, Extensions, ServerConfig},
        tenant::TenantKey,
    };

    let spawn_mock = |supports_sse: bool, cached_tokens: u32| async move {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind mock worker");
        let port = listener.local_addr().expect("mock addr").port();
        let app = Router::new().route(
            "/v1/completions",
            post(move |axum::Json(req): axum::Json<serde_json::Value>| async move {
                let is_stream = supports_sse
                    && req
                        .get("stream")
                        .and_then(serde_json::Value::as_bool)
                        .unwrap_or(false);
                if is_stream {
                    let include_usage = req
                        .get("stream_options")
                        .and_then(|o| o.get("include_usage"))
                        .and_then(serde_json::Value::as_bool)
                        .unwrap_or(false);
                    let frame = if include_usage {
                        format!(
                            "data: {{\"id\":\"cmpl-1\",\"choices\":[{{\"text\":\"ok\",\"index\":0,\"finish_reason\":\"stop\"}}]}}\n\ndata: {{\"id\":\"cmpl-1\",\"choices\":[],\"usage\":{{\"prompt_tokens\":64,\"completion_tokens\":1,\"prompt_tokens_details\":{{\"cached_tokens\":{cached_tokens}}}}}}}\n\ndata: [DONE]\n\n"
                        )
                    } else {
                        "data: {\"id\":\"cmpl-1\",\"choices\":[{\"text\":\"ok\",\"index\":0,\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n".to_owned()
                    };
                    (
                        StatusCode::OK,
                        [("content-type", "text/event-stream")],
                        Body::from(frame),
                    )
                } else {
                    let payload = format!(
                        "{{\"id\":\"cmpl-1\",\"choices\":[{{\"text\":\"ok\",\"index\":0,\"finish_reason\":\"stop\"}}],\"usage\":{{\"prompt_tokens\":64,\"completion_tokens\":1,\"prompt_tokens_details\":{{\"cached_tokens\":{cached_tokens}}}}}}}"
                    );
                    (
                        StatusCode::OK,
                        [("content-type", "application/json")],
                        Body::from(payload),
                    )
                }
            }),
        );
        #[expect(clippy::disallowed_methods, reason = "local loopback test server")]
        let handle = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        (format!("http://127.0.0.1:{port}"), port, handle)
    };

    // Prefill explicitly reports cached_tokens = 0 while Decode reports cached_tokens = 64.
    let (prefill_url, prefill_port, _p_srv) = spawn_mock(true, 0).await;
    let (decode_url, _decode_port, _d_srv) = spawn_mock(true, 64).await;

    let doc: PolicySpec = serde_json::from_str(
        r#"{"apiVersion":"smg.policy/v1","generation":1,
            "profiles":{
              "pref":{"filter":["healthy"],"pick":"round-robin"},
              "dec":{"filter":["healthy"],"pick":"round-robin"}},
            "bindings":[
              {"match":{"model":"*","uncached_tokens":{"min":48}},"plan":"pd-pair","profiles":{"prefill":"pref","decode":"dec"}},
              {"match":{"model":"*"},"plan":"pd-pair","profiles":{"prefill":"pref","decode":"dec"}}]}"#,
    )
    .expect("valid pd policy spec");
    let config = RouterConfig {
        mode: RoutingMode::PrefillDecode {
            prefill_urls: vec![],
            decode_urls: vec![],
            prefill_policy: None,
            decode_policy: None,
        },
        grand_central: true,
        kv_events_external_tier: false,
        health_check: crate::config::HealthCheckConfig {
            disable_health_check: true,
            ..Default::default()
        },
        policy_spec: Some(doc),
        ..RouterConfig::default()
    };

    let mirror = Arc::new(InMemoryExternalMirror::default());
    let ctx = Box::pin(build_app_context(
        &ServerConfig::minimal(config),
        Extensions::new()
            .external_prefix_cache(Arc::clone(&mirror) as Arc<dyn ExternalPrefixCache>),
    ))
    .await
    .expect("build_app_context attaches Extensions::external_prefix_cache");

    let health = HealthCheckConfig {
        disable_health_check: true,
        ..Default::default()
    };
    ctx.worker_registry
        .register(Arc::new(
            BasicWorkerBuilder::new(&prefill_url)
                .worker_type(WorkerType::Prefill)
                .connection_mode(ConnectionMode::Http)
                .bootstrap_port(Some(prefill_port))
                .model(ModelCard::new(EXT_MODEL))
                .health_config(health.clone())
                .build(),
        ))
        .expect("prefill registers");
    ctx.worker_registry
        .register(Arc::new(
            BasicWorkerBuilder::new(&decode_url)
                .worker_type(WorkerType::Decode)
                .connection_mode(ConnectionMode::Http)
                .model(ModelCard::new(EXT_MODEL))
                .health_config(health)
                .build(),
        ))
        .expect("decode registers");

    let router = PDRouter::new(&ctx).await.expect("PDRouter initializes");
    let tokens: Vec<u32> = (0..64).collect();
    let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));

    // Case A: non-streaming, non-logprob parallel HTTP PD invalidates from block 0.
    mirror.insert_tokens(&tokens, 16);
    assert_eq!(mirror.entry_count(), 4);
    let req_buffered: CompletionRequest = serde_json::from_value(serde_json::json!({
        "model": EXT_MODEL,
        "prompt": tokens,
        "stream": false,
        "logprobs": null
    }))
    .expect("buffered completion request");
    let resp = Box::pin(router.route_completion(None, &tenant, req_buffered, EXT_MODEL)).await;
    assert_eq!(resp.status(), StatusCode::OK);
    let _ = axum::body::to_bytes(resp.into_body(), 1 << 20)
        .await
        .expect("buffered body reads");
    assert_eq!(mirror.take_invalidations(), vec![0]);
    assert_eq!(mirror.entry_count(), 0);

    // Case B: streaming, non-logprob parallel HTTP PD captures prefill SSE stream in drain task
    // and invalidates from block 0 even while Decode reports cached_tokens = 64.
    mirror.insert_tokens(&tokens, 16);
    assert_eq!(mirror.entry_count(), 4);
    let req_stream: CompletionRequest = serde_json::from_value(serde_json::json!({
        "model": EXT_MODEL,
        "prompt": tokens,
        "stream": true,
        "stream_options": {"include_usage": true},
        "logprobs": null
    }))
    .expect("streaming completion request");
    let resp = Box::pin(router.route_completion(None, &tenant, req_stream, EXT_MODEL)).await;
    assert_eq!(resp.status(), StatusCode::OK);
    let _ = axum::body::to_bytes(resp.into_body(), 1 << 20)
        .await
        .expect("stream body reads");
    // Wait briefly for the spawned prefill drain task to note usage and drop prefill_guard.
    for _ in 0..50 {
        if mirror.entry_count() == 0 {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
    assert_eq!(mirror.take_invalidations(), vec![0]);
    assert_eq!(mirror.entry_count(), 0);
}

#[tokio::test]
async fn grpc_pair_releases_prefill_credit_after_drain_while_decode_pending() {
    let completed_ends = |heard: &Heard| -> Vec<String> {
        heard
            .lock()
            .expect("heard mutex")
            .iter()
            .filter(|entry| entry.starts_with("completed"))
            .cloned()
            .collect()
    };

    // 1. Collect / EOF drain (`finish_at_complete = false`):
    //    `prefill` stays alive (abort-on-drop armed) while `decode` is still pending,
    //    yet Grand Central receives `completed Prefill Ok 200` right when prefill ends.
    let (heard, pair) = heard_pair();
    let prefill_guard = PrefillLoadGuard::Unbounded {
        _guard: pair.prefill.guard(None),
    };
    let decode_guard = pair.decode.guard(None);
    let (d_gate_tx, d_gate_rx) = oneshot::channel();
    let (mut prefill, _p_srv) = scripted_stream(vec![complete_frame(16, 1, 0)], "0").await;
    let (mut decode, _d_srv) =
        gated_stream(Vec::new(), d_gate_rx, vec![complete_frame(16, 4, 0)], "0").await;
    ProtoStream::report_pair_through_with_prefill(
        &mut prefill,
        &mut decode,
        RequestEnd::of(&decode_guard),
        prefill_guard.end(),
    );
    prefill_guard.end().report(200, || true);

    let _cached = drain_prefill(
        &mut prefill,
        vec![Some(prefill_guard)],
        false,
        CollectedAnswer,
        |_| {},
    )
    .await
    .expect("collect prefill drains");
    // Drop `pair` only; `prefill` and `decode` streams stay alive (decode still gated!).
    drop(pair);
    assert!(
        completed_ends(&heard)
            .iter()
            .any(|entry| entry.starts_with("completed Prefill Ok 200")),
        "expected Grand Central prefill completion while decode is pending, got: {:?}",
        completed_ends(&heard)
    );
    assert!(
        !d_gate_tx.is_closed(),
        "decode stream should still be pending"
    );

    let _ = d_gate_tx.send(());
    while decode.next().await.is_some() {}
    prefill.mark_completed();
    decode.mark_completed();
    drop((prefill, decode, decode_guard));
    assert!(
        completed_ends(&heard)
            .iter()
            .any(|entry| entry.starts_with("completed Decode Ok 200")),
        "expected Grand Central decode completion after decode finishes, got: {:?}",
        completed_ends(&heard)
    );

    // 2. Streaming drain (`finish_at_complete = true`):
    //    `drain_prefill` stops at `Complete` without polling EOF; `prefill_end`
    //    must still drop immediately while transport cancellation remains armed
    //    until `prefill` is dropped or marked completed.
    let (heard, pair) = heard_pair();
    let prefill_guard = PrefillLoadGuard::Unbounded {
        _guard: pair.prefill.guard(None),
    };
    let decode_guard = pair.decode.guard(None);
    let (p_gate_tx, p_gate_rx) = oneshot::channel();
    let (d_gate_tx, d_gate_rx) = oneshot::channel();
    let (mut prefill, _p_srv) =
        gated_stream(vec![complete_frame(16, 1, 0)], p_gate_rx, Vec::new(), "0").await;
    let (mut decode, _d_srv) =
        gated_stream(Vec::new(), d_gate_rx, vec![complete_frame(16, 4, 0)], "0").await;
    ProtoStream::report_pair_through_with_prefill(
        &mut prefill,
        &mut decode,
        RequestEnd::of(&decode_guard),
        prefill_guard.end(),
    );
    prefill_guard.end().report(200, || true);

    let _cached = drain_prefill(
        &mut prefill,
        vec![Some(prefill_guard)],
        true,
        StreamedAnswer,
        |_| {},
    )
    .await
    .expect("stream prefill drains at Complete");
    drop(pair);
    assert!(
        completed_ends(&heard)
            .iter()
            .any(|entry| entry.starts_with("completed Prefill Ok 200")),
        "expected Grand Central prefill completion at Complete while decode is pending, got: {:?}",
        completed_ends(&heard)
    );
    assert!(
        !p_gate_tx.is_closed(),
        "prefill transport abort-on-drop must stay armed until decode resolves"
    );
    // Dropping prefill unmarked (e.g., on decode failure) must still cancel transport.
    drop(prefill);
    for _ in 0..50 {
        if p_gate_tx.is_closed() {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
    assert!(
        p_gate_tx.is_closed(),
        "dropping unmarked prefill after draining must preserve transport cancellation"
    );
    let _ = d_gate_tx.send(());
    while decode.next().await.is_some() {}
    decode.mark_completed();
    drop((decode, decode_guard));
}
