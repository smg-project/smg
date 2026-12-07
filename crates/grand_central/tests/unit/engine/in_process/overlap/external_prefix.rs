//! Unit and integration tests for the generic sub-ms `ExternalPrefixCache` /
//! `ExternalPrefixCaches` interface across `overlap`, `InProcess::place`,
//! `match.uncached_tokens`, `pd-pair` / `epd`, and passive zero-RPC invalidation.

use std::sync::{
    atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering},
    Arc,
};

use parking_lot::Mutex;
use smg_worker::{
    identity::{basic::Worker, builder::BasicWorkerBuilder},
    model_card::ModelCard,
    worker::{ConnectionMode, HealthCheckConfig, WorkerStatus, WorkerType},
};

use super::*;
use crate::{
    document::spec::AppliedSpec,
    engine::{
        external_prefix::{ExternalPrefixCache, ExternalPrefixCaches},
        framework::{
            encode_classes::{EncodeClasses, EncodeMember},
            pair_classes::PartnerClasses,
            EncodeItems, EncoderFacts,
        },
        in_process::{
            encode::EncodeLists,
            lists::PublishedList,
            membership::{tests::Registry, Members},
            pair::{PairAdmission, PairLists},
            request::{PlaceRequest, Prompt},
            start::WorkerData,
            InProcess, WorkerLists,
        },
        view::Identity,
    },
    tracking::{Placed, PlacedPair, RequestEnd, SharedEnd, Stated},
};

struct MockExternalCache {
    holds: AtomicBool,
    depth: AtomicU32,
    prefix_calls: AtomicUsize,
    invalidations: Mutex<Vec<(Vec<u64>, usize)>>,
    panic_on_invalidate: AtomicBool,
}

impl MockExternalCache {
    fn new(holds: bool, depth: u32) -> Self {
        Self {
            holds: AtomicBool::new(holds),
            depth: AtomicU32::new(depth),
            prefix_calls: AtomicUsize::new(0),
            invalidations: Mutex::new(Vec::new()),
            panic_on_invalidate: AtomicBool::new(false),
        }
    }

    fn take_invalidations(&self) -> Vec<(Vec<u64>, usize)> {
        mem::take(&mut *self.invalidations.lock())
    }
}

impl ExternalPrefixCache for MockExternalCache {
    fn holds_a_block(&self) -> bool {
        self.holds.load(Ordering::Acquire)
    }

    fn prefix_blocks(&self, _block_hashes: &[u64], _block_size: u32) -> u32 {
        self.prefix_calls.fetch_add(1, Ordering::Relaxed);
        self.depth.load(Ordering::Acquire)
    }

    fn invalidate_from(&self, block_hashes: &[u64], from_block: usize) {
        assert!(
            !self.panic_on_invalidate.load(Ordering::Acquire),
            "simulated external cache invalidation panic"
        );
        self.invalidations
            .lock()
            .push((block_hashes.to_vec(), from_block));
    }
}

struct MockExternalCaches {
    model: String,
    cache: Arc<dyn ExternalPrefixCache>,
    block_size: Option<u32>,
}

impl ExternalPrefixCaches for MockExternalCaches {
    fn cache(&self, model: &str) -> Option<Arc<dyn ExternalPrefixCache>> {
        (model == self.model).then(|| Arc::clone(&self.cache))
    }

    fn block_size(&self, model: &str) -> Option<u32> {
        (model == self.model).then_some(self.block_size).flatten()
    }
}

#[derive(Debug)]
struct NoLimit;

impl PairAdmission for NoLimit {
    fn has_capacity(&self, _: usize) -> bool {
        true
    }

    fn has_room(&self, _: usize) -> bool {
        true
    }
}

fn ready_typed_worker(address: &str, kind: WorkerType) -> Arc<dyn Worker> {
    let health = HealthCheckConfig {
        disable_health_check: true,
        ..HealthCheckConfig::default()
    };
    let worker = <BasicWorkerBuilder>::new(address)
        .model(ModelCard::new(MODEL))
        .worker_type(kind)
        .connection_mode(ConnectionMode::Http)
        .health_config(health)
        .build();
    worker.set_status(WorkerStatus::Ready);
    Arc::new(worker)
}

fn single_placed(placement: crate::tracking::Placement<'_>) -> Placed {
    if placement.owes_events() {
        let worker = Arc::clone(&placement.worker);
        let routing_key = placement.routing_key.map(str::to_owned);
        let (side, _) = placement.kept().sides();
        Placed::by_engine(worker, Some(Box::new(side)), routing_key.as_deref())
    } else {
        Placed::from(placement.worker)
    }
}

fn parse_spec(yaml: &str) -> AppliedSpec {
    let document: PolicySpec = serde_yaml::from_str(yaml).expect("valid yaml");
    let stages = crate::stages::StageRegistry::builtin().asking_by_placing_calls();
    AppliedSpec::validate_in(&document, &stages, &[]).expect("valid spec")
}

#[test]
fn holds_a_block_transitions_refresh_table_and_skip_prefix_blocks_when_empty() {
    let cache = Arc::new(MockExternalCache::new(false, 4));
    let affinity = Affinity::default();
    affinity.set_external_cache(Arc::clone(&cache) as Arc<dyn ExternalPrefixCache>);
    let bed = Bed::new(affinity, preset("cache_aware"), 3);
    let asked = prompt(1_000, 4);

    // While `holds_a_block() == false`, zero calls to `prefix_blocks` and no external overlap.
    assert_eq!(
        bed.states(&request(&asked, 1, NOW), 0),
        holds(0, 4, OverlapSource::None)
    );
    assert_eq!(cache.prefix_calls.load(Ordering::Relaxed), 0);

    // Flip `holds_a_block()` to `true` within the same second: `Table::stands_by_index` refreshes
    // immediately and `state` lifts the overlap to 4/4 (`OverlapSource::Index`).
    cache.holds.store(true, Ordering::Release);
    assert_eq!(
        bed.states(&request(&asked, 2, NOW + 10), 0),
        holds(4, 4, OverlapSource::Index)
    );
    assert_eq!(cache.prefix_calls.load(Ordering::Relaxed), 1);

    // Flip back to `false`: immediate refresh, zero further `prefix_blocks` calls.
    cache.holds.store(false, Ordering::Release);
    assert_eq!(
        bed.states(&request(&asked, 3, NOW + 20), 0),
        holds(0, 4, OverlapSource::None)
    );
    assert_eq!(cache.prefix_calls.load(Ordering::Relaxed), 1);
}

#[test]
fn over_reporting_prefix_blocks_is_clamped_to_prompt_block_count() {
    let cache = Arc::new(MockExternalCache::new(true, 999));
    let affinity = Affinity::default();
    affinity.set_external_cache(Arc::clone(&cache) as Arc<dyn ExternalPrefixCache>);
    let bed = Bed::new(affinity, preset("cache_aware"), 2);
    let asked = prompt(2_000, 4);

    let facts = request(&asked, 1, NOW);
    let estimate = deepest_held(
        &bed.affinity,
        &bed.pool,
        &bed.spec,
        &bed.workers,
        &bed.ids,
        &facts,
    );
    assert_eq!(estimate.effective_blocks, 4);
    assert_eq!(estimate.external_blocks, 4);
    assert!(estimate.cache.is_some());

    // `state` also clamps external depth to the 4 blocks present in the request.
    assert_eq!(bed.states(&facts, 0), holds(4, 4, OverlapSource::Index));
}

#[test]
fn local_holder_stays_strictly_ranked_ahead_of_cold_peer_while_external_lifts_overlap() {
    let (affinity, _, index) = hosted(true);
    let index = index.expect("the index");
    let asked = prompt(3_000, 4);
    // Worker 0 holds 3 blocks locally; Worker 1 holds 0 blocks locally.
    store(&index, 0, &hashes_of(&asked)[..3]);

    // External cache holds all 4 blocks.
    let cache = Arc::new(MockExternalCache::new(true, 4));
    affinity.set_external_cache(Arc::clone(&cache) as Arc<dyn ExternalPrefixCache>);
    let bed = Bed::new(affinity, preset("cache_aware"), 2);

    // Local holder list must ONLY name Worker 0 at depth 3; cold Worker 1 is never promoted to a
    // local holder so local L1/L2 affinity wins tie-breaks.
    assert_eq!(bed.holders(&asked, NOW), [(0, 3, 0)]);

    // When a pick lands on Worker 1 (0 local blocks), `state` lifts overlap to 4/4 for
    // `spill.uncached_credit` and `sent.uncached_tokens`.
    assert_eq!(
        bed.states(&request(&asked, 1, NOW), 1),
        holds(4, 4, OverlapSource::Index)
    );
    // And `deepest` inside `ActiveExternalGuard` lifts to 4/4 too.
    let _guard = ActiveExternalGuard::enter(4);
    let feed = Feed::Named(AffinityRows {
        holders: &[AffinityHolder {
            row: 0,
            overlap_blocks: 3,
            predicted_blocks: 0,
        }],
        warming: &[],
        thin: false,
        mean_in_flight: None,
        tree: None,
    });
    assert_eq!(deepest(feed, None, 4), holds(4, 4, OverlapSource::Index));
}

#[test]
fn in_process_match_uncached_tokens_and_passive_invalidation_boundaries() {
    let yaml = format!(
        r#"
apiVersion: smg.policy/v1
generation: 1
profiles:
  warm:
    filter: [healthy]
    pick: passthrough
  cold:
    filter: [healthy]
    pick: random
bindings:
  - match: {{ model: "{MODEL}", uncached_tokens: {{ max: 32 }} }}
    plan: single
    profile: warm
  - match: {{ model: "{MODEL}" }}
    plan: single
    profile: cold
"#
    );
    let spec = parse_spec(&yaml);
    let cache = Arc::new(MockExternalCache::new(true, 4));
    let registry = Arc::new(Registry::new());
    let members: Arc<dyn Members> = Arc::clone(&registry) as Arc<dyn Members>;
    let data = WorkerData::of(members, None, None)
        .with_external_cache(Arc::clone(&cache) as Arc<dyn ExternalPrefixCache>);
    let (engine, _task) = InProcess::start(spec, data);

    let workers: Vec<Arc<dyn Worker>> = [
        ready_typed_worker("http://ext-w0:8000", WorkerType::Regular),
        ready_typed_worker("http://ext-w1:8000", WorkerType::Regular),
    ]
    .into();
    for w in &workers {
        registry.register(Arc::clone(w));
    }
    let published = PublishedList::new(workers.into());

    // 64 tokens = 4 blocks of 16 tokens; verifiable = min(4, (64 - 1) / 16) = 3 blocks (48 tokens).
    let tokens: Vec<u32> = (1..=64).collect();
    let expected_hashes = PromptHashes::hash_token_blocks(&tokens, BLOCK, HashSeeds::PLAIN.event);
    let mut prompt_req = Prompt::NONE;
    prompt_req.tokens = Some(&tokens);
    let mut req = PlaceRequest::of(MODEL, WorkerLists::Single(published.lent()));
    req.prompt = prompt_req;

    // 1. Exact last-block-recomputation boundary: 48 cached tokens (3 blocks) does NOT invalidate.
    let placement = engine.place(&req).expect("placed");
    assert_eq!(placement.profile, "warm");
    let placed = single_placed(placement);
    let guard = placed.guard(None);
    assert!(RequestEnd::reads_cached_of(&guard));
    let end = RequestEnd::of(&guard);
    assert!(end.reads_cached_tokens());
    end.note_cached_tokens(48);
    end.report(200, || true);
    drop(end);
    drop(guard);
    assert!(
        cache.take_invalidations().is_empty(),
        "48 cached tokens on a 64-token prompt satisfies last-block recomputation"
    );

    // 2. Partial eviction: 16 cached tokens (1 block < 3) invalidates from block 1.
    let placement = engine.place(&req).expect("placed");
    let placed = single_placed(placement);
    let guard = placed.guard(None);
    let end = RequestEnd::of(&guard);
    end.note_cached_tokens(16);
    end.report(200, || true);
    drop(end);
    drop(guard);
    assert_eq!(
        cache.take_invalidations(),
        vec![(expected_hashes.clone(), 1)]
    );

    // 3. Complete miss: 0 cached tokens invalidates from block 0.
    let placement = engine.place(&req).expect("placed");
    let placed = single_placed(placement);
    let guard = placed.guard(None);
    let end = RequestEnd::of(&guard);
    end.note_cached_tokens(0);
    end.report(200, || true);
    drop(end);
    drop(guard);
    assert_eq!(
        cache.take_invalidations(),
        vec![(expected_hashes.clone(), 0)]
    );

    // 4. Failed 500 response MUST NOT invalidate even with `note_cached_tokens(0)`.
    let placement = engine.place(&req).expect("placed");
    let placed = single_placed(placement);
    let guard = placed.guard(None);
    let end = RequestEnd::of(&guard);
    end.note_cached_tokens(0);
    end.report(500, || true);
    drop(end);
    drop(guard);
    assert!(cache.take_invalidations().is_empty());

    // 5. Cancelled/dropped request (no status reported) MUST NOT invalidate.
    let placement = engine.place(&req).expect("placed");
    let placed = single_placed(placement);
    let guard = placed.guard(None);
    let end = RequestEnd::of(&guard);
    end.note_cached_tokens(0);
    drop(end);
    drop(guard);
    assert!(cache.take_invalidations().is_empty());

    // 6. Clean 200 without `note_cached_tokens` MUST NOT invalidate.
    let placement = engine.place(&req).expect("placed");
    let placed = single_placed(placement);
    let guard = placed.guard(None);
    let end = RequestEnd::of(&guard);
    end.report(200, || true);
    drop(end);
    drop(guard);
    assert!(cache.take_invalidations().is_empty());

    // 7. Batch `SharedEnd`: records the minimum across answers regardless of report order
    //    (`48` then `16` -> block 1, and reverse `16` then `48` -> block 1).
    for (first_cached, second_cached) in [(48u32, 16u32), (16u32, 48u32)] {
        let placement = engine.place(&req).expect("placed");
        let placed = single_placed(placement);
        let guard = placed.guard(None);
        let shared = SharedEnd::among(RequestEnd::of(&guard));
        let r1 = shared.reader();
        let r2 = shared.reader();
        r1.note_cached_tokens(first_cached);
        r1.take(false).report(200, || true);
        r2.note_cached_tokens(second_cached);
        r2.take(false).report(200, || true);
        drop(r1);
        drop(r2);
        drop(shared);
        drop(guard);
        assert_eq!(
            cache.take_invalidations(),
            vec![(expected_hashes.clone(), 1)],
            "batch min failed for order ({first_cached}, {second_cached})"
        );
    }

    // 8. Cold fallback when `holds_a_block() == false`: matches `cold`, no cached feedback needed.
    cache.holds.store(false, Ordering::Release);
    let placement = engine.place(&req).expect("placed");
    assert_eq!(placement.profile, "cold");
    let placed = single_placed(placement);
    let guard = placed.guard(None);
    assert!(!RequestEnd::reads_cached_of(&guard));
    drop(guard);
}

#[test]
fn pd_pair_and_epd_use_external_cache_and_only_prefill_side_invalidates() {
    let pair_yaml = format!(
        r#"
apiVersion: smg.policy/v1
generation: 1
profiles:
  warm:
    filter: [healthy]
    pick: passthrough
  cold:
    filter: [healthy]
    pick: random
bindings:
  - match: {{ model: "{MODEL}", uncached_tokens: {{ max: 32 }} }}
    plan: pd-pair
    profiles: {{ prefill: warm, decode: warm }}
  - match: {{ model: "{MODEL}" }}
    plan: pd-pair
    profiles: {{ prefill: cold, decode: cold }}
"#
    );
    let epd_yaml = format!(
        r#"
apiVersion: smg.policy/v1
generation: 1
profiles:
  warm:
    filter: [healthy]
    pick: passthrough
  cold:
    filter: [healthy]
    pick: random
bindings:
  - match: {{ model: "{MODEL}", uncached_tokens: {{ max: 32 }} }}
    plan: epd
    profiles: {{ encode: warm, prefill: warm, decode: warm }}
  - match: {{ model: "{MODEL}" }}
    plan: epd
    profiles: {{ encode: cold, prefill: cold, decode: cold }}
"#
    );
    let cache = Arc::new(MockExternalCache::new(true, 4));
    let caches: Arc<dyn ExternalPrefixCaches> = Arc::new(MockExternalCaches {
        model: MODEL.to_owned(),
        cache: Arc::clone(&cache) as Arc<dyn ExternalPrefixCache>,
        block_size: Some(BLOCK),
    });
    let registry = Arc::new(Registry::new());
    let members: Arc<dyn Members> = Arc::clone(&registry) as Arc<dyn Members>;
    let (pair_engine, _pair_task) = InProcess::start(
        parse_spec(&pair_yaml),
        WorkerData::of(Arc::clone(&members), None, None).with_external_caches(Arc::clone(&caches)),
    );
    let (epd_engine, _epd_task) = InProcess::start(
        parse_spec(&epd_yaml),
        WorkerData::of(members, None, None).with_external_caches(caches),
    );

    let prefills: Vec<Arc<dyn Worker>> =
        vec![ready_typed_worker("http://p0:8000", WorkerType::Prefill)];
    let decodes: Vec<Arc<dyn Worker>> =
        vec![ready_typed_worker("http://d0:8000", WorkerType::Decode)];
    let encoders: Vec<Arc<dyn Worker>> =
        vec![ready_typed_worker("http://e0:8000", WorkerType::Encode)];
    for w in prefills.iter().chain(&decodes).chain(&encoders) {
        registry.register(Arc::clone(w));
    }
    let prefill_list = PublishedList::new(prefills.into());
    let decode_list = PublishedList::new(decodes.into());
    let encode_list = PublishedList::new(encoders.into());
    let classes = PartnerClasses::number(1, [[0u32].as_slice()]);
    let offer = crate::store::EncodeOffer {
        handoff: crate::store::EncodeHandoff::Rendezvous,
        ..Default::default()
    };
    let member = EncodeMember::of("test", &offer);
    let ends = EncodeClasses::derive([member], [member]);
    let encoder_facts: Vec<EncoderFacts> = ends.encoder_facts([&offer]);
    let prefill_classes = [ends.prefill_class(0)];

    let tokens: Vec<u32> = (100..164).collect();
    let expected_hashes = PromptHashes::hash_token_blocks(&tokens, BLOCK, HashSeeds::PLAIN.event);
    let mut prompt_req = Prompt::NONE;
    prompt_req.tokens = Some(&tokens);

    // Test pd-pair: prefill side reads cached tokens, decode side does NOT.
    let pair_lists = PairLists::of(prefill_list.lent(), decode_list.lent(), &classes, &NoLimit);
    let mut pair_req = PlaceRequest::of(MODEL, WorkerLists::Pair(pair_lists));
    pair_req.prompt = prompt_req;
    let placement = pair_engine.place(&pair_req).expect("pd-pair placed");
    assert_eq!(placement.profile, "warm");
    let placed_pair = PlacedPair::by_engine(placement, Stated::nothing()).expect("pair placement");

    let prefill_guard = placed_pair.prefill.guard(None);
    let decode_guard = placed_pair.decode.guard(None);
    assert!(
        RequestEnd::reads_cached_of(&prefill_guard),
        "prefill side must read cached_tokens"
    );
    assert!(
        !RequestEnd::reads_cached_of(&decode_guard),
        "decode side must not read cached_tokens"
    );

    // Reporting 0 on decode side alone must NOT invalidate.
    let decode_end = RequestEnd::of(&decode_guard);
    decode_end.note_cached_tokens(0);
    decode_end.report(200, || true);
    drop(decode_end);
    drop(decode_guard);
    assert!(cache.take_invalidations().is_empty());

    // Reporting 0 on prefill side invalidates from block 0.
    let prefill_end = RequestEnd::of(&prefill_guard);
    prefill_end.note_cached_tokens(0);
    prefill_end.report(200, || true);
    drop(prefill_end);
    drop(prefill_guard);
    assert_eq!(
        cache.take_invalidations(),
        vec![(expected_hashes.clone(), 0)]
    );

    // Test epd: warm external hit routes via `warm` binding too and prefill side invalidates.
    let epd_lists = EncodeLists::of(
        PairLists::of(prefill_list.lent(), decode_list.lent(), &classes, &NoLimit),
        encode_list.lent(),
        &encoder_facts,
        &prefill_classes,
    );
    let mut epd_req = PlaceRequest::of(MODEL, WorkerLists::Encode(epd_lists));
    epd_req.prompt = prompt_req;
    let mut items = EncodeItems::default();
    let item_key = [Identity::hashed(42u64)];
    items.keys = &item_key;
    epd_req.encode = Some(items);
    let epd_placement = epd_engine.place(&epd_req).expect("epd placed");
    assert_eq!(epd_placement.profile, "warm");
    let epd_pair = PlacedPair::by_engine(epd_placement, Stated::nothing()).expect("epd pair");
    let p_guard = epd_pair.prefill.guard(None);
    assert!(RequestEnd::reads_cached_of(&p_guard));
    let p_end = RequestEnd::of(&p_guard);
    p_end.note_cached_tokens(0);
    p_end.report(200, || true);
    drop(p_end);
    drop(p_guard);
    assert_eq!(cache.take_invalidations(), vec![(expected_hashes, 0)]);
}

#[test]
fn panicking_invalidate_from_is_isolated_and_releases_load_guard() {
    let yaml = format!(
        r#"
apiVersion: smg.policy/v1
generation: 1
profiles:
  warm:
    filter: [healthy]
    pick: passthrough
  cold:
    filter: [healthy]
    pick: random
bindings:
  - match: {{ model: "{MODEL}", uncached_tokens: {{ max: 32 }} }}
    plan: single
    profile: warm
  - match: {{ model: "{MODEL}" }}
    plan: single
    profile: cold
"#
    );
    let spec = parse_spec(&yaml);
    let cache = Arc::new(MockExternalCache::new(true, 4));
    cache.panic_on_invalidate.store(true, Ordering::Release);
    let registry = Arc::new(Registry::new());
    let members: Arc<dyn Members> = Arc::clone(&registry) as Arc<dyn Members>;
    let data = WorkerData::of(members, None, None)
        .with_external_cache(Arc::clone(&cache) as Arc<dyn ExternalPrefixCache>);
    let (engine, _task) = InProcess::start(spec, data);

    let worker = ready_typed_worker("http://panic-w0:8000", WorkerType::Regular);
    registry.register(Arc::clone(&worker));
    let published = PublishedList::new(vec![Arc::clone(&worker)].into());

    let tokens: Vec<u32> = (1..=64).collect();
    let mut prompt_req = Prompt::NONE;
    prompt_req.tokens = Some(&tokens);
    let mut req = PlaceRequest::of(MODEL, WorkerLists::Single(published.lent()));
    req.prompt = prompt_req;

    let placement = engine.place(&req).expect("placed");
    let placed = single_placed(placement);
    let guard = placed.guard(None);
    assert_eq!(worker.load(), 1);
    let end = RequestEnd::of(&guard);
    end.note_cached_tokens(0);
    end.report(200, || true);
    // Dropping `end` and `guard` triggers `invalidate_from`, which panics; `word_caught` must
    // swallow the panic, count `unheard() == 1`, and still release the worker load guard!
    drop(end);
    drop(guard);

    assert_eq!(engine.unheard(), 1);
    assert_eq!(worker.load(), 0);
}

#[cfg(feature = "controller")]
#[test]
fn memory_store_lend_external_caches_registers_lookup() {
    let store = crate::store::MemoryStore::new();
    let cache = Arc::new(MockExternalCache::new(true, 3));
    let first = Arc::new(MockExternalCaches {
        model: MODEL.to_owned(),
        cache: Arc::clone(&cache) as Arc<dyn ExternalPrefixCache>,
        block_size: Some(BLOCK),
    });
    let second = Arc::new(MockExternalCaches {
        model: MODEL.to_owned(),
        cache: cache as Arc<dyn ExternalPrefixCache>,
        block_size: Some(BLOCK * 2),
    });
    store.lend_external_caches(first);
    assert_eq!(
        store.snapshot().front().affinity().block_size(MODEL),
        Some(BLOCK)
    );
    // Second call is ignored (set-once semantics).
    store.lend_external_caches(second);
    assert_eq!(
        store.snapshot().front().affinity().block_size(MODEL),
        Some(BLOCK)
    );
}

#[test]
fn external_overlap_lifts_tree_match_and_map_head_when_larger() {
    let _guard = ActiveExternalGuard::enter(3);
    // Tree match holds 16/64 (25%), external holds 3/4 (75%) -> external wins.
    let tree_feed = Feed::Named(AffinityRows {
        holders: &[AffinityHolder {
            row: 0,
            overlap_blocks: 0,
            predicted_blocks: 1,
        }],
        warming: &[],
        thin: false,
        mean_in_flight: None,
        tree: Some(TreeMatch::new(16, 64)),
    });
    assert_eq!(
        deepest(tree_feed, None, 4),
        holds(3, 4, OverlapSource::Index)
    );

    // Tree match holds 56/64 (87.5%), external holds 3/4 (75%) -> tree match wins.
    let deeper_tree = Feed::Named(AffinityRows {
        holders: &[AffinityHolder {
            row: 0,
            overlap_blocks: 0,
            predicted_blocks: 3,
        }],
        warming: &[],
        thin: false,
        mean_in_flight: None,
        tree: Some(TreeMatch::new(56, 64)),
    });
    assert_eq!(
        deepest(deeper_tree, None, 4),
        Overlap::in_tree(56, 64, false)
    );

    // `state_head` lifts a miss on a placement map when external cache holds 3/4 blocks.
    let asked = prompt(4_000, 4);
    let facts = request(&asked, 1, NOW);
    let mut decision = picked(0, WorkerId(0));
    let empty_named = AffinityRows {
        holders: &[],
        warming: &[],
        thin: false,
        mean_in_flight: None,
        tree: None,
    };
    state_head(&mut decision, empty_named, &facts, BLOCK);
    assert_eq!(
        decision.pick().expect("pick").overlap(),
        holds(3, 4, OverlapSource::Index)
    );
}

#[test]
fn placement_size_pin_holds_with_external_prediction() {
    assert!(
        size_of::<crate::tracking::Placement<'_>>() <= 104,
        "Placement must stay <= 104 bytes"
    );
}

#[test]
fn cache_indexes_external_cache_fallback_and_nested_hit_scope_work() {
    struct IndexesWithExternal {
        cache: Arc<dyn ExternalPrefixCache>,
    }

    impl CacheIndexes for IndexesWithExternal {
        fn index(&self, _model: &str) -> Option<Arc<dyn CacheIndex>> {
            None
        }

        fn block_size(&self, _model: &str) -> Option<u32> {
            Some(BLOCK)
        }

        fn external_cache(&self, model: &str) -> Option<Arc<dyn ExternalPrefixCache>> {
            (model == MODEL).then(|| Arc::clone(&self.cache))
        }
    }

    let yaml = format!(
        r#"
apiVersion: smg.policy/v1
generation: 1
profiles:
  warm:
    filter: [healthy]
    pick: passthrough
  cold:
    filter: [healthy]
    pick: random
bindings:
  - match: {{ model: "{MODEL}", uncached_tokens: {{ max: 32 }} }}
    plan: single
    profile: warm
  - match: {{ model: "{MODEL}" }}
    plan: single
    profile: cold
"#
    );
    let cache = Arc::new(MockExternalCache::new(true, 4));
    let indexes: Arc<dyn CacheIndexes> = Arc::new(IndexesWithExternal {
        cache: Arc::clone(&cache) as Arc<dyn ExternalPrefixCache>,
    });
    let registry = Arc::new(Registry::new());
    let members: Arc<dyn Members> = Arc::clone(&registry) as Arc<dyn Members>;
    let (engine, _task) = InProcess::start(
        parse_spec(&yaml),
        WorkerData::of(members, None, Some(indexes)),
    );
    let worker = ready_typed_worker("http://idx-ext-w0:8000", WorkerType::Regular);
    registry.register(Arc::clone(&worker));
    let published = PublishedList::new(vec![worker].into());

    let tokens: Vec<u32> = (1..=64).collect();
    let expected_hashes = PromptHashes::hash_token_blocks(&tokens, BLOCK, HashSeeds::PLAIN.event);
    let mut req = PlaceRequest::of(MODEL, WorkerLists::Single(published.lent()));
    req.prompt.tokens = Some(&tokens);

    let placement = engine
        .place(&req)
        .expect("placed via CacheIndexes::external_cache");
    assert_eq!(placement.profile, "warm");
    let placed = single_placed(placement);
    let guard = placed.guard(None);
    assert!(RequestEnd::reads_cached_of(&guard));
    let end = RequestEnd::of(&guard);
    end.note_cached_tokens(0);
    end.report(200, || true);
    drop(end);
    drop(guard);
    assert_eq!(cache.take_invalidations(), vec![(expected_hashes, 0)]);

    // Nested ExternalHitScope restores outer hit without leaking or clobbering.
    let outer_hashes = [11u64, 22, 33, 44];
    let inner_hashes = [99u64, 88];
    let outer_facts = RequestFacts {
        model: MODEL,
        block_hashes: &outer_hashes,
        block_size: BLOCK,
        prompt_tokens: 64,
        hash_kind: HashKind::Token,
        ..RequestFacts::default()
    };
    let inner_facts = RequestFacts {
        model: MODEL,
        block_hashes: &inner_hashes,
        block_size: BLOCK,
        prompt_tokens: 32,
        hash_kind: HashKind::Token,
        ..RequestFacts::default()
    };
    let outer_scope = ExternalHitScope::enter();
    note_external_hit(
        Arc::clone(&cache) as Arc<dyn ExternalPrefixCache>,
        &outer_facts,
        BLOCK,
        3,
    );
    {
        let _inner_scope = ExternalHitScope::enter();
        note_external_hit(
            Arc::clone(&cache) as Arc<dyn ExternalPrefixCache>,
            &inner_facts,
            BLOCK,
            1,
        );
        // Dropped without taking: must not clobber outer hit.
    }
    let taken = take_external_hit().expect("outer hit preserved");
    assert_eq!(taken.blocks, 3);
    assert_eq!(&*taken.block_hashes, &outer_hashes);
    drop(outer_scope);
    assert!(take_external_hit().is_none());
}

#[test]
fn external_prediction_invalidation_boundary_randomized_matches_reference() {
    use crate::tracking::placement::ExternalPrediction;

    // Explicit edge cases first.
    assert_eq!(ExternalPrediction::invalidation_block(0, 16, 4, 0), None);
    assert_eq!(ExternalPrediction::invalidation_block(64, 0, 4, 0), None);
    assert_eq!(ExternalPrediction::invalidation_block(64, 16, 0, 0), None);
    // Exact 4-block prompt (64 tokens): block 3 is recomputed -> verifiable = 3.
    assert_eq!(ExternalPrediction::invalidation_block(64, 16, 4, 48), None);
    assert_eq!(
        ExternalPrediction::invalidation_block(64, 16, 4, 47),
        Some(2)
    );
    // 65-token prompt (4 full blocks + 1 trailing token): all 4 full blocks verifiable.
    assert_eq!(ExternalPrediction::invalidation_block(65, 16, 4, 64), None);
    assert_eq!(
        ExternalPrediction::invalidation_block(65, 16, 4, 48),
        Some(3)
    );

    // 1,000 seeded xorshift64 cases spanning partial blocks, exact boundaries,
    // oversized reports, and zero cached tokens.
    let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let block_sizes = [1u32, 4, 8, 16, 32, 64, 128];
    for _ in 0..1_000 {
        let block_size = block_sizes[(next() as usize) % block_sizes.len()];
        let prompt_tokens = (next() % 513) as u32;
        let max_blocks = (prompt_tokens / block_size).min(u32::from(u16::MAX));
        let external_blocks = (next() % u64::from(max_blocks + 3)) as u16;
        let reported_cached = (next() % u64::from(prompt_tokens + block_size + 1)) as u32;

        let got = ExternalPrediction::invalidation_block(
            prompt_tokens,
            block_size,
            external_blocks,
            reported_cached,
        );
        // Reference model: last token is always recomputed, so only full blocks
        // strictly preceding the last token are guaranteed reusable.
        let expected = if prompt_tokens == 0 || external_blocks == 0 {
            None
        } else {
            let guaranteed_full_blocks = (prompt_tokens - 1) / block_size;
            let verifiable = u32::from(external_blocks).min(guaranteed_full_blocks);
            let reported_full_blocks = reported_cached / block_size;
            if reported_full_blocks < verifiable {
                Some(reported_full_blocks as usize)
            } else {
                None
            }
        };
        assert_eq!(
            got, expected,
            "mismatch for prompt_tokens={prompt_tokens} block_size={block_size} external_blocks={external_blocks} reported_cached={reported_cached}"
        );
    }
}

#[test]
fn cardless_or_multi_model_worker_resolves_external_cache_and_block_size_by_request_model() {
    const REQUEST_MODEL: &str = "secondary-model";
    const CUSTOM_BLOCK: u32 = 32;

    let yaml = format!(
        r#"
apiVersion: smg.policy/v1
generation: 1
profiles:
  warm:
    filter: [healthy]
    pick: passthrough
  cold:
    filter: [healthy]
    pick: random
bindings:
  - match: {{ model: "{REQUEST_MODEL}", uncached_tokens: {{ max: 32 }} }}
    plan: single
    profile: warm
  - match: {{ model: "{REQUEST_MODEL}" }}
    plan: single
    profile: cold
"#
    );
    // Cache & custom block_size=32 are registered ONLY under REQUEST_MODEL,
    // while the worker's primary model_id() is different ("primary-model").
    let cache = Arc::new(MockExternalCache::new(true, 2));
    let caches: Arc<dyn ExternalPrefixCaches> = Arc::new(MockExternalCaches {
        model: REQUEST_MODEL.to_owned(),
        cache: Arc::clone(&cache) as Arc<dyn ExternalPrefixCache>,
        block_size: Some(CUSTOM_BLOCK),
    });
    let registry = Arc::new(Registry::new());
    let members: Arc<dyn Members> = Arc::clone(&registry) as Arc<dyn Members>;
    let (engine, _task) = InProcess::start(
        parse_spec(&yaml),
        WorkerData::of(members, None, None).with_external_caches(caches),
    );
    // Cardless BasicWorker whose model_id() defaults to "unknown" (!= REQUEST_MODEL).
    let health = HealthCheckConfig {
        disable_health_check: true,
        ..HealthCheckConfig::default()
    };
    let worker = <BasicWorkerBuilder>::new("http://cardless-w0:8000")
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Http)
        .health_config(health)
        .build();
    worker.set_status(WorkerStatus::Ready);
    let worker: Arc<dyn Worker> = Arc::new(worker);
    assert_ne!(worker.model_id(), REQUEST_MODEL);
    registry.register(Arc::clone(&worker));
    let published = PublishedList::new(vec![worker].into());

    // 64 tokens at custom block_size=32 -> 2 blocks (at default block_size=16 it would be 4 blocks).
    let tokens: Vec<u32> = (200..264).collect();
    let expected_hashes =
        PromptHashes::hash_token_blocks(&tokens, CUSTOM_BLOCK, HashSeeds::PLAIN.event);
    assert_eq!(expected_hashes.len(), 2);

    let mut req = PlaceRequest::of(REQUEST_MODEL, WorkerLists::Single(published.lent()));
    req.prompt.tokens = Some(&tokens);

    let placement = engine
        .place(&req)
        .expect("placed via request.model fallback");
    assert_eq!(placement.profile, "warm");

    // Verify block_size=32 was actually used for hashing and invalidation:
    // reporting 0 cached tokens invalidates the 2-element 32-token block hashes.
    let placed = single_placed(placement);
    let guard = placed.guard(None);
    assert!(RequestEnd::reads_cached_of(&guard));
    let end = RequestEnd::of(&guard);
    end.note_cached_tokens(0);
    end.report(200, || true);
    drop(end);
    drop(guard);
    assert_eq!(cache.take_invalidations(), vec![(expected_hashes, 0)]);
}

#[test]
fn multi_model_worker_resolves_requested_model_cache_and_block_size_without_cross_model_fallback() {
    struct MultiModelCaches {
        entries: Vec<(String, Arc<dyn ExternalPrefixCache>, Option<u32>)>,
    }

    impl ExternalPrefixCaches for MultiModelCaches {
        fn cache(&self, model: &str) -> Option<Arc<dyn ExternalPrefixCache>> {
            self.entries
                .iter()
                .find(|(m, _, _)| m == model)
                .map(|(_, c, _)| Arc::clone(c))
        }

        fn block_size(&self, model: &str) -> Option<u32> {
            self.entries
                .iter()
                .find(|(m, _, _)| m == model)
                .and_then(|(_, _, b)| *b)
        }
    }

    const PRIMARY: &str = "model-a";
    const SECONDARY: &str = "model-b";
    const BLOCK_A: u32 = 16;
    const BLOCK_B: u32 = 32;

    let yaml = format!(
        r#"
apiVersion: smg.policy/v1
generation: 1
profiles:
  warm:
    filter: [healthy]
    pick: passthrough
  cold:
    filter: [healthy]
    pick: random
bindings:
  - match: {{ model: "{PRIMARY}", uncached_tokens: {{ max: 32 }} }}
    plan: single
    profile: warm
  - match: {{ model: "{PRIMARY}" }}
    plan: single
    profile: cold
  - match: {{ model: "{SECONDARY}", uncached_tokens: {{ max: 32 }} }}
    plan: single
    profile: warm
  - match: {{ model: "{SECONDARY}" }}
    plan: single
    profile: cold
"#
    );

    let make_multi_worker = |url: &str| -> Arc<dyn Worker> {
        let health = HealthCheckConfig {
            disable_health_check: true,
            ..HealthCheckConfig::default()
        };
        let worker = <BasicWorkerBuilder>::new(url)
            .models(vec![ModelCard::new(PRIMARY), ModelCard::new(SECONDARY)])
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Http)
            .health_config(health)
            .build();
        worker.set_status(WorkerStatus::Ready);
        Arc::new(worker)
    };

    // Part 1: BOTH model-a and model-b caches registered. A request for model-b must
    // select cache(B) with block_size=32, never consulting or invalidating cache(A).
    let cache_a = Arc::new(MockExternalCache::new(true, 4));
    let cache_b = Arc::new(MockExternalCache::new(true, 2));
    let caches: Arc<dyn ExternalPrefixCaches> = Arc::new(MultiModelCaches {
        entries: vec![
            (
                PRIMARY.to_owned(),
                Arc::clone(&cache_a) as Arc<dyn ExternalPrefixCache>,
                Some(BLOCK_A),
            ),
            (
                SECONDARY.to_owned(),
                Arc::clone(&cache_b) as Arc<dyn ExternalPrefixCache>,
                Some(BLOCK_B),
            ),
        ],
    });
    let registry = Arc::new(Registry::new());
    let members: Arc<dyn Members> = Arc::clone(&registry) as Arc<dyn Members>;
    let (engine, _task) = InProcess::start(
        parse_spec(&yaml),
        WorkerData::of(members, None, None).with_external_caches(caches),
    );
    let worker = make_multi_worker("http://multi-w0:8000");
    assert_eq!(worker.model_id(), PRIMARY);
    registry.register(Arc::clone(&worker));
    let published = PublishedList::new(vec![worker].into());

    let tokens: Vec<u32> = (300..364).collect();
    let expected_hashes_b =
        PromptHashes::hash_token_blocks(&tokens, BLOCK_B, HashSeeds::PLAIN.event);
    assert_eq!(expected_hashes_b.len(), 2);

    let mut req_b = PlaceRequest::of(SECONDARY, WorkerLists::Single(published.lent()));
    req_b.prompt.tokens = Some(&tokens);
    let placement = engine.place(&req_b).expect("model-b placed");
    assert_eq!(placement.profile, "warm");
    assert_eq!(
        cache_a.prefix_calls.load(Ordering::Acquire),
        0,
        "request for secondary model-b must never consult primary model-a cache"
    );
    assert!(cache_b.prefix_calls.load(Ordering::Acquire) >= 1);

    let placed = single_placed(placement);
    let guard = placed.guard(None);
    assert!(RequestEnd::reads_cached_of(&guard));
    let end = RequestEnd::of(&guard);
    end.note_cached_tokens(0);
    end.report(200, || true);
    drop(end);
    drop(guard);
    assert!(
        cache_a.take_invalidations().is_empty(),
        "model-b completion must never invalidate model-a cache"
    );
    assert_eq!(cache_b.take_invalidations(), vec![(expected_hashes_b, 0)]);

    // Part 2: ONLY model-a cache registered (model-b has None). A request for model-b must
    // NOT fall back to primary model-a's cache.
    let cache_a_only = Arc::new(MockExternalCache::new(true, 4));
    let only_a: Arc<dyn ExternalPrefixCaches> = Arc::new(MultiModelCaches {
        entries: vec![(
            PRIMARY.to_owned(),
            Arc::clone(&cache_a_only) as Arc<dyn ExternalPrefixCache>,
            Some(BLOCK_A),
        )],
    });
    let registry2 = Arc::new(Registry::new());
    let members2: Arc<dyn Members> = Arc::clone(&registry2) as Arc<dyn Members>;
    let (engine2, _task2) = InProcess::start(
        parse_spec(&yaml),
        WorkerData::of(members2, None, None).with_external_caches(only_a),
    );
    let worker2 = make_multi_worker("http://multi-w1:8000");
    registry2.register(Arc::clone(&worker2));
    let published2 = PublishedList::new(vec![worker2].into());

    let mut req_b2 = PlaceRequest::of(SECONDARY, WorkerLists::Single(published2.lent()));
    req_b2.prompt.tokens = Some(&tokens);
    let placement2 = engine2.place(&req_b2).expect("model-b placed cold");
    assert_eq!(placement2.profile, "cold");
    assert_eq!(cache_a_only.prefix_calls.load(Ordering::Acquire), 0);
    let placed2 = single_placed(placement2);
    let guard2 = placed2.guard(None);
    assert!(!RequestEnd::reads_cached_of(&guard2));
    drop(guard2);
}

#[test]
fn nested_text_placement_and_string_tree_decision_do_not_inherit_outer_external_depth() {
    struct StringTreeIndexes {
        tree: Arc<StringTree>,
    }

    impl CacheIndexes for StringTreeIndexes {
        fn index(&self, _model: &str) -> Option<Arc<dyn CacheIndex>> {
            None
        }

        fn block_size(&self, _model: &str) -> Option<u32> {
            None
        }

        fn string_tree(&self, _model: &str, _phase: Phase) -> Option<Arc<StringTree>> {
            Some(Arc::clone(&self.tree))
        }
    }

    // Part 1: Direct nested string-tree decision inside an active outer external guard
    // must NOT inherit the outer decision's ACTIVE_EXTERNAL blocks.
    let string_tree = Arc::new(StringTree::new());
    let affinity = Affinity::default();
    affinity.set_indexes(Arc::new(StringTreeIndexes {
        tree: Arc::clone(&string_tree),
    }));
    let spec = preset("cache_aware");
    let workers: Vec<Arc<dyn Worker>> = vec![ready_typed_worker(
        "http://nested-w0:8000",
        WorkerType::Regular,
    )];
    let ids = [WorkerId(0)];
    let pool = PoolAffinity::default();

    let outer_guard = ActiveExternalGuard::enter(4);
    assert_eq!(active_external_blocks(), 4);

    let mut text_facts = RequestFacts {
        model: MODEL,
        hash_kind: HashKind::Text,
        prompt_tokens: 64,
        ..RequestFacts::default()
    };
    // > 128 UTF-8 bytes (> 32 estimated text tokens) so an uncached text prompt exceeds
    // `uncached_tokens: { max: 32 }` and must route to `cold`.
    let text_prompt = "completely uncached nested text prompt for string tree isolation repeated to exceed thirty two estimated prompt tokens cleanly across the binding threshold without hitting any cache entry";
    let inner_decision = decide_hashed(
        &affinity,
        &pool,
        &spec,
        &workers,
        &ids,
        &mut text_facts,
        None,
        |_| None,
        || Some(TextKey::of(Cow::Borrowed(text_prompt), 0)),
        |_| true,
        no_list,
        &|_, _| None,
        Instant::now,
        |_| picked(0, WorkerId(0)),
    );
    let inner_overlap = inner_decision.pick().expect("inner pick").overlap();
    assert_eq!(
        inner_overlap.blocks, 0,
        "nested string-tree decision must not inherit outer ACTIVE_EXTERNAL blocks"
    );
    assert_eq!(inner_overlap.source, OverlapSource::None);
    assert_eq!(
        active_external_blocks(),
        4,
        "outer ACTIVE_EXTERNAL depth must be restored after nested decision"
    );
    drop(outer_guard);
    assert_eq!(active_external_blocks(), 0);

    // Part 2: Actual nested `InProcess::place` from inside a route `admits` callback
    // while an outer token request has an active external hit: inner text placement
    // sees active_external_blocks() == 0 and no ExternalPrediction, while the outer
    // placement retains its full 4-block prediction and self-heals cleanly.
    let yaml = format!(
        r#"
apiVersion: smg.policy/v1
generation: 1
profiles:
  warm:
    filter: [healthy]
    score:
      - prefix-affinity: {{ weight: 1.0 }}
    pick: best
  cold:
    filter: [healthy]
    pick: random
bindings:
  - match: {{ model: "{MODEL}", uncached_tokens: {{ max: 32 }} }}
    plan: single
    profile: warm
  - match: {{ model: "{MODEL}" }}
    plan: single
    profile: cold
"#
    );
    let cache = Arc::new(MockExternalCache::new(true, 4));
    let caches: Arc<dyn ExternalPrefixCaches> = Arc::new(MockExternalCaches {
        model: MODEL.to_owned(),
        cache: Arc::clone(&cache) as Arc<dyn ExternalPrefixCache>,
        block_size: Some(BLOCK),
    });
    let registry = Arc::new(Registry::new());
    let members: Arc<dyn Members> = Arc::clone(&registry) as Arc<dyn Members>;
    let indexes: Arc<dyn CacheIndexes> = Arc::new(StringTreeIndexes {
        tree: Arc::new(StringTree::new()),
    });
    let (engine, _task) = InProcess::start(
        parse_spec(&yaml),
        WorkerData::of(members, None, Some(indexes)).with_external_caches(caches),
    );
    let worker = ready_typed_worker("http://nested-place-w0:8000", WorkerType::Regular);
    registry.register(Arc::clone(&worker));
    let published = PublishedList::new(vec![worker].into());

    let tokens: Vec<u32> = (400..464).collect();
    let expected_hashes = PromptHashes::hash_token_blocks(&tokens, BLOCK, HashSeeds::PLAIN.event);

    let nested_ran = AtomicBool::new(false);
    let nested_reads_cached = AtomicBool::new(true);
    let nested_profile_was_cold = AtomicBool::new(false);

    let admits = |_: &dyn Worker| {
        if !nested_ran.swap(true, Ordering::AcqRel) {
            let mut inner_req = PlaceRequest::of(MODEL, WorkerLists::Single(published.lent()));
            inner_req.prompt.text = Some(text_prompt);
            let inner_placement = engine.place(&inner_req).expect("nested text placed");
            nested_profile_was_cold.store(inner_placement.profile == "cold", Ordering::Release);
            let inner_placed = single_placed(inner_placement);
            let inner_guard = inner_placed.guard(None);
            nested_reads_cached.store(RequestEnd::reads_cached_of(&inner_guard), Ordering::Release);
            drop(inner_guard);
        }
        true
    };

    let mut outer_req = PlaceRequest::of(MODEL, WorkerLists::Single(published.lent()));
    outer_req.prompt.tokens = Some(&tokens);
    outer_req.admits = Some(&admits);

    let outer_placement = engine.place(&outer_req).expect("outer token placed");
    assert!(nested_ran.load(Ordering::Acquire));
    assert!(nested_profile_was_cold.load(Ordering::Acquire));
    assert!(
        !nested_reads_cached.load(Ordering::Acquire),
        "nested text placement must not inherit outer ExternalPrediction"
    );
    assert_eq!(outer_placement.profile, "warm");

    let outer_placed = single_placed(outer_placement);
    let outer_guard = outer_placed.guard(None);
    assert!(RequestEnd::reads_cached_of(&outer_guard));
    let outer_end = RequestEnd::of(&outer_guard);
    outer_end.note_cached_tokens(0);
    outer_end.report(200, || true);
    drop(outer_end);
    drop(outer_guard);
    assert_eq!(cache.take_invalidations(), vec![(expected_hashes, 0)]);

    // Part 3: Public `overlap::decide` called inside an active `ExternalHitScope`
    // must neither inherit `ACTIVE_EXTERNAL` nor overwrite the outer hit.
    let other_cache = Arc::new(MockExternalCache::new(true, 4));
    let other_affinity = Affinity::default();
    other_affinity.set_external_cache(Arc::clone(&other_cache) as Arc<dyn ExternalPrefixCache>);
    let other_pool = PoolAffinity::default();
    let other_hashes = [901u64, 902, 903, 904];
    let outer_hashes = [101u64, 102];
    let outer_facts = RequestFacts {
        model: MODEL,
        block_hashes: &outer_hashes,
        block_size: BLOCK,
        prompt_tokens: 32,
        hash_kind: HashKind::Token,
        ..RequestFacts::default()
    };
    let _scope = ExternalHitScope::enter();
    note_external_hit(
        Arc::clone(&cache) as Arc<dyn ExternalPrefixCache>,
        &outer_facts,
        BLOCK,
        2,
    );
    let mut nested_token_facts = RequestFacts {
        model: MODEL,
        block_hashes: &other_hashes,
        block_size: BLOCK,
        prompt_tokens: 64,
        hash_kind: HashKind::Token,
        ..RequestFacts::default()
    };
    let nested_public = decide(
        &other_affinity,
        &other_pool,
        &spec,
        &workers,
        &ids,
        &mut nested_token_facts,
        None,
        |_| None,
        || None,
        |_| true,
        |_| picked(0, WorkerId(0)),
    );
    assert_eq!(
        nested_public.pick().expect("nested public pick").overlap(),
        holds(4, 4, OverlapSource::Index)
    );
    let preserved = take_external_hit().expect("outer hit untouched by public overlap::decide");
    assert_eq!(preserved.blocks, 2);
    assert_eq!(&*preserved.block_hashes, &outer_hashes);
}

#[test]
fn place_overriding_captures_external_prediction_and_invalidates_on_miss() {
    let yaml = format!(
        r#"
apiVersion: smg.policy/v1
generation: 1
profiles:
  warm:
    filter: [healthy]
    pick: passthrough
  alt:
    filter: [healthy]
    pick: random
  cold:
    filter: [healthy]
    pick: random
bindings:
  - match: {{ model: "{MODEL}", uncached_tokens: {{ max: 32 }} }}
    plan: single
    profile: warm
    override: allowed
  - match: {{ model: "{MODEL}" }}
    plan: single
    profile: cold
"#
    );
    let document: PolicySpec = serde_yaml::from_str(&yaml).expect("valid yaml");
    let stages = crate::stages::StageRegistry::builtin()
        .asking_by_placing_calls()
        .naming_profiles();
    let spec = AppliedSpec::validate_in(&document, &stages, &[]).expect("valid spec");

    let cache = Arc::new(MockExternalCache::new(true, 4));
    let caches: Arc<dyn ExternalPrefixCaches> = Arc::new(MockExternalCaches {
        model: MODEL.to_owned(),
        cache: Arc::clone(&cache) as Arc<dyn ExternalPrefixCache>,
        block_size: Some(BLOCK),
    });
    let registry = Arc::new(Registry::new());
    let members: Arc<dyn Members> = Arc::clone(&registry) as Arc<dyn Members>;
    let (engine, _task) = InProcess::start(
        spec,
        WorkerData::of(members, None, None).with_external_caches(caches),
    );
    let worker = ready_typed_worker("http://override-w0:8000", WorkerType::Regular);
    registry.register(Arc::clone(&worker));
    let published = PublishedList::new(vec![worker].into());

    let tokens: Vec<u32> = (500..564).collect();
    let expected_hashes = PromptHashes::hash_token_blocks(&tokens, BLOCK, HashSeeds::PLAIN.event);
    let mut req = PlaceRequest::of(MODEL, WorkerLists::Single(published.lent()));
    req.prompt.tokens = Some(&tokens);

    let placement = engine
        .place_overriding(&req, b"alt")
        .expect("override placed");
    assert_eq!(placement.profile, "alt");
    let placed = single_placed(placement);
    let guard = placed.guard(None);
    assert!(
        RequestEnd::reads_cached_of(&guard),
        "place_overriding must attach ExternalPrediction from uncached_tokens binding lookup"
    );
    let end = RequestEnd::of(&guard);
    end.note_cached_tokens(0);
    end.report(200, || true);
    drop(end);
    drop(guard);
    assert_eq!(cache.take_invalidations(), vec![(expected_hashes, 0)]);
}

#[test]
fn cache_indexes_block_size_takes_precedence_for_registered_worker() {
    struct PerModelSizes;

    impl CacheIndexes for PerModelSizes {
        fn index(&self, _model: &str) -> Option<Arc<dyn CacheIndex>> {
            None
        }

        fn block_size(&self, model: &str) -> Option<u32> {
            Some(if model == MODEL { 4 } else { 8 })
        }
    }

    struct ExternalSizes;

    impl ExternalPrefixCaches for ExternalSizes {
        fn cache(&self, _model: &str) -> Option<Arc<dyn ExternalPrefixCache>> {
            None
        }

        fn block_size(&self, _model: &str) -> Option<u32> {
            Some(32)
        }
    }

    let affinity = Affinity::default();
    affinity.set_indexes(Arc::new(PerModelSizes));
    affinity.set_external_caches(Arc::new(ExternalSizes));

    let worker = ready_typed_worker("http://precedence-w0:8000", WorkerType::Regular);
    // Registered worker model_id() is MODEL ("model-a"): CacheIndexes::block_size(MODEL) == 4
    // must win even when requesting an un-aliased name ("another-id") and external provider
    // returns 32.
    assert_eq!(
        affinity.block_size_for(Some(&worker), "another-id"),
        Some(4)
    );
    assert_eq!(affinity.block_size_for(Some(&worker), MODEL), Some(4));
}

#[test]
fn place_to_public_overlap_decide_to_nested_place_preserves_outer_prediction() {
    let yaml = format!(
        r#"
apiVersion: smg.policy/v1
generation: 1
profiles:
  warm:
    filter: [healthy]
    pick: passthrough
  cold:
    filter: [healthy]
    pick: random
bindings:
  - match: {{ model: "{MODEL}", uncached_tokens: {{ max: 32 }} }}
    plan: single
    profile: warm
  - match: {{ model: "{MODEL}" }}
    plan: single
    profile: cold
"#
    );
    let cache = Arc::new(MockExternalCache::new(true, 4));
    let caches: Arc<dyn ExternalPrefixCaches> = Arc::new(MockExternalCaches {
        model: MODEL.to_owned(),
        cache: Arc::clone(&cache) as Arc<dyn ExternalPrefixCache>,
        block_size: Some(BLOCK),
    });
    let registry = Arc::new(Registry::new());
    let members: Arc<dyn Members> = Arc::clone(&registry) as Arc<dyn Members>;
    let (engine, _task) = InProcess::start(
        parse_spec(&yaml),
        WorkerData::of(members, None, None).with_external_caches(caches),
    );
    let worker = ready_typed_worker("http://nest-chain-w0:8000", WorkerType::Regular);
    registry.register(Arc::clone(&worker));
    let published = PublishedList::new(vec![Arc::clone(&worker)].into());

    let outer_tokens: Vec<u32> = (600..664).collect();
    let expected_outer_hashes =
        PromptHashes::hash_token_blocks(&outer_tokens, BLOCK, HashSeeds::PLAIN.event);
    let inner_text = "completely uncached inner text prompt inside public overlap::decide that exceeds thirty two estimated tokens so it routes cold without stealing the outer placement hit";

    let dec_affinity = Affinity::default();
    let dec_pool = PoolAffinity::default();
    let dec_spec = preset("cache_aware");
    let dec_workers = vec![Arc::clone(&worker)];
    let dec_ids = [WorkerId(0)];

    let chain_ran = AtomicBool::new(false);
    let inner_stole_prediction = AtomicBool::new(true);

    // Sequence: place(A) -> public overlap::decide -> nested place(B)
    let admits = |_: &dyn Worker| {
        if !chain_ran.swap(true, Ordering::AcqRel) {
            let mut dec_facts = RequestFacts {
                model: MODEL,
                hash_kind: HashKind::Text,
                prompt_tokens: 64,
                ..RequestFacts::default()
            };
            let _ = decide(
                &dec_affinity,
                &dec_pool,
                &dec_spec,
                &dec_workers,
                &dec_ids,
                &mut dec_facts,
                None,
                |_| None,
                || None,
                |_| true,
                |_| {
                    let mut inner_req =
                        PlaceRequest::of(MODEL, WorkerLists::Single(published.lent()));
                    inner_req.prompt.text = Some(inner_text);
                    let inner_placement = engine.place(&inner_req).expect("inner placed");
                    assert_eq!(inner_placement.profile, "cold");
                    let inner_placed = single_placed(inner_placement);
                    let inner_guard = inner_placed.guard(None);
                    inner_stole_prediction
                        .store(RequestEnd::reads_cached_of(&inner_guard), Ordering::Release);
                    drop(inner_guard);
                    picked(0, WorkerId(0))
                },
            );
        }
        true
    };

    let mut outer_req = PlaceRequest::of(MODEL, WorkerLists::Single(published.lent()));
    outer_req.prompt.tokens = Some(&outer_tokens);
    outer_req.admits = Some(&admits);

    let outer_placement = engine.place(&outer_req).expect("outer placed");
    assert!(chain_ran.load(Ordering::Acquire));
    assert!(
        !inner_stole_prediction.load(Ordering::Acquire),
        "inner placement inside suspended public overlap::decide must not steal outer hit"
    );
    assert_eq!(outer_placement.profile, "warm");

    // Outer placement kept its prediction and invalidates cleanly on miss.
    let outer_placed = single_placed(outer_placement);
    let outer_guard = outer_placed.guard(None);
    assert!(RequestEnd::reads_cached_of(&outer_guard));
    let outer_end = RequestEnd::of(&outer_guard);
    outer_end.note_cached_tokens(0);
    outer_end.report(200, || true);
    drop(outer_end);
    drop(outer_guard);
    assert_eq!(cache.take_invalidations(), vec![(expected_outer_hashes, 0)]);
}

#[test]
fn sub_block_prompt_skips_external_lookup_and_single_decode_alias_clears_owes_events() {
    let yaml = format!(
        r#"
apiVersion: smg.policy/v1
generation: 1
profiles:
  warm:
    filter: [healthy]
    pick: passthrough
  cold:
    filter: [healthy]
    pick: random
bindings:
  - match: {{ model: "{MODEL}", uncached_tokens: {{ max: 32 }} }}
    plan: single
    profile: warm
  - match: {{ model: "{MODEL}" }}
    plan: single
    profile: cold
"#
    );
    let cache = Arc::new(MockExternalCache::new(true, 4));
    let caches: Arc<dyn ExternalPrefixCaches> = Arc::new(MockExternalCaches {
        model: MODEL.to_owned(),
        cache: Arc::clone(&cache) as Arc<dyn ExternalPrefixCache>,
        block_size: Some(BLOCK),
    });
    let registry = Arc::new(Registry::new());
    let members: Arc<dyn Members> = Arc::clone(&registry) as Arc<dyn Members>;
    let (engine, _task) = InProcess::start(
        parse_spec(&yaml),
        WorkerData::of(members, None, None).with_external_caches(caches),
    );
    let worker = ready_typed_worker("http://short-w0:8000", WorkerType::Regular);
    registry.register(Arc::clone(&worker));
    let published = PublishedList::new(vec![worker].into());

    // 1. Sub-block prompt (10 tokens < block_size 16) must NOT call external prefix_blocks.
    let short_tokens: Vec<u32> = (1..=10).collect();
    let mut short_req = PlaceRequest::of(MODEL, WorkerLists::Single(published.lent()));
    short_req.prompt.tokens = Some(&short_tokens);
    let short_placement = engine.place(&short_req).expect("short placed");
    assert_eq!(
        cache.prefix_calls.load(Ordering::Acquire),
        0,
        "sub-block prompt must skip external prefix_blocks lookup"
    );
    assert!(!short_placement.owes_external());

    // 2. Full-block prompt completed via `Side::Decode` alias on a single placement
    //    must complete the external prediction and clear `owes_events()`.
    let full_tokens: Vec<u32> = (700..764).collect();
    let expected_hashes =
        PromptHashes::hash_token_blocks(&full_tokens, BLOCK, HashSeeds::PLAIN.event);
    let mut full_req = PlaceRequest::of(MODEL, WorkerLists::Single(published.lent()));
    full_req.prompt.tokens = Some(&full_tokens);
    let mut placement = engine.place(&full_req).expect("full placed");
    assert!(placement.owes_events());
    assert!(placement.owes_external());
    placement.note_external_cached(0);
    placement.ended(
        Side::Decode,
        crate::tracking::Outcome::reported(200, crate::tracking::TransportClass::Ok),
    );
    assert!(
        !placement.owes_events(),
        "completing a single placement via Side::Decode alias must clear owes_events()"
    );
    assert_eq!(cache.take_invalidations(), vec![(expected_hashes, 0)]);
}

#[test]
fn cache_indexes_secondary_model_external_block_size_is_used_when_registered_has_none() {
    const PRIMARY: &str = "primary-a";
    const SECONDARY: &str = "secondary-b";
    const CUSTOM_BLOCK: u32 = 32;

    const PRIMARY_BLOCK: u32 = 16;

    struct MultiModelExternalOnlyIndexes {
        primary_cache: Arc<dyn ExternalPrefixCache>,
        secondary_cache: Arc<dyn ExternalPrefixCache>,
    }

    impl CacheIndexes for MultiModelExternalOnlyIndexes {
        fn index(&self, _model: &str) -> Option<Arc<dyn CacheIndex>> {
            None
        }

        fn block_size(&self, model: &str) -> Option<u32> {
            match model {
                PRIMARY => Some(PRIMARY_BLOCK),
                SECONDARY => Some(CUSTOM_BLOCK),
                _ => None,
            }
        }

        fn external_cache(&self, model: &str) -> Option<Arc<dyn ExternalPrefixCache>> {
            match model {
                PRIMARY => Some(Arc::clone(&self.primary_cache)),
                SECONDARY => Some(Arc::clone(&self.secondary_cache)),
                _ => None,
            }
        }
    }

    let yaml = format!(
        r#"
apiVersion: smg.policy/v1
generation: 1
profiles:
  warm:
    filter: [healthy]
    pick: passthrough
  cold:
    filter: [healthy]
    pick: random
bindings:
  - match: {{ model: "{SECONDARY}", uncached_tokens: {{ max: 32 }} }}
    plan: single
    profile: warm
  - match: {{ model: "{SECONDARY}" }}
    plan: single
    profile: cold
"#
    );
    let primary_cache = Arc::new(MockExternalCache::new(true, 1));
    let cache = Arc::new(MockExternalCache::new(true, 2));
    let indexes: Arc<dyn CacheIndexes> = Arc::new(MultiModelExternalOnlyIndexes {
        primary_cache: Arc::clone(&primary_cache) as Arc<dyn ExternalPrefixCache>,
        secondary_cache: Arc::clone(&cache) as Arc<dyn ExternalPrefixCache>,
    });
    let registry = Arc::new(Registry::new());
    let members: Arc<dyn Members> = Arc::clone(&registry) as Arc<dyn Members>;
    let (engine, _task) = InProcess::start(
        parse_spec(&yaml),
        WorkerData::of(members, None, Some(indexes)),
    );
    let health = HealthCheckConfig {
        disable_health_check: true,
        ..HealthCheckConfig::default()
    };
    let worker = <BasicWorkerBuilder>::new("http://sec-idx-w0:8000")
        .models(vec![ModelCard::new(PRIMARY), ModelCard::new(SECONDARY)])
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Http)
        .health_config(health)
        .build();
    worker.set_status(WorkerStatus::Ready);
    let worker: Arc<dyn Worker> = Arc::new(worker);
    assert_eq!(worker.model_id(), PRIMARY);
    registry.register(Arc::clone(&worker));
    let published = PublishedList::new(vec![worker].into());

    // 64 tokens at SECONDARY's custom block_size=32 -> 2 hashes.
    let tokens: Vec<u32> = (800..864).collect();
    let expected_hashes =
        PromptHashes::hash_token_blocks(&tokens, CUSTOM_BLOCK, HashSeeds::PLAIN.event);
    assert_eq!(expected_hashes.len(), 2);

    let mut req = PlaceRequest::of(SECONDARY, WorkerLists::Single(published.lent()));
    req.prompt.tokens = Some(&tokens);
    let placement = engine.place(&req).expect("placed");
    assert_eq!(placement.profile, "warm");

    let placed = single_placed(placement);
    let guard = placed.guard(None);
    assert!(RequestEnd::reads_cached_of(&guard));
    let end = RequestEnd::of(&guard);
    end.note_cached_tokens(0);
    end.report(200, || true);
    drop(end);
    drop(guard);
    assert_eq!(cache.take_invalidations(), vec![(expected_hashes, 0)]);
}

#[test]
fn nested_in_process_decide_at_inside_admits_does_not_overwrite_outer_external_hit() {
    use crate::engine::{in_process::LendsLists, Decision, Request, RequestMaker, Target};

    struct NestedMaker<'a> {
        list: crate::engine::LentList<'a>,
        hashes: &'a [u64],
    }

    impl RequestMaker for NestedMaker<'_> {
        fn model(&self) -> &str {
            MODEL
        }

        fn make<'w>(&'w self, _spec: &'w AppliedSpec) -> Request<'w> {
            Request {
                id: b"nested-decide-at",
                facts: RequestFacts {
                    model: MODEL,
                    block_hashes: self.hashes,
                    block_size: BLOCK,
                    prompt_tokens: 64,
                    held_blocks: 4,
                    hash_kind: HashKind::Token,
                    ..RequestFacts::default()
                },
                constraints: Constraints::default(),
            }
        }

        fn sends_to(&self, _target: &Target) -> bool {
            true
        }
    }

    impl LendsLists for NestedMaker<'_> {
        fn workers(&self) -> WorkerLists<'_> {
            WorkerLists::Single(self.list)
        }
    }

    let yaml = format!(
        r#"
apiVersion: smg.policy/v1
generation: 1
profiles:
  warm:
    filter: [healthy]
    score:
      - prefix-affinity: {{ weight: 1.0 }}
    pick: best
  cold:
    filter: [healthy]
    pick: random
bindings:
  - match: {{ model: "{MODEL}", uncached_tokens: {{ max: 32 }} }}
    plan: single
    profile: warm
  - match: {{ model: "{MODEL}" }}
    plan: single
    profile: cold
"#
    );
    // Outer prompt matches 2 blocks, inner `decide_at` matches 4 blocks (mock depth switches).
    let outer_cache = Arc::new(MockExternalCache::new(true, 2));
    let caches: Arc<dyn ExternalPrefixCaches> = Arc::new(MockExternalCaches {
        model: MODEL.to_owned(),
        cache: Arc::clone(&outer_cache) as Arc<dyn ExternalPrefixCache>,
        block_size: Some(BLOCK),
    });
    let registry = Arc::new(Registry::new());
    let members: Arc<dyn Members> = Arc::clone(&registry) as Arc<dyn Members>;
    let (engine, _task) = InProcess::start(
        parse_spec(&yaml),
        WorkerData::of(members, None, None).with_external_caches(caches),
    );
    let worker = ready_typed_worker("http://decide-at-w0:8000", WorkerType::Regular);
    registry.register(Arc::clone(&worker));
    let published = PublishedList::new(vec![worker].into());

    let outer_tokens: Vec<u32> = (900..932).collect();
    let expected_outer_hashes =
        PromptHashes::hash_token_blocks(&outer_tokens, BLOCK, HashSeeds::PLAIN.event);
    let inner_hashes = [0xAAAA_0001u64, 0xAAAA_0002, 0xAAAA_0003, 0xAAAA_0004];

    let nested_ran = AtomicBool::new(false);
    let admits = |_: &dyn Worker| {
        if !nested_ran.swap(true, Ordering::AcqRel) {
            outer_cache.depth.store(4, Ordering::Release);
            let maker = NestedMaker {
                list: published.lent(),
                hashes: &inner_hashes,
            };
            let decided = engine
                .decide_at(&maker, Instant::now)
                .expect("nested decide_at");
            let (out, _) = decided
                .whole()
                .expect("nested decide_at returns Whole under prefix-affinity");
            let Decision::Pick(pick) = out.decision else {
                panic!("expected nested pick");
            };
            assert_eq!(
                pick.overlap(),
                holds(4, 4, OverlapSource::Index),
                "nested decide_at must still read its own 4/4 external overlap"
            );
            outer_cache.depth.store(2, Ordering::Release);
        }
        true
    };

    let mut outer_req = PlaceRequest::of(MODEL, WorkerLists::Single(published.lent()));
    outer_req.prompt.tokens = Some(&outer_tokens);
    outer_req.admits = Some(&admits);

    let outer_placement = engine.place(&outer_req).expect("outer placed");
    assert!(nested_ran.load(Ordering::Acquire));
    assert_eq!(outer_placement.profile, "warm");

    // Outer placement must still hold `expected_outer_hashes`, NOT `inner_hashes`!
    let outer_placed = single_placed(outer_placement);
    let outer_guard = outer_placed.guard(None);
    assert!(RequestEnd::reads_cached_of(&outer_guard));
    let outer_end = RequestEnd::of(&outer_guard);
    outer_end.note_cached_tokens(0);
    outer_end.report(200, || true);
    drop(outer_end);
    drop(outer_guard);
    assert_eq!(
        outer_cache.take_invalidations(),
        vec![(expected_outer_hashes, 0)]
    );
}

#[test]
fn admitted_alternate_target_credits_shared_external_overlap_without_transferring_local() {
    // 4096-token prompt (256 blocks of 16 tokens), default uncached floor = 1024:
    // - Rejected w0 has 256/256 local blocks (would charge floor 1024.0)
    // - Shared external cache has 128/256 blocks (2048 cached -> charges 2048.0)
    // - Cold external cache has 0/256 blocks (charges full 4096.0)
    // When `admits` rejects w0 and accepts alternate w1, both leased (`DecisionGuard` ->
    // `Pick::share_at`) and unleased (`SendOwed` -> `overlap.share()`) paths must credit
    // the shared external 128/256 overlap (2048.0) when warm and 0/0 (4096.0) when cold.
    struct LocalW0Index;

    impl CacheIndex for LocalW0Index {
        fn worker_number(&self, address: &str) -> Option<u32> {
            (address == "http://alt-w0:8000").then_some(0)
        }

        fn holds_a_block(&self) -> bool {
            true
        }

        fn worker_blocks(&self, number: u32) -> usize {
            if number == 0 {
                256
            } else {
                0
            }
        }

        fn deepest_into(
            &self,
            _hashes: &[u64],
            _block_size: u32,
            within: &[u64],
            cap: usize,
            _below: &mut dyn FnMut(u32) -> u32,
            out: &mut Vec<(u32, u32)>,
        ) {
            out.clear();
            if cap > 0 && within.first().is_some_and(|w| w & 1 != 0) {
                out.push((0, 256));
            }
        }
    }

    struct LocalIndexes;

    impl CacheIndexes for LocalIndexes {
        fn index(&self, _model: &str) -> Option<Arc<dyn CacheIndex>> {
            Some(Arc::new(LocalW0Index))
        }

        fn block_size(&self, _model: &str) -> Option<u32> {
            Some(BLOCK)
        }
    }

    let leased_yaml = format!(
        r#"
apiVersion: smg.policy/v1
generation: 1
admissions:
  batch:
    enabled: true
    load_limits:
      - used:
          "sent.uncached_tokens": 1
        capacity: 65536
    queue_timeout_ms: 1000
    queue_size: 8
    retry_after_s: {{ min: 1, max: 2 }}
profiles:
  aff:
    filter: [healthy]
    score:
      - prefix-affinity: {{ weight: 1.0 }}
    pick: best
bindings:
  - match: {{ model: "{MODEL}" }}
    plan: single
    profile: aff
    admission: batch
"#
    );
    let unleased_yaml = format!(
        r#"
apiVersion: smg.policy/v1
generation: 1
profiles:
  aff:
    filter: [healthy]
    score:
      - prefix-affinity: {{ weight: 1.0, spill: {{ uncached_credit: true }} }}
      - least-load: {{ weight: 0.1, mean_prefill_tokens: 1024 }}
    pick: best
bindings:
  - match: {{ model: "{MODEL}" }}
    plan: single
    profile: aff
"#
    );
    use crate::{
        document::spec::PolicySpec,
        engine::{records::worker_id, view::Candidate},
        stages::registry::StageRegistry,
        tracking::{Outcome, Side, TransportClass},
    };
    let catalog = StageRegistry::builtin().stating_priorities();
    let leased_doc: PolicySpec = serde_yaml::from_str(&leased_yaml).expect("valid leased yaml");
    let leased_spec = AppliedSpec::validate_in(&leased_doc, &catalog, &[]).expect("valid leased");
    let unleased_doc: PolicySpec =
        serde_yaml::from_str(&unleased_yaml).expect("valid unleased yaml");
    let unleased_spec =
        AppliedSpec::validate_in(&unleased_doc, &catalog, &[]).expect("valid unleased");

    let cache = Arc::new(MockExternalCache::new(true, 128));
    let registry = Arc::new(Registry::new());
    let members: Arc<dyn Members> = Arc::clone(&registry) as Arc<dyn Members>;
    let (engine, _task) = InProcess::start(
        leased_spec,
        WorkerData::of(Arc::clone(&members), None, Some(Arc::new(LocalIndexes)))
            .with_external_cache(Arc::clone(&cache) as Arc<dyn ExternalPrefixCache>),
    );
    let (unleased_engine, _unleased_task) = InProcess::start(
        unleased_spec,
        WorkerData::of(members, None, Some(Arc::new(LocalIndexes)))
            .with_external_cache(Arc::clone(&cache) as Arc<dyn ExternalPrefixCache>),
    );
    assert!(
        unleased_engine.loaded().document.owes_sends_alone,
        "unleased engine must use SendOwed path"
    );
    let w0 = ready_typed_worker("http://alt-w0:8000", WorkerType::Regular);
    let w1 = ready_typed_worker("http://alt-w1:8000", WorkerType::Regular);
    let w1_cand = Candidate {
        id: worker_id(w1.as_ref()),
        ..Candidate::default()
    };
    registry.register(Arc::clone(&w0));
    registry.register(Arc::clone(&w1));
    let published = PublishedList::new(vec![w0, w1].into());

    let used_uncached = |engine: &InProcess| -> f64 {
        let mut used = 0.0;
        engine.admission_load_limits(|limit| {
            used = limit.used;
        });
        used
    };
    let credited_tokens_on_w1 = |engine: &InProcess| -> u64 {
        let loaded = engine.loaded();
        loaded.spec().engine().sent_credits[0]
            .read(&RequestFacts::default(), &w1_cand)
            .tokens
    };

    let tokens: Vec<u32> = (1_000..5_096).collect();
    assert_eq!(tokens.len(), 4_096);
    let reject_w0 = |w: &dyn Worker| w.url() != "http://alt-w0:8000";

    // 1. Leased alternate (`MODEL` bound to `admissions.batch`, issuing a lease):
    //    warm external cache (128/256 = 2048 cached of 4096 -> 2048 uncached), NOT w0's local
    //    256/256 (1024 floor) and NOT full 4096.
    let mut leased_req = PlaceRequest::of(MODEL, WorkerLists::Single(published.lent()));
    leased_req.priority = -100;
    leased_req.prompt.tokens = Some(&tokens);
    leased_req.admits = Some(&reject_w0);

    let mut leased = engine.place(&leased_req).expect("leased alternate w1");
    assert!(leased.leased(), "admitted binding must carry a lease");
    assert_eq!(leased.worker.url(), "http://alt-w1:8000");
    assert_eq!(
        leased.overlap,
        holds(128, 256, OverlapSource::Index),
        "leased alternate must receive shared external 128/256 overlap, not rejected w0's local 256/256"
    );
    let before = used_uncached(engine);
    leased.sent(Side::Single);
    assert_eq!(
        used_uncached(engine) - before,
        2_048.0,
        "leased alternate dispatch must charge 4096 - 2048 = 2048 uncached tokens"
    );
    leased.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));

    // 2. Unleased alternate (`owes_sends_alone` -> `SendOwed`):
    //    warm external cache still credits 128/256 (2048 uncached tokens on `sent_credits`).
    let mut unleased_req = PlaceRequest::of(MODEL, WorkerLists::Single(published.lent()));
    unleased_req.prompt.tokens = Some(&tokens);
    unleased_req.admits = Some(&reject_w0);

    let mut unleased = unleased_engine
        .place(&unleased_req)
        .expect("unleased alternate w1");
    assert!(!unleased.leased(), "owes_sends_alone must be unleased");
    assert!(unleased.owes_events(), "unleased SendOwed must owe send");
    assert_eq!(unleased.worker.url(), "http://alt-w1:8000");
    assert_eq!(unleased.overlap, holds(128, 256, OverlapSource::Index));
    let before_sent = credited_tokens_on_w1(unleased_engine);
    unleased.sent(Side::Single);
    assert_eq!(
        credited_tokens_on_w1(unleased_engine) - before_sent,
        2_048,
        "unleased alternate dispatch must charge 4096 - 2048 = 2048 uncached tokens"
    );
    unleased.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));

    // 3. Cold external cache (`holds_a_block() == false`): rejecting w0 must NOT transfer
    //    w0's local 256/256 overlap to w1 on either leased or unleased paths (all 4096 charged).
    cache.holds.store(false, Ordering::Release);

    let mut leased_cold = engine.place(&leased_req).expect("leased alternate w1 cold");
    assert!(leased_cold.leased());
    assert_eq!(leased_cold.worker.url(), "http://alt-w1:8000");
    assert_eq!(leased_cold.overlap, Overlap::NONE);
    let before = used_uncached(engine);
    leased_cold.sent(Side::Single);
    assert_eq!(
        used_uncached(engine) - before,
        4_096.0,
        "leased cold alternate must charge full 4096 tokens"
    );
    leased_cold.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));

    let mut unleased_cold = unleased_engine
        .place(&unleased_req)
        .expect("unleased alternate w1 cold");
    assert!(!unleased_cold.leased());
    assert_eq!(unleased_cold.worker.url(), "http://alt-w1:8000");
    assert_eq!(unleased_cold.overlap, Overlap::NONE);
    let before_sent = credited_tokens_on_w1(unleased_engine);
    unleased_cold.sent(Side::Single);
    assert_eq!(
        credited_tokens_on_w1(unleased_engine) - before_sent,
        4_096,
        "unleased cold alternate must charge full 4096 tokens"
    );
    unleased_cold.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));
}

#[test]
fn canonical_external_cache_with_default_block_size_does_not_fall_through_to_alias_size() {
    const CANONICAL: &str = "canon-model";
    const ALIAS: &str = "alias-model";

    struct AliasOverrideCaches {
        canon_cache: Arc<dyn ExternalPrefixCache>,
        alias_cache: Arc<dyn ExternalPrefixCache>,
    }

    impl ExternalPrefixCaches for AliasOverrideCaches {
        fn cache(&self, model: &str) -> Option<Arc<dyn ExternalPrefixCache>> {
            match model {
                CANONICAL => Some(Arc::clone(&self.canon_cache)),
                ALIAS => Some(Arc::clone(&self.alias_cache)),
                _ => None,
            }
        }

        fn block_size(&self, model: &str) -> Option<u32> {
            match model {
                CANONICAL => None,
                ALIAS => Some(32),
                _ => None,
            }
        }
    }

    let affinity = Affinity::default();
    affinity.set_external_caches(Arc::new(AliasOverrideCaches {
        canon_cache: Arc::new(MockExternalCache::new(true, 2)),
        alias_cache: Arc::new(MockExternalCache::new(true, 2)),
    }));
    let health = HealthCheckConfig {
        disable_health_check: true,
        ..HealthCheckConfig::default()
    };
    let card = ModelCard::new(CANONICAL).with_alias(ALIAS);
    let worker = <BasicWorkerBuilder>::new("http://alias-def-w0:8000")
        .model(card)
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Http)
        .health_config(health)
        .build();
    worker.set_status(WorkerStatus::Ready);
    let worker: Arc<dyn Worker> = Arc::new(worker);

    // `Table::read` selects CANONICAL's external cache (whose block_size is None -> document
    // default), so `block_size_for` must return None instead of falling through to ALIAS's 32.
    assert_eq!(affinity.block_size_for(Some(&worker), ALIAS), None);
}

#[test]
fn nested_plain_engine_alternate_target_inside_admits_does_not_leak_outer_external_overlap() {
    let yaml = format!(
        r#"
apiVersion: smg.policy/v1
generation: 1
profiles:
  aff:
    filter: [healthy]
    score:
      - prefix-affinity: {{ weight: 1.0 }}
    pick: best
bindings:
  - match: {{ model: "{MODEL}" }}
    plan: single
    profile: aff
"#
    );
    let outer_cache = Arc::new(MockExternalCache::new(true, 3));
    let reg_a = Arc::new(Registry::new());
    let (engine_a, _task_a) = InProcess::start(
        parse_spec(&yaml),
        WorkerData::of(Arc::clone(&reg_a) as Arc<dyn Members>, None, None)
            .with_external_cache(Arc::clone(&outer_cache) as Arc<dyn ExternalPrefixCache>),
    );
    let a0 = ready_typed_worker("http://outer-a0:8000", WorkerType::Regular);
    reg_a.register(Arc::clone(&a0));
    let pub_a = PublishedList::new(vec![a0].into());

    // Engine B has NO indexes and NO external caches (`may_have_external() == false`).
    // `pick: passthrough` deterministically makes b0 target 0 (with `pick.overlap().of == 4 > 0`)
    // and b1 alternate target 1 when `reject_b0` rejects b0.
    let inner_yaml = format!(
        r#"
apiVersion: smg.policy/v1
generation: 1
profiles:
  aff:
    filter: [healthy]
    score:
      - prefix-affinity: {{ weight: 1.0 }}
    pick: passthrough
bindings:
  - match: {{ model: "{MODEL}" }}
    plan: single
    profile: aff
"#
    );
    let reg_b = Arc::new(Registry::new());
    let (engine_b, _task_b) = InProcess::start(
        parse_spec(&inner_yaml),
        WorkerData::of(Arc::clone(&reg_b) as Arc<dyn Members>, None, None),
    );
    assert!(!engine_b.affinity().may_have_external());
    let b0 = ready_typed_worker("http://inner-b0:8000", WorkerType::Regular);
    let b1 = ready_typed_worker("http://inner-b1:8000", WorkerType::Regular);
    reg_b.register(Arc::clone(&b0));
    reg_b.register(Arc::clone(&b1));
    let pub_b = PublishedList::new(vec![b0, b1].into());

    let tokens: Vec<u32> = (2_000..2_064).collect();

    // Place on Engine A (external 3/4 hit). Inside Engine A's `admits`, place on Engine B
    // rejecting b0 so Engine B takes alternate b1. Engine B must get Overlap::NONE, NOT A's 3/4!
    let inner_overlap = Mutex::new(None);
    let reject_b0 = |w: &dyn Worker| w.url() != "http://inner-b0:8000";
    let outer_admits = |_: &dyn Worker| {
        let mut inner_req = PlaceRequest::of(MODEL, WorkerLists::Single(pub_b.lent()));
        inner_req.prompt.tokens = Some(&tokens);
        inner_req.admits = Some(&reject_b0);
        let inner_placed = engine_b.place(&inner_req).expect("inner alternate b1");
        assert_eq!(inner_placed.worker.url(), "http://inner-b1:8000");
        *inner_overlap.lock() = Some(inner_placed.overlap);
        true
    };

    let mut outer_req = PlaceRequest::of(MODEL, WorkerLists::Single(pub_a.lent()));
    outer_req.prompt.tokens = Some(&tokens);
    outer_req.admits = Some(&outer_admits);
    let outer_placed = engine_a.place(&outer_req).expect("outer a0");
    assert_eq!(outer_placed.overlap, holds(3, 4, OverlapSource::Index));
    assert_eq!(
        *inner_overlap.lock(),
        Some(Overlap::NONE),
        "inner plain engine alternate target must not inherit outer engine's external overlap"
    );
}
