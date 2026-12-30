//! The chain index, fed through the monitor's apply path, must answer every lookup exactly as the
//! reference indexer does and hold the same blocks.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use kv_index::{
    compute_content_hash, compute_request_content_hashes, request_prefix_hashes, ContentHash,
    SequenceHash,
};
use smg_grpc_client::common_proto::{
    kv_cache_event, KvBlock, KvBlocksRemoved, KvBlocksStored, KvCacheEvent, KvCacheTier,
    KvEventBatch,
};
use smg_worker::kv_events::apply::{apply_event, WorkerIndexState};

use super::{
    mock_streams::{self, Shape, Stream},
    KvIndex, WorkerBlocks,
};
use crate::routers::common::snapshot::test_support::kv_cache_cleared;

struct Backend {
    index: KvIndex,
    workers: BTreeMap<String, (u32, WorkerIndexState<WorkerBlocks>)>,
}

impl Backend {
    fn new(index: KvIndex) -> Self {
        Self {
            index,
            workers: BTreeMap::new(),
        }
    }

    fn worker(&mut self, name: &str) -> &mut (u32, WorkerIndexState<WorkerBlocks>) {
        if !self.workers.contains_key(name) {
            let id = self.index.intern_worker(name).expect("worker id");
            self.workers
                .insert(name.to_string(), (id, WorkerIndexState::default()));
        }
        self.workers.get_mut(name).expect("just inserted")
    }

    fn names(&self) -> BTreeMap<u32, String> {
        self.workers
            .iter()
            .map(|(name, (id, _))| (*id, name.clone()))
            .collect()
    }

    fn scores(&self, query: &[ContentHash], early_exit: bool) -> BTreeMap<String, u32> {
        let names = self.names();
        self.index
            .find_matches(query, early_exit)
            .scores
            .into_iter()
            .map(|(id, score)| (names[&id].clone(), score))
            .collect()
    }

    fn blocks(&self) -> BTreeSet<(String, usize, ContentHash, SequenceHash)> {
        let names = self.names();
        self.index
            .debug_blocks()
            .into_iter()
            .map(|(id, position, content, prefix)| (names[&id].clone(), position, content, prefix))
            .collect()
    }

    fn counts(&self) -> BTreeMap<String, usize> {
        self.workers
            .iter()
            .map(|(name, (id, _))| (name.clone(), self.index.worker_block_count(*id)))
            .collect()
    }
}

struct Pair {
    backends: Vec<Backend>,
    lookups: usize,
}

impl Pair {
    fn new() -> Self {
        Self {
            backends: vec![
                Backend::new(KvIndex::reference()),
                Backend::new(KvIndex::chain()),
            ],
            lookups: 0,
        }
    }

    fn add_worker(&mut self, name: &str) {
        for backend in &mut self.backends {
            backend.worker(name);
        }
    }

    fn apply(&mut self, worker: &str, batch: &KvEventBatch) {
        for backend in &mut self.backends {
            let Backend { index, workers } = backend;
            if !workers.contains_key(worker) {
                let id = index.intern_worker(worker).expect("worker id");
                workers.insert(worker.to_string(), (id, WorkerIndexState::default()));
            }
            let (id, state) = workers.get_mut(worker).expect("present");
            for event in &batch.events {
                apply_event(event, *id, index, state);
            }
        }
    }

    fn remove_worker(&mut self, worker: &str) {
        for backend in &mut self.backends {
            let Some((id, state)) = backend.workers.remove(worker) else {
                continue;
            };
            backend.index.remove_worker(id, state.blocks);
        }
    }

    fn check(&mut self, queries: &[Vec<ContentHash>], label: &str) {
        let (reference, production) = self.backends.split_first().expect("two backends");
        for backend in production {
            let name = backend.index.name();
            for query in queries {
                for early_exit in [false, true] {
                    let want = reference.scores(query, early_exit);
                    let got = backend.scores(query, early_exit);
                    assert_eq!(
                        got, want,
                        "{label}: {name} scores (early_exit {early_exit}) for {query:?}"
                    );
                    self.lookups += 1;
                }
            }
            assert_eq!(
                backend.counts(),
                reference.counts(),
                "{label}: {name} block counts"
            );
            assert_eq!(
                backend.blocks(),
                reference.blocks(),
                "{label}: {name} index content"
            );
        }
    }

    fn agree(
        &mut self,
        worker: &str,
        prompts: &BTreeSet<Vec<u32>>,
        held: &HashSet<u64>,
        label: &str,
    ) -> usize {
        for prompt in prompts {
            let want = Stream::prefix_match(held, prompt) as u32;
            let hashes = compute_request_content_hashes(prompt, mock_streams::BLOCK);
            for backend in &self.backends {
                let got = backend
                    .scores(&hashes, false)
                    .get(worker)
                    .copied()
                    .unwrap_or(0);
                assert_eq!(
                    got,
                    want,
                    "{label}: {} predicts {got} cached blocks of a prompt the engine holds {want} of",
                    backend.index.name()
                );
            }
            self.lookups += self.backends.len();
        }
        prompts.len()
    }
}

/// A request nobody stored: distinct per call, never a real content hash.
fn novel(counter: &mut u64) -> ContentHash {
    *counter += 1;
    ContentHash(0xdead_beef_0000_0000 | *counter)
}

fn variants(chain: &[ContentHash], counter: &mut u64) -> Vec<Vec<ContentHash>> {
    let mut out = vec![chain.to_vec()];
    if chain.len() > 1 {
        out.push(chain[..chain.len() / 2].to_vec());
        let mut middle = chain.to_vec();
        middle[chain.len() / 2] = novel(counter);
        out.push(middle);
        let mut suffix = chain.to_vec();
        *suffix.last_mut().expect("non-empty") = novel(counter);
        out.push(suffix);
    }
    let mut extended = chain.to_vec();
    extended.push(novel(counter));
    out.push(extended);
    out
}

fn query_set(chains: &BTreeSet<Vec<ContentHash>>) -> Vec<Vec<ContentHash>> {
    let mut counter = 0u64;
    let mut queries: Vec<Vec<ContentHash>> = chains
        .iter()
        .flat_map(|chain| variants(chain, &mut counter))
        .collect();
    queries.push(vec![novel(&mut counter), novel(&mut counter)]);
    queries
}

#[derive(Default)]
struct Chains {
    tokens: BTreeMap<i64, Vec<u32>>,
    block_size: usize,
    seen: BTreeSet<Vec<ContentHash>>,
}

impl Chains {
    fn note(&mut self, batch: &KvEventBatch) {
        for event in &batch.events {
            let Some(kv_cache_event::Data::Stored(stored)) = &event.data else {
                continue;
            };
            assert!(
                stored.lora_name.is_none() && stored.cache_salt.is_none(),
                "the engine's stores carry no namespace"
            );
            let mut chain = stored
                .parent_block_hash
                .and_then(|parent| self.tokens.get(&parent).cloned())
                .unwrap_or_default();
            for block in &stored.blocks {
                if self.block_size == 0 {
                    self.block_size = block.block_size as usize;
                }
                chain.extend_from_slice(&block.token_ids);
                self.tokens.insert(block.block_hash, chain.clone());
            }
            if self.block_size > 0 {
                self.seen
                    .insert(compute_request_content_hashes(&chain, self.block_size));
            }
        }
    }
}

#[derive(Debug, Default)]
struct Carried {
    stored: usize,
    removed: usize,
    cleared: usize,
    ranks: BTreeSet<Option<i32>>,
    second_copies: usize,
    pinned_by_copy: usize,
    shared_across_ranks: usize,
    host_stored: usize,
    host_removed: usize,
    pinned_by_host: usize,
    last_copy: usize,
}

#[derive(Default)]
struct Copies {
    device: HashMap<Option<i32>, HashMap<i64, u32>>,
    host: HashSet<i64>,
}

impl Copies {
    fn on_device(&self, hash: i64) -> bool {
        self.device.values().any(|held| held.contains_key(&hash))
    }
}

impl Carried {
    fn count(batches: &[KvEventBatch]) -> Self {
        let mut carried = Self::default();
        let mut copies = Copies::default();
        for batch in batches {
            for event in &batch.events {
                match &event.data {
                    Some(kv_cache_event::Data::Stored(stored)) => {
                        carried.note_stored(&mut copies, batch.dp_rank, stored);
                    }
                    Some(kv_cache_event::Data::Removed(removed)) => {
                        carried.note_removed(&mut copies, batch.dp_rank, removed);
                    }
                    Some(kv_cache_event::Data::Cleared(_)) => {
                        carried.cleared += 1;
                        copies = Copies::default();
                    }
                    None => {}
                }
            }
        }
        carried
    }

    fn note_stored(&mut self, copies: &mut Copies, rank: Option<i32>, stored: &KvBlocksStored) {
        let hashes = stored.blocks.iter().map(|block| block.block_hash);
        if is_host(stored.tier) {
            self.host_stored += 1;
            copies.host.extend(hashes);
            return;
        }
        self.stored += 1;
        self.ranks.insert(rank);
        for hash in hashes {
            if copies
                .device
                .iter()
                .any(|(other, held)| *other != rank && held.contains_key(&hash))
            {
                self.shared_across_ranks += 1;
            }
            let count = copies
                .device
                .entry(rank)
                .or_default()
                .entry(hash)
                .or_insert(0);
            if *count > 0 {
                self.second_copies += 1;
            }
            *count += 1;
        }
    }

    fn note_removed(&mut self, copies: &mut Copies, rank: Option<i32>, removed: &KvBlocksRemoved) {
        if is_host(removed.tier) {
            self.host_removed += 1;
            for hash in &removed.block_hashes {
                copies.host.remove(hash);
                if !copies.on_device(*hash) {
                    self.last_copy += 1;
                }
            }
            return;
        }
        self.removed += 1;
        let held = copies.device.entry(rank).or_default();
        for hash in &removed.block_hashes {
            if let Some(count) = held.get_mut(hash) {
                *count -= 1;
                if *count > 0 {
                    self.pinned_by_copy += 1;
                } else {
                    held.remove(hash);
                }
            }
            if copies.host.contains(hash) {
                self.pinned_by_host += 1;
            }
        }
    }
}

fn is_host(tier: Option<i32>) -> bool {
    tier == Some(KvCacheTier::Host as i32)
}

struct Replayed {
    carried: Carried,
    publishers: usize,
    checkpoints: usize,
    lookups: usize,
    agreements: usize,
}

impl Replayed {
    fn assert_coverage(&self) {
        assert!(
            self.checkpoints >= 16,
            "{} checkpoints with the engine caught up",
            self.checkpoints
        );
        assert!(self.lookups > 100_000, "{} lookups compared", self.lookups);
        assert!(
            self.agreements > 5_000,
            "{} hits predicted",
            self.agreements
        );
    }
}

fn replay_stream(shape: Shape, seed: u64, requests: usize) -> Replayed {
    let stream = Stream::generate(shape, seed, requests);
    let batches = stream.normalized();
    let label = shape.name();
    assert_eq!(
        batches.len(),
        stream.payloads.len(),
        "{label}: every payload decodes"
    );
    let worker = format!("grpc://{label}");
    let mut pair = Pair::new();
    pair.add_worker(&worker);
    let prompts: BTreeSet<Vec<u32>> = stream.prompts.iter().cloned().collect();
    let mut chains = Chains::default();
    let mut checkpoints = stream.checkpoints.iter().peekable();
    let mut agreements = 0;
    for (index, batch) in batches.iter().enumerate() {
        chains.note(batch);
        pair.apply(&worker, batch);
        while let Some(checkpoint) = checkpoints.next_if(|checkpoint| checkpoint.after == index + 1)
        {
            let at = format!("{label} batch {index}");
            pair.check(&query_set(&chains.seen), &at);
            agreements += pair.agree(&worker, &prompts, &checkpoint.held, &at);
        }
    }
    assert!(
        checkpoints.next().is_none(),
        "{label}: a checkpoint past the stream"
    );
    let publishers: BTreeSet<usize> = stream.payloads.iter().map(|payload| payload.rank).collect();
    Replayed {
        carried: Carried::count(&batches),
        publishers: publishers.len(),
        checkpoints: stream.checkpoints.len(),
        lookups: pair.lookups,
        agreements,
    }
}

#[test]
fn vllm_stream_scores_as_the_reference_and_predicts_the_engine_hit() {
    let replayed = replay_stream(Shape::Vllm, 1, 320);
    let carried = &replayed.carried;
    assert!(
        carried.stored >= 500 && carried.removed >= 300,
        "{carried:?}"
    );
    assert_eq!(carried.cleared, 1, "the restart's clear: {carried:?}");
    assert!(
        carried.second_copies >= 100 && carried.pinned_by_copy >= 30,
        "second physical copies and the removals they survived: {carried:?}"
    );
    assert_eq!(replayed.publishers, 1);
    replayed.assert_coverage();
}

#[test]
fn sglang_stream_scores_as_the_reference_and_predicts_the_engine_hit() {
    let replayed = replay_stream(Shape::Sglang, 2, 320);
    let carried = &replayed.carried;
    assert!(
        carried.stored >= 500 && carried.removed >= 300,
        "{carried:?}"
    );
    assert_eq!(carried.cleared, 0, "{carried:?}");
    assert_eq!(replayed.publishers, 1);
    replayed.assert_coverage();
}

#[test]
fn two_rank_stream_scores_as_the_reference_and_predicts_the_engine_hit() {
    let replayed = replay_stream(Shape::TwoRank, 3, 400);
    let carried = &replayed.carried;
    assert_eq!(
        carried.ranks,
        BTreeSet::from([Some(0), Some(1)]),
        "{carried:?}"
    );
    assert!(
        carried.shared_across_ranks >= 200,
        "blocks held by both ranks: {carried:?}"
    );
    assert!(
        carried.stored >= 500 && carried.removed >= 300,
        "{carried:?}"
    );
    assert_eq!(replayed.publishers, 2, "both ranks published");
    replayed.assert_coverage();
}

#[test]
fn sglang_two_rank_stream_scores_as_the_reference_and_predicts_the_engine_hit() {
    let replayed = replay_stream(Shape::SglangTwoRank, 5, 400);
    let carried = &replayed.carried;
    assert_eq!(
        carried.ranks,
        BTreeSet::from([Some(0), Some(1)]),
        "{carried:?}"
    );
    assert!(
        carried.shared_across_ranks >= 200,
        "blocks held by both ranks: {carried:?}"
    );
    assert!(
        carried.stored >= 500 && carried.removed >= 300,
        "{carried:?}"
    );
    assert_eq!(replayed.publishers, 2, "both ranks published");
    replayed.assert_coverage();
}

#[test]
fn host_tier_stream_scores_as_the_reference_and_predicts_the_engine_hit() {
    let replayed = replay_stream(Shape::HostTier, 4, 320);
    let carried = &replayed.carried;
    assert!(
        carried.host_stored >= 1000 && carried.host_removed >= 1000,
        "{carried:?}"
    );
    assert!(
        carried.pinned_by_host >= 1000,
        "device removals the host copy survived: {carried:?}"
    );
    assert!(
        carried.last_copy >= 1000,
        "host removals that took the last copy: {carried:?}"
    );
    assert_eq!(replayed.publishers, 1);
    replayed.assert_coverage();
}

#[test]
fn salted_mock_events_match_engine_cached_blocks_under_namespace_seed() {
    use std::time::Duration;

    use engine_servicer::kv_wire::{Normalizer, WireBatch};
    use engine_zmq_client::codec::TrailingTolerant;
    use futures::StreamExt;
    use kv_index::salt::namespaced_request_content_hashes;
    use mock_worker::{
        engine::{Engine, EngineParams, GenEvent, NewRequest},
        kv_zmq::{encode_batch, Wire},
    };
    use tokio::{runtime::Builder, sync::mpsc, time::timeout};

    let block_size = mock_streams::BLOCK;
    let prompt_a: Vec<u32> = (10_000..10_068).collect();
    let prompt_b: Vec<u32> = (20_000..20_068).collect();
    let runtime = Builder::new_current_thread()
        .enable_all()
        .start_paused(true)
        .build()
        .expect("current-thread runtime");

    for wire in [Wire::Vllm, Wire::Sglang] {
        let worker = format!("zmq://salted-{wire:?}");
        runtime.block_on(async {
            let params = EngineParams {
                kv_capacity_tokens: 256 * block_size as u64,
                block_size: block_size as u32,
                max_running: 4,
                kv_broadcast_capacity: 256,
                ..Default::default()
            };
            let engine = Engine::spawn_named(params, worker.clone(), false);
            let mut kv = engine.subscribe_kv(0);
            let mut normalizer = Normalizer::new();
            let mut event_id = 0u64;
            let mut received = 0u64;
            let mut seq = 0u64;
            let mut pair = Pair::new();
            pair.add_worker(&worker);

            let run = |engine: &Engine, id: &str, prompt: &[u32], salt: Option<&str>| {
                let (tx, rx) = mpsc::unbounded_channel();
                engine.submit_salted(
                    NewRequest {
                        request_id: id.to_string(),
                        prompt_token_ids: prompt.to_vec(),
                        max_new: 1,
                        choice: 0,
                        events: tx,
                    },
                    salt.map(str::to_string),
                );
                rx
            };

            let score = |pair: &Pair, prompt: &[u32], salt: Option<&str>| -> u32 {
                let hashes = namespaced_request_content_hashes(prompt, block_size, None, salt);
                let ref_score = pair.backends[0]
                    .scores(&hashes, false)
                    .get(&worker)
                    .copied()
                    .unwrap_or(0);
                let chain_score = pair.backends[1]
                    .scores(&hashes, false)
                    .get(&worker)
                    .copied()
                    .unwrap_or(0);
                assert_eq!(ref_score, chain_score, "{wire:?} salt={salt:?}");
                chain_score
            };

            let steps: &[(&str, &[u32], Option<&str>, u32)] = &[
                ("a-cold", &prompt_a, Some("tenant-a"), 0),
                ("a-warm", &prompt_a, Some("tenant-a"), 64),
                ("b-cold", &prompt_a, Some("tenant-b"), 0),
                ("plain-b-cold", &prompt_b, None, 0),
                ("plain-b-warm", &prompt_b, None, 64),
                ("plain-a-cold", &prompt_a, None, 0),
                ("empty-a-warm", &prompt_a, Some(""), 64),
            ];

            for &(id, prompt, salt, want_cached) in steps {
                let mut rx = run(&engine, id, prompt, salt);
                let mut cached = None;
                while let Some(ev) = timeout(Duration::from_secs(60), rx.recv())
                    .await
                    .expect("engine completes")
                {
                    if let GenEvent::Done { cached_tokens, .. } = ev {
                        cached = Some(cached_tokens);
                        break;
                    }
                }
                assert_eq!(cached, Some(want_cached), "{wire:?} {id}");

                let target = u64::try_from(engine.load().num_kv_batches).unwrap_or(0);
                while received < target {
                    let batch = timeout(Duration::from_secs(60), kv.next())
                        .await
                        .expect("kv batch")
                        .expect("open")
                        .expect("ok");
                    received = batch.sequence_number;
                    let bytes = encode_batch(&batch, None, wire, &[]);
                    let decoded = rmp_serde::from_slice::<TrailingTolerant<WireBatch>>(&bytes)
                        .expect("wire batch")
                        .0;
                    let norm = normalizer.normalize_batch(decoded, seq, &mut event_id);
                    seq += 1;
                    pair.apply(&worker, &norm);
                }

                match id {
                    "a-cold" => {
                        assert_eq!(score(&pair, &prompt_a, Some("tenant-a")), 4, "{wire:?}");
                        assert_eq!(score(&pair, &prompt_a, None), 0, "{wire:?}");
                        assert_eq!(score(&pair, &prompt_a, Some("tenant-b")), 0, "{wire:?}");
                    }
                    "b-cold" => {
                        assert_eq!(score(&pair, &prompt_a, Some("tenant-a")), 4, "{wire:?}");
                        assert_eq!(score(&pair, &prompt_a, Some("tenant-b")), 4, "{wire:?}");
                        assert_eq!(score(&pair, &prompt_a, None), 0, "{wire:?}");
                    }
                    "plain-b-cold" => {
                        assert_eq!(score(&pair, &prompt_b, None), 4, "{wire:?}");
                        assert_eq!(score(&pair, &prompt_b, Some("")), 4, "{wire:?}");
                        assert_eq!(score(&pair, &prompt_b, Some("tenant-a")), 0, "{wire:?}");
                    }
                    "plain-a-cold" => {
                        assert_eq!(score(&pair, &prompt_a, None), 4, "{wire:?}");
                        assert_eq!(score(&pair, &prompt_a, Some("tenant-a")), 4, "{wire:?}");
                        assert_eq!(score(&pair, &prompt_a, Some("tenant-b")), 4, "{wire:?}");
                    }
                    _ => {}
                }
            }

            assert_eq!(normalizer.counts().dropped, [0; 9], "{wire:?}");
            let queries = vec![
                namespaced_request_content_hashes(&prompt_a, block_size, None, Some("tenant-a")),
                namespaced_request_content_hashes(&prompt_a, block_size, None, Some("tenant-b")),
                compute_request_content_hashes(&prompt_a, block_size),
                compute_request_content_hashes(&prompt_b, block_size),
                namespaced_request_content_hashes(&prompt_b, block_size, None, Some("tenant-a")),
            ];
            pair.check(&queries, &format!("salted-{wire:?}"));
        });
    }
}

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }

    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    fn range(&mut self, lo: usize, hi_inclusive: usize) -> usize {
        lo + self.below(hi_inclusive - lo + 1)
    }

    fn chance(&mut self, numerator: u64, denominator: u64) -> bool {
        self.next() % denominator < numerator
    }
}

const BLOCK: usize = 4;

fn tokens(stream: u64, position: usize) -> Vec<u32> {
    vec![
        (stream & 0xffff_ffff) as u32,
        (stream >> 32) as u32,
        position as u32,
        7,
    ]
}

#[derive(Clone)]
struct Block {
    tokens: Vec<u32>,
    hash: i64,
}

struct Chain {
    blocks: Vec<Block>,
    alive: Vec<bool>,
}

impl Chain {
    fn contents(&self) -> Vec<ContentHash> {
        self.blocks
            .iter()
            .map(|block| compute_content_hash(&block.tokens))
            .collect()
    }
}

fn chain_of(token_blocks: &[Vec<u32>]) -> Vec<Block> {
    let contents: Vec<ContentHash> = token_blocks
        .iter()
        .map(|tokens| compute_content_hash(tokens))
        .collect();
    token_blocks
        .iter()
        .zip(request_prefix_hashes(&contents))
        .map(|(tokens, prefix)| Block {
            tokens: tokens.clone(),
            hash: prefix.0 as i64,
        })
        .collect()
}

fn kv_block(block: &Block) -> KvBlock {
    KvBlock {
        block_hash: block.hash,
        token_ids: block.tokens.clone(),
        block_size: BLOCK as i32,
        ..Default::default()
    }
}

fn stored(parent: Option<i64>, blocks: &[Block], tier: Option<KvCacheTier>) -> KvCacheEvent {
    KvCacheEvent {
        event_id: 0,
        data: Some(kv_cache_event::Data::Stored(KvBlocksStored {
            blocks: blocks.iter().map(kv_block).collect(),
            parent_block_hash: parent,
            tier: tier.map(|tier| tier as i32),
            ..Default::default()
        })),
    }
}

fn removed(hashes: Vec<i64>, tier: Option<KvCacheTier>) -> KvCacheEvent {
    KvCacheEvent {
        event_id: 0,
        data: Some(kv_cache_event::Data::Removed(KvBlocksRemoved {
            block_hashes: hashes,
            tier: tier.map(|tier| tier as i32),
            ..Default::default()
        })),
    }
}

fn batch(events: Vec<KvCacheEvent>) -> KvEventBatch {
    KvEventBatch {
        events,
        ..Default::default()
    }
}

struct Corpus {
    rng: Rng,
    workers: Vec<String>,
    held: BTreeMap<String, Vec<Chain>>,
    prompts: Vec<Vec<Vec<u32>>>,
    chains: BTreeSet<Vec<ContentHash>>,
    next_stream: u64,
    holes: usize,
    heals: usize,
}

impl Corpus {
    fn new(seed: u64, workers: usize) -> Self {
        let mut rng = Rng::new(seed);
        let mut next_stream = 1u64;
        let prompts = (0..rng.range(3, 6))
            .map(|_| {
                next_stream += 1;
                (0..rng.range(4, 24))
                    .map(|position| tokens(next_stream, position))
                    .collect()
            })
            .collect();
        Self {
            rng,
            workers: (0..workers).map(|i| format!("grpc://w{i}:9000")).collect(),
            held: BTreeMap::new(),
            prompts,
            chains: BTreeSet::new(),
            next_stream,
            holes: 0,
            heals: 0,
        }
    }

    fn fresh_blocks(&mut self, count: usize) -> Vec<Vec<u32>> {
        self.next_stream += 1;
        let stream = self.next_stream;
        (0..count)
            .map(|position| tokens(stream, position))
            .collect()
    }

    fn worker(&mut self) -> String {
        self.workers[self.rng.below(self.workers.len())].clone()
    }

    fn remember(&mut self, chain: &Chain) {
        self.chains.insert(chain.contents());
    }

    fn store_new(&mut self, pair: &mut Pair) {
        let worker = self.worker();
        let mut token_blocks = if self.rng.chance(3, 4) {
            let prompt = &self.prompts[self.rng.below(self.prompts.len())];
            let keep = self.rng.range(1, prompt.len());
            prompt[..keep].to_vec()
        } else {
            Vec::new()
        };
        let suffix = self.rng.range(1, 12);
        token_blocks.extend(self.fresh_blocks(suffix));
        let blocks = chain_of(&token_blocks);
        let events = if blocks.len() > 2 && self.rng.chance(1, 2) {
            let cut = self.rng.range(1, blocks.len() - 1);
            vec![
                stored(None, &blocks[..cut], None),
                stored(Some(blocks[cut - 1].hash), &blocks[cut..], None),
            ]
        } else {
            vec![stored(None, &blocks, None)]
        };
        pair.apply(&worker, &batch(events));
        let chain = Chain {
            alive: vec![true; blocks.len()],
            blocks,
        };
        self.remember(&chain);
        self.held.entry(worker).or_default().push(chain);
    }

    fn pick_chain(&mut self) -> Option<(String, usize)> {
        let worker = self.worker();
        let count = self.held.get(&worker).map_or(0, Vec::len);
        (count > 0).then(|| (worker, self.rng.below(count)))
    }

    fn extend(&mut self, pair: &mut Pair) {
        let Some((worker, at)) = self.pick_chain() else {
            return;
        };
        if self.held[&worker][at].alive.last() != Some(&true) {
            return;
        }
        let more = self.rng.range(1, 3);
        let fresh = self.fresh_blocks(more);
        let chain = &self.held[&worker][at];
        let mut token_blocks: Vec<Vec<u32>> = chain
            .blocks
            .iter()
            .map(|block| block.tokens.clone())
            .collect();
        let parent = chain.blocks.last().map(|block| block.hash);
        token_blocks.extend(fresh);
        let blocks = chain_of(&token_blocks);
        let new = &blocks[blocks.len() - more..];
        pair.apply(&worker, &batch(vec![stored(parent, new, None)]));
        let held = &mut self.held.get_mut(&worker).expect("held")[at];
        held.blocks.extend_from_slice(new);
        held.alive.resize(held.blocks.len(), true);
        let contents = held.contents();
        self.chains.insert(contents);
    }

    fn sibling(&mut self, pair: &mut Pair) {
        let Some((worker, at)) = self.pick_chain() else {
            return;
        };
        let source = &self.held[&worker][at];
        if source.blocks.len() < 2 {
            return;
        }
        let keep = self.rng.range(1, source.blocks.len() - 1);
        let mut token_blocks: Vec<Vec<u32>> = source.blocks[..keep]
            .iter()
            .map(|block| block.tokens.clone())
            .collect();
        let more = self.rng.range(1, 6);
        token_blocks.extend(self.fresh_blocks(more));
        let blocks = chain_of(&token_blocks);
        let target = if self.rng.chance(1, 2) {
            worker.clone()
        } else {
            self.worker()
        };
        let holds_prefix = self.held.get(&target).is_some_and(|chains| {
            chains.iter().any(|chain| {
                chain.blocks.len() >= keep
                    && chain.blocks[..keep]
                        .iter()
                        .zip(&blocks[..keep])
                        .all(|(a, b)| a.hash == b.hash)
                    && chain.alive[..keep].iter().all(|&alive| alive)
            })
        });
        let mut events = Vec::new();
        if !holds_prefix {
            events.push(stored(None, &blocks[..keep], None));
        }
        events.push(stored(Some(blocks[keep - 1].hash), &blocks[keep..], None));
        pair.apply(&target, &batch(events));
        let chain = Chain {
            alive: vec![true; blocks.len()],
            blocks,
        };
        self.remember(&chain);
        self.held.entry(target).or_default().push(chain);
    }

    fn evict(&mut self, pair: &mut Pair) {
        let Some((worker, at)) = self.pick_chain() else {
            return;
        };
        let chain = &mut self.held.get_mut(&worker).expect("held")[at];
        let alive: Vec<usize> = (0..chain.blocks.len())
            .filter(|&i| chain.alive[i])
            .collect();
        if alive.is_empty() {
            return;
        }
        let kind = self.rng.below(4);
        let victims: Vec<usize> = match kind {
            0 | 1 => {
                let count = self.rng.range(1, alive.len());
                alive[alive.len() - count..].to_vec()
            }
            2 if alive.len() > 2 => vec![alive[self.rng.range(1, alive.len() - 2)]],
            _ => vec![alive[0]],
        };
        if kind >= 2 {
            self.holes += 1;
        }
        let hashes: Vec<i64> = victims.iter().map(|&i| chain.blocks[i].hash).collect();
        for &i in &victims {
            chain.alive[i] = false;
        }
        pair.apply(&worker, &batch(vec![removed(hashes, None)]));
    }

    fn heal(&mut self, pair: &mut Pair) {
        let Some((worker, at)) = self.pick_chain() else {
            return;
        };
        let chain = &mut self.held.get_mut(&worker).expect("held")[at];
        let Some(dead) = (0..chain.blocks.len()).find(|&i| !chain.alive[i]) else {
            return;
        };
        if dead > 0 && !chain.alive[dead - 1] {
            return;
        }
        let parent = (dead > 0).then(|| chain.blocks[dead - 1].hash);
        let block = chain.blocks[dead].clone();
        chain.alive[dead] = true;
        self.heals += 1;
        pair.apply(&worker, &batch(vec![stored(parent, &[block], None)]));
    }

    fn duplicate(&mut self, pair: &mut Pair) {
        let Some((worker, at)) = self.pick_chain() else {
            return;
        };
        let chain = &self.held[&worker][at];
        let keep = chain.alive.iter().take_while(|&&alive| alive).count();
        if keep == 0 {
            return;
        }
        let blocks = chain.blocks[..keep].to_vec();
        let last = blocks[keep - 1].hash;
        pair.apply(&worker, &batch(vec![stored(None, &blocks, None)]));
        pair.apply(&worker, &batch(vec![removed(vec![last], None)]));
    }

    fn host_copy(&mut self, pair: &mut Pair) {
        let Some((worker, at)) = self.pick_chain() else {
            return;
        };
        let chain = &mut self.held.get_mut(&worker).expect("held")[at];
        let keep = chain.alive.iter().take_while(|&&alive| alive).count();
        if keep == 0 {
            return;
        }
        let blocks = chain.blocks[..keep].to_vec();
        let hashes: Vec<i64> = blocks.iter().map(|block| block.hash).collect();
        pair.apply(
            &worker,
            &batch(vec![stored(None, &blocks, Some(KvCacheTier::Host))]),
        );
        pair.apply(
            &worker,
            &batch(vec![removed(hashes.clone(), Some(KvCacheTier::Device))]),
        );
        if self.rng.chance(1, 2) {
            pair.apply(
                &worker,
                &batch(vec![removed(hashes, Some(KvCacheTier::Host))]),
            );
            for alive in chain.alive.iter_mut().take(keep) {
                *alive = false;
            }
        }
    }

    fn clear(&mut self, pair: &mut Pair) {
        let worker = self.worker();
        pair.apply(&worker, &batch(vec![kv_cache_cleared()]));
        self.held.remove(&worker);
    }

    fn replace_worker(&mut self, pair: &mut Pair) {
        let worker = self.worker();
        pair.remove_worker(&worker);
        self.held.remove(&worker);
        pair.add_worker(&worker);
    }

    fn step(&mut self, pair: &mut Pair) {
        match self.rng.below(100) {
            0..=24 => self.store_new(pair),
            25..=39 => self.extend(pair),
            40..=54 => self.sibling(pair),
            55..=74 => self.evict(pair),
            75..=84 => self.heal(pair),
            85..=89 => self.duplicate(pair),
            90..=94 => self.host_copy(pair),
            95..=97 => self.clear(pair),
            _ => self.replace_worker(pair),
        }
    }
}

fn run_corpus(seed: u64, workers: usize, steps: usize, checkpoint: usize) -> (Corpus, usize) {
    let mut pair = Pair::new();
    let mut corpus = Corpus::new(seed, workers);
    for worker in corpus.workers.clone() {
        pair.add_worker(&worker);
    }
    for step in 0..steps {
        corpus.step(&mut pair);
        if step % checkpoint == checkpoint - 1 {
            pair.check(
                &query_set(&corpus.chains),
                &format!("seed {seed} step {step}"),
            );
        }
    }
    pair.check(&query_set(&corpus.chains), &format!("seed {seed} end"));
    (corpus, pair.lookups)
}

#[test]
fn synthetic_corpus_with_holes_scores_identically_on_every_backend() {
    for seed in [1, 2, 3] {
        let (corpus, lookups) = run_corpus(seed, 5, 400, 10);
        assert!(corpus.holes > 20, "seed {seed}: {} holes", corpus.holes);
        assert!(corpus.heals > 5, "seed {seed}: {} heals", corpus.heals);
        assert!(lookups > 10_000, "seed {seed}: {lookups} lookups compared");
    }
}

#[test]
fn a_missing_parent_store_is_not_rerooted_and_root_reattachment_moves_to_true_position() {
    let mut pair = Pair::new();
    let worker = "grpc://w0:9000";
    pair.add_worker(worker);
    let token_blocks = Corpus::new(7, 1).fresh_blocks(6);
    let blocks = chain_of(&token_blocks);
    let contents: Vec<ContentHash> = token_blocks
        .iter()
        .map(|tokens| compute_content_hash(tokens))
        .collect();
    pair.apply(worker, &batch(vec![stored(None, &blocks[..4], None)]));
    pair.apply(
        worker,
        &batch(vec![removed(vec![blocks[2].hash, blocks[3].hash], None)]),
    );
    pair.apply(
        worker,
        &batch(vec![stored(Some(blocks[3].hash), &blocks[4..], None)]),
    );
    let mislaid: Vec<ContentHash> = contents[4..].to_vec();
    pair.check(
        &[mislaid.clone(), contents.clone()],
        "after the missing-parent store",
    );
    assert!(
        pair.backends[0].scores(&mislaid, false).is_empty(),
        "a missing-parent store must not be placed at the head"
    );
    assert_eq!(pair.backends[0].counts()[worker], 2);

    pair.apply(worker, &batch(vec![stored(None, &blocks[4..], None)]));
    pair.check(&[mislaid.clone(), contents.clone()], "after root placement");
    assert_eq!(
        pair.backends[0].scores(&mislaid, false).get(worker),
        Some(&2),
        "an explicit root store places the pair at the head"
    );
    pair.apply(worker, &batch(vec![stored(None, &blocks, None)]));
    pair.check(
        &[mislaid.clone(), contents.clone()],
        "after the true-position store",
    );
    for backend in &pair.backends {
        let name = backend.index.name();
        assert_eq!(
            backend.scores(&contents, false).get(worker),
            Some(&6),
            "{name}: the whole chain is held"
        );
        assert!(
            backend.scores(&mislaid, false).is_empty(),
            "{name}: the mislaid pair scores nothing"
        );
        assert_eq!(
            backend.counts()[worker],
            6,
            "{name}: six blocks, one place each"
        );
    }
    pair.remove_worker(worker);
    pair.add_worker("grpc://w9:9000");
    for backend in &pair.backends {
        let name = backend.index.name();
        assert!(
            backend.scores(&contents, false).is_empty(),
            "{name}: a fresh worker holds nothing"
        );
        assert_eq!(backend.counts()["grpc://w9:9000"], 0, "{name}");
    }
}

#[test]
fn a_second_copy_inside_a_longer_store_pins_the_block_until_its_last_removal() {
    let mut pair = Pair::new();
    let worker = "grpc://w0:9000";
    pair.add_worker(worker);
    let token_blocks = Corpus::new(9, 1).fresh_blocks(7);
    let blocks = chain_of(&token_blocks);
    let contents: Vec<ContentHash> = token_blocks
        .iter()
        .map(|tokens| compute_content_hash(tokens))
        .collect();
    pair.apply(worker, &batch(vec![stored(None, &blocks[..4], None)]));
    pair.apply(
        worker,
        &batch(vec![stored(Some(blocks[3].hash), &blocks[4..6], None)]),
    );
    pair.apply(
        worker,
        &batch(vec![stored(Some(blocks[3].hash), &blocks[4..7], None)]),
    );
    let queries = [contents[..6].to_vec(), contents.clone()];
    pair.check(&queries, "two copies");
    pair.apply(
        worker,
        &batch(vec![removed(vec![blocks[5].hash, blocks[4].hash], None)]),
    );
    pair.check(&queries, "one copy left");
    for backend in &pair.backends {
        let name = backend.index.name();
        assert_eq!(
            backend.scores(&contents, false).get(worker),
            Some(&7),
            "{name}: the whole chain hits with one copy of b4 and b5 left"
        );
        assert_eq!(backend.counts()[worker], 7, "{name}");
    }
    pair.apply(
        worker,
        &batch(vec![removed(vec![blocks[5].hash, blocks[4].hash], None)]),
    );
    pair.check(&queries, "no copy left");
    for backend in &pair.backends {
        let name = backend.index.name();
        assert_eq!(
            backend.scores(&contents, false).get(worker),
            Some(&4),
            "{name}: the chain is cut at b4"
        );
        assert_eq!(backend.counts()[worker], 5, "{name}: the preamble and b6");
    }
}

#[test]
fn chain_index_lookups_change_nothing() {
    let mut pair = Pair::new();
    let mut corpus = Corpus::new(11, 4);
    for worker in corpus.workers.clone() {
        pair.add_worker(&worker);
    }
    for _ in 0..200 {
        corpus.step(&mut pair);
    }
    let chain = pair
        .backends
        .iter()
        .find(|backend| backend.index.name() == "chain")
        .expect("chain backend");
    let before = chain.index.chain_stats().expect("chain stats");
    let blocks = chain.blocks();
    let queries = query_set(&corpus.chains);
    for _ in 0..20 {
        for query in &queries {
            let _ = chain.index.find_matches(query, false);
            let _ = chain.index.find_matches(query, true);
        }
    }
    let after = chain.index.chain_stats().expect("chain stats");
    assert_eq!(
        format!("{after:?}"),
        format!("{before:?}"),
        "lookups changed the index's counters"
    );
    assert_eq!(
        chain.blocks(),
        blocks,
        "lookups changed the index's content"
    );
}

#[test]
fn chain_index_releases_state_on_clear_and_worker_removal() {
    let mut pair = Pair {
        backends: vec![Backend::new(KvIndex::chain())],
        lookups: 0,
    };
    let mut first_fill: Option<(usize, usize)> = None;
    for cycle in 0..3 {
        let mut corpus = Corpus::new(100, 4);
        for worker in corpus.workers.clone() {
            pair.add_worker(&worker);
        }
        for _ in 0..300 {
            corpus.step(&mut pair);
        }
        let chain = &mut pair.backends[0];
        assert!(
            chain.index.current_size() > 0,
            "cycle {cycle}: nothing indexed"
        );
        let filled = chain.index.chain_stats().expect("stats");
        match first_fill {
            None => first_fill = Some((filled.runs_allocated, filled.arena_bytes)),
            // The root's child table may be rebuilt once more; nothing else may grow.
            Some((runs, arena)) => assert!(
                filled.runs_allocated <= runs + 8 && filled.arena_bytes <= arena + 16 * 1024,
                "cycle {cycle}: the refill grew the index: {filled:?} after {runs} runs, {arena} B"
            ),
        }
        let names: Vec<String> = chain.workers.keys().cloned().collect();
        for (n, name) in names.iter().enumerate() {
            let (id, mut state) = chain.workers.remove(name).expect("state");
            if n % 2 == 0 {
                chain.index.apply_cleared(id, &mut state.blocks);
                assert!(
                    state.blocks.is_empty(),
                    "cycle {cycle}: {name} cleared state"
                );
                assert_eq!(
                    chain.index.worker_block_count(id),
                    0,
                    "cycle {cycle}: {name}"
                );
            }
            chain.index.remove_worker(id, state.blocks);
            assert_eq!(
                chain.index.worker_block_count(id),
                0,
                "cycle {cycle}: {name}"
            );
        }
        let stats = chain.index.chain_stats().expect("stats");
        assert_eq!(stats.runs_live, 0, "cycle {cycle}: live runs after release");
        assert_eq!(
            stats.blocks_live, 0,
            "cycle {cycle}: live blocks after release"
        );
        assert_eq!(chain.index.current_size(), 0, "cycle {cycle}");
        assert_eq!(chain.index.entry_count(), 0, "cycle {cycle}");
        assert!(chain.index.is_empty(), "cycle {cycle}");
        assert!(chain.index.debug_blocks().is_empty(), "cycle {cycle}");
        // Everything but the root's own child table is back in a free list.
        assert!(
            stats.arena_free_bytes + 16 * 1024 >= stats.arena_bytes,
            "cycle {cycle}: arena words not back in free lists: {stats:?}"
        );
    }
}
