//! Seeded mock engine streams for index tests and the decision bench. Shared prefixes,
//! multi-turn sessions and unique prompts exercise chained stores and evictions through
//! the mock worker's wire encoder and the relay's decoder and normalizer.
//! At each checkpoint the index must predict the engine's prefix hit for each prompt.

use std::{
    collections::{BTreeMap, HashMap, HashSet, VecDeque},
    time::Duration,
};

use engine_servicer::kv_wire::{Normalizer, WireBatch};
use engine_zmq_client::codec::TrailingTolerant;
use futures::{
    future::LocalBoxFuture,
    stream::{select_all, FuturesUnordered},
    FutureExt, StreamExt,
};
use mock_worker::{
    engine::{Engine, EngineParams, GenEvent, NewRequest},
    kv_zmq::{encode_batch, Wire},
};
use serde_json::{json, Value};
use smg_grpc_client::common_proto::{
    kv_cache_event, KvBlock, KvBlocksRemoved, KvBlocksStored, KvCacheEvent, KvEventBatch,
};
use tokio::{runtime::Builder, sync::mpsc, time::timeout};

/// The engines' page size in tokens.
pub const BLOCK: usize = 16;
/// KV capacity in blocks: a few hundred requests turn it over many times.
const CAPACITY_BLOCKS: u64 = 256;
/// Blocks the host tier holds before it evicts, oldest write-back first.
const HOST_BLOCKS: usize = 96;
const IN_FLIGHT: usize = 6;
/// Checkpoints asked for per stream, spread over the completed requests.
const CHECKPOINTS: usize = 32;
/// Sessions kept at once; a new one beyond this replaces one at random.
const SESSIONS: usize = 48;
/// A session this long, in blocks, ends; the next turn starts a new one.
const SESSION_BLOCKS: usize = 96;
/// Simulated time the engines get to finish every request.
const SIMULATED_LIMIT: Duration = Duration::from_secs(3600);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shape {
    /// One vLLM engine with second copies and a mid-run reset (`AllBlocksCleared`).
    /// Stores use unsigned hashes and carry the medium, cache group and spec kind.
    Vllm,
    /// One SGLang engine on SGLang's layout (signed hashes, one removal per
    /// node, no medium, no rank), scheduling prefill first.
    Sglang,
    /// Two vLLM ranks of one worker, merged in receive order. Continuing turns cross ranks
    /// with probability 1/4, so either rank may lose a shared block's last copy.
    TwoRank,
    /// Two attention-DP ranks of one SGLang worker on SGLang's layout, each
    /// batch naming its rank; otherwise as [`Shape::TwoRank`].
    SglangTwoRank,
    /// One SGLang engine with host write-back. Keep a block indexed until its last copy
    /// on either tier is gone.
    HostTier,
}

impl Shape {
    pub fn name(self) -> &'static str {
        match self {
            Shape::Vllm => "vllm",
            Shape::Sglang => "sglang",
            Shape::TwoRank => "vllm-dp2",
            Shape::SglangTwoRank => "sglang-dp2",
            Shape::HostTier => "sglang-hicache",
        }
    }

    fn wire(self) -> Wire {
        match self {
            Shape::Vllm | Shape::TwoRank => Wire::Vllm,
            Shape::Sglang | Shape::SglangTwoRank | Shape::HostTier => Wire::Sglang,
        }
    }

    fn ranks(self) -> usize {
        match self {
            Shape::TwoRank | Shape::SglangTwoRank => 2,
            Shape::Vllm | Shape::Sglang | Shape::HostTier => 1,
        }
    }
}

pub struct Payload {
    pub rank: usize,
    pub bytes: Vec<u8>,
}

/// `held` covers all ranks and tiers once the first `after` payloads have been applied.
pub struct Checkpoint {
    pub after: usize,
    pub held: HashSet<u64>,
}

/// Payloads in receive order, all request prompts and the engine's checkpoints.
pub struct Stream {
    pub payloads: Vec<Payload>,
    pub prompts: Vec<Vec<u32>>,
    pub checkpoints: Vec<Checkpoint>,
}

impl Stream {
    /// The paused clock simulates engine pass times for the seeded requests.
    pub fn generate(shape: Shape, seed: u64, requests: usize) -> Self {
        let runtime = Builder::new_current_thread()
            .enable_all()
            .start_paused(true)
            .build()
            .expect("a current-thread runtime");
        runtime.block_on(async {
            timeout(SIMULATED_LIMIT, Generator::new(shape, seed, requests).run())
                .await
                .expect("the engines finish every request within the simulated limit")
        })
    }

    /// As in the relay, one normalizer handles all ranks in receive order for this worker.
    pub fn normalized(&self) -> Vec<KvEventBatch> {
        let mut normalizer = Normalizer::new();
        let mut event_id = 0;
        self.payloads
            .iter()
            .enumerate()
            .map(|(seq, payload)| {
                let batch = rmp_serde::from_slice::<TrailingTolerant<WireBatch>>(&payload.bytes)
                    .expect("a msgpack event batch")
                    .0;
                normalizer.normalize_batch(batch, seq as u64, &mut event_id)
            })
            .collect()
    }

    /// Cache hits count consecutive full blocks held from the start of the prompt.
    pub fn prefix_match(held: &HashSet<u64>, prompt: &[u32]) -> usize {
        Engine::block_keys(prompt, BLOCK)
            .iter()
            .take_while(|key| held.contains(key))
            .count()
    }
}

/// SplitMix64: one seed, one request mix.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    /// Uniform in `[lo, hi]`.
    fn range(&mut self, lo: usize, hi: usize) -> usize {
        lo + self.below(hi - lo + 1)
    }

    fn chance(&mut self, numerator: u64, denominator: u64) -> bool {
        self.next() % denominator < numerator
    }
}

/// Aim for distinct block content per (stream, position) pair.
fn tokens(stream: u64, position: usize) -> Vec<u32> {
    (0..BLOCK as u32)
        .map(|i| {
            let word = stream
                .wrapping_mul(0x2545_f491_4f6c_dd1d)
                .wrapping_add(position as u64 * 0x9e37_79b9)
                .wrapping_add(u64::from(i));
            (word >> 7) as u32 & 0x3_ffff
        })
        .collect()
}

/// The generation keeps late completions from updating a reused session slot.
struct Session {
    tokens: Vec<u32>,
    rank: usize,
    generation: u64,
}

/// The prompt and output seed the next turn if the session's (slot, generation) still matches.
struct InFlight {
    session: Option<(usize, u64)>,
    prompt: Vec<u32>,
}

struct Draw {
    rank: usize,
    prompt: Vec<u32>,
    session: Option<(usize, u64)>,
}

/// A request's index and output tokens, once it is done.
type Completion = LocalBoxFuture<'static, (usize, Vec<u32>)>;

struct Generator {
    shape: Shape,
    rng: Rng,
    requests: usize,
    prefixes: Vec<Vec<u32>>,
    sessions: Vec<Session>,
    generations: u64,
    /// The next token stream nobody has used (see [`tokens`]).
    next_stream: u64,
    engines: Vec<Engine>,
    in_flight: HashMap<usize, InFlight>,
    submitted: usize,
    completed: usize,
    /// The last sequence number received from each rank.
    received: Vec<u64>,
    checkpoint_due: bool,
    host: Option<HostTier>,
    copies: Option<SecondCopies>,
    stream: Stream,
}

impl Generator {
    fn new(shape: Shape, seed: u64, requests: usize) -> Self {
        let mut rng = Rng(seed);
        let prefixes = (0..6)
            .map(|p| {
                let len = rng.range(2, 6);
                (0..len)
                    .flat_map(|position| tokens(1_000 + p, position))
                    .collect()
            })
            .collect();
        let params = EngineParams {
            kv_capacity_tokens: CAPACITY_BLOCKS * BLOCK as u64,
            block_size: BLOCK as u32,
            max_running: 8,
            max_batched_tokens: 2048,
            prefill_first: matches!(
                shape,
                Shape::Sglang | Shape::SglangTwoRank | Shape::HostTier
            ),
            kv_broadcast_capacity: 4096,
            ..Default::default()
        };
        let engines = (0..shape.ranks())
            .map(|rank| {
                Engine::spawn_named(
                    params.clone(),
                    format!("{}-rank{rank}", shape.name()),
                    false,
                )
            })
            .collect();
        let host = (shape == Shape::HostTier).then(|| HostTier::new(seed));
        let copies = (shape == Shape::Vllm).then(|| SecondCopies::new(seed));
        Self {
            shape,
            rng,
            requests,
            prefixes,
            sessions: Vec::new(),
            generations: 0,
            next_stream: 1_000_000,
            engines,
            in_flight: HashMap::new(),
            submitted: 0,
            completed: 0,
            received: vec![0; shape.ranks()],
            checkpoint_due: false,
            host,
            copies,
            stream: Stream {
                payloads: Vec::new(),
                prompts: Vec::new(),
                checkpoints: Vec::new(),
            },
        }
    }

    async fn run(mut self) -> Stream {
        let mut kv = select_all(
            self.engines
                .iter()
                .enumerate()
                .map(|(rank, engine)| engine.subscribe_kv(0).map(move |item| (rank, item))),
        );
        let mut completions: FuturesUnordered<Completion> = FuturesUnordered::new();
        self.fill(&mut completions);
        while self.completed < self.requests {
            tokio::select! {
                biased;
                next = kv.next() => {
                    let Some((rank, Ok(batch))) = next else { break };
                    self.receive(rank, batch);
                }
                Some((index, output)) = completions.next(), if !completions.is_empty() => {
                    self.finish(index, output);
                    self.fill(&mut completions);
                }
            }
        }
        while !self.caught_up() {
            let Some((rank, Ok(batch))) = kv.next().await else {
                break;
            };
            self.receive(rank, batch);
        }
        self.checkpoint();
        // Dropping engine handles ends the streams once the publishers release what they hold.
        self.engines.clear();
        while let Some((rank, Ok(batch))) = kv.next().await {
            self.receive(rank, batch);
        }
        self.stream
    }

    fn receive(&mut self, rank: usize, mut batch: KvEventBatch) {
        self.received[rank] = batch.sequence_number;
        if let Some(copies) = &mut self.copies {
            copies.transform(&mut batch);
        }
        if let Some(bytes) = self.host.as_mut().and_then(|host| host.write_back(&batch)) {
            self.stream.payloads.push(Payload { rank, bytes });
        }
        // Full-attention events carry no sparse spans.
        // Single-rank batches use the wire default (vLLM 0, SGLang nil).
        let named = (self.shape.ranks() > 1).then_some(rank as i32);
        let bytes = encode_batch(&batch, named, self.shape.wire(), &[]);
        self.stream.payloads.push(Payload { rank, bytes });
        if self.checkpoint_due && self.caught_up() {
            self.checkpoint();
            self.checkpoint_due = false;
        }
    }

    /// After the simulated pass time the actor publishes its batch, cache mirror and load together.
    /// When counts match on every rank, the mirror reflects exactly the batches received.
    fn caught_up(&self) -> bool {
        self.engines
            .iter()
            .zip(&self.received)
            .all(|(engine, &received)| {
                u64::try_from(engine.load().num_kv_batches).unwrap_or(0) == received
            })
    }

    fn checkpoint(&mut self) {
        let after = self.stream.payloads.len();
        if self
            .stream
            .checkpoints
            .last()
            .is_some_and(|last| last.after == after)
        {
            return;
        }
        let mut held: HashSet<u64> = self.engines.iter().flat_map(Engine::cache_keys).collect();
        if let Some(host) = &self.host {
            held.extend(host.keys());
        }
        if let Some(copies) = &self.copies {
            held.extend(copies.keys());
        }
        self.stream.checkpoints.push(Checkpoint { after, held });
    }

    fn finish(&mut self, index: usize, output: Vec<u32>) {
        self.completed += 1;
        let flight = self.in_flight.remove(&index).expect("a request in flight");
        if let Some((slot, generation)) = flight.session {
            if let Some(session) = self
                .sessions
                .get_mut(slot)
                .filter(|session| session.generation == generation)
            {
                session.tokens = flight.prompt;
                session.tokens.extend(output);
            }
        }
        if self
            .completed
            .is_multiple_of((self.requests / CHECKPOINTS).max(1))
        {
            self.checkpoint_due = true;
        }
        if self.shape == Shape::Vllm && self.completed == self.requests * 3 / 5 {
            self.engines[0].reset();
        }
    }

    fn fill(&mut self, completions: &mut FuturesUnordered<Completion>) {
        while self.submitted < self.requests && self.in_flight.len() < IN_FLIGHT {
            let index = self.submitted;
            self.submitted += 1;
            let Draw {
                rank,
                prompt,
                session,
            } = self.draw();
            let max_new = self.rng.range(8, 64) as u32;
            let (events, mut receiver) = mpsc::unbounded_channel();
            self.engines[rank].submit(NewRequest {
                request_id: format!("r{index}"),
                prompt_token_ids: prompt.clone(),
                max_new,
                choice: 0,
                events,
            });
            self.stream.prompts.push(prompt.clone());
            self.in_flight.insert(index, InFlight { session, prompt });
            completions.push(
                async move {
                    let mut output = Vec::new();
                    while let Some(event) = receiver.recv().await {
                        match event {
                            GenEvent::Token { token_id, .. } => output.push(token_id),
                            GenEvent::Done { .. } => break,
                        }
                    }
                    (index, output)
                }
                .boxed_local(),
            );
        }
    }

    fn draw(&mut self) -> Draw {
        let roll = self.rng.below(100);
        if roll < 55 {
            if let Some(turn) = self.next_turn() {
                return turn;
            }
        }
        if roll < 85 {
            return self.new_session();
        }
        self.novel()
    }

    fn next_turn(&mut self) -> Option<Draw> {
        if self.sessions.is_empty() {
            return None;
        }
        let slot = self.rng.below(self.sessions.len());
        if self.sessions[slot].tokens.len() >= SESSION_BLOCKS * BLOCK {
            return Some(self.new_session_at(slot));
        }
        let mut rank = self.sessions[slot].rank;
        if self.shape.ranks() > 1 && self.rng.chance(1, 4) {
            rank = (rank + 1) % self.shape.ranks();
        }
        let mut prompt = self.sessions[slot].tokens.clone();
        self.append_blocks(&mut prompt, 1, 6);
        Some(Draw {
            rank,
            prompt,
            session: Some((slot, self.sessions[slot].generation)),
        })
    }

    fn new_session(&mut self) -> Draw {
        let slot = if self.sessions.len() < SESSIONS {
            self.sessions.len()
        } else {
            self.rng.below(SESSIONS)
        };
        self.new_session_at(slot)
    }

    fn new_session_at(&mut self, slot: usize) -> Draw {
        let mut prompt = if self.rng.chance(3, 4) {
            self.prefixes[self.rng.below(self.prefixes.len())].clone()
        } else {
            Vec::new()
        };
        self.append_blocks(&mut prompt, 1, 12);
        let rank = self.rng.below(self.shape.ranks());
        self.generations += 1;
        let session = Session {
            tokens: prompt.clone(),
            rank,
            generation: self.generations,
        };
        if slot < self.sessions.len() {
            self.sessions[slot] = session;
        } else {
            self.sessions.push(session);
        }
        Draw {
            rank,
            prompt,
            session: Some((slot, self.generations)),
        }
    }

    fn novel(&mut self) -> Draw {
        let mut prompt = Vec::new();
        self.append_blocks(&mut prompt, 1, 16);
        Draw {
            rank: self.rng.below(self.shape.ranks()),
            prompt,
            session: None,
        }
    }

    /// Append `lo` to `hi` fresh blocks plus zero to `BLOCK - 1` tokens.
    fn append_blocks(&mut self, prompt: &mut Vec<u32>, lo: usize, hi: usize) {
        let stream = self.next_stream;
        self.next_stream += 1;
        let blocks = self.rng.range(lo, hi);
        for position in 0..blocks {
            prompt.extend(tokens(stream, position));
        }
        let partial = self.rng.below(BLOCK);
        prompt.extend(&tokens(stream, blocks)[..partial]);
    }
}

/// Host write-backs use a separate SGLang `medium: "CPU"` batch before the device eviction.
/// A known block absent from the host has a 2 in 3 chance of write-back if it is a root
/// or its parent is on either tier.
/// Here and in `SecondCopies`, `blocks` keeps tokens and parents by hash even after eviction.
struct HostTier {
    rng: Rng,
    blocks: HashMap<i64, (Vec<u32>, Option<i64>)>,
    device: HashSet<i64>,
    /// What the host holds, and the order it was written back in.
    held: HashSet<i64>,
    order: VecDeque<i64>,
}

impl HostTier {
    fn new(seed: u64) -> Self {
        Self {
            rng: Rng(seed ^ 0x5eed_0000_0000_0000),
            blocks: HashMap::new(),
            device: HashSet::new(),
            held: HashSet::new(),
            order: VecDeque::new(),
        }
    }

    fn write_back(&mut self, batch: &KvEventBatch) -> Option<Vec<u8>> {
        let mut events = Vec::new();
        for event in &batch.events {
            match &event.data {
                Some(kv_cache_event::Data::Stored(stored)) => {
                    let mut parent = stored.parent_block_hash;
                    for block in &stored.blocks {
                        self.blocks
                            .insert(block.block_hash, (block.token_ids.clone(), parent));
                        self.device.insert(block.block_hash);
                        parent = Some(block.block_hash);
                    }
                }
                Some(kv_cache_event::Data::Removed(removed)) => {
                    for &hash in &removed.block_hashes {
                        self.device.remove(&hash);
                        events.extend(self.write_back_one(hash));
                    }
                }
                Some(kv_cache_event::Data::Cleared(_)) => {
                    self.device.clear();
                    self.held.clear();
                    self.order.clear();
                }
                None => {}
            }
        }
        while self.held.len() > HOST_BLOCKS {
            let Some(hash) = self.order.pop_front() else {
                break;
            };
            self.held.remove(&hash);
            events.push(json!({"type": "BlockRemoved", "block_hashes": [hash], "medium": "CPU"}));
        }
        if events.is_empty() {
            return None;
        }
        let batch = json!([batch.timestamp, events, null]);
        Some(rmp_serde::to_vec_named(&batch).expect("a msgpack event batch"))
    }

    fn write_back_one(&mut self, hash: i64) -> Option<Value> {
        if self.held.contains(&hash) || !self.rng.chance(2, 3) {
            return None;
        }
        let (tokens, parent) = self.blocks.get(&hash)?;
        let chained = match parent {
            None => true,
            Some(parent) => self.held.contains(parent) || self.device.contains(parent),
        };
        if !chained {
            return None;
        }
        let store = json!({
            "type": "BlockStored",
            "block_hashes": [hash],
            "parent_block_hash": parent,
            "token_ids": tokens,
            "block_size": BLOCK,
            "lora_id": null,
            "medium": "CPU",
        });
        self.held.insert(hash);
        self.order.push_back(hash);
        Some(store)
    }

    fn keys(&self) -> impl Iterator<Item = u64> + '_ {
        self.held.iter().map(|&hash| hash as u64)
    }
}

/// When concurrent vLLM requests compute the same prefix, the later store can start with
/// second copies under the same hashes, followed by new blocks. The mock engine keeps one
/// block per hash, so this layer tries to add second copies to a quarter of chained stores.
/// They keep a block held independently of the first copy until removal or a clear.
struct SecondCopies {
    rng: Rng,
    blocks: HashMap<i64, (Vec<u32>, Option<i64>)>,
    device: HashSet<i64>,
    /// Blocks whose second copy is held, with the batch count it goes at.
    second: BTreeMap<i64, usize>,
    batches: usize,
}

impl SecondCopies {
    fn new(seed: u64) -> Self {
        Self {
            rng: Rng(seed ^ 0x2c0b_0000_0000_0000),
            blocks: HashMap::new(),
            device: HashSet::new(),
            second: BTreeMap::new(),
            batches: 0,
        }
    }

    fn transform(&mut self, batch: &mut KvEventBatch) {
        self.batches += 1;
        for event in &mut batch.events {
            match &mut event.data {
                Some(kv_cache_event::Data::Stored(stored)) => {
                    let mut parent = stored.parent_block_hash;
                    for block in &stored.blocks {
                        self.blocks
                            .insert(block.block_hash, (block.token_ids.clone(), parent));
                        self.device.insert(block.block_hash);
                        parent = Some(block.block_hash);
                    }
                    if self.rng.chance(1, 4) {
                        self.prepend_second_copies(stored);
                    }
                }
                Some(kv_cache_event::Data::Removed(removed)) => {
                    for hash in &removed.block_hashes {
                        self.device.remove(hash);
                    }
                }
                Some(kv_cache_event::Data::Cleared(_)) => {
                    self.device.clear();
                    self.second.clear();
                }
                None => {}
            }
        }
        let due: Vec<i64> = self
            .second
            .iter()
            .filter(|(_, &at)| at <= self.batches)
            .map(|(&hash, _)| hash)
            .collect();
        if due.is_empty() {
            return;
        }
        for hash in &due {
            self.second.remove(hash);
        }
        batch.events.push(KvCacheEvent {
            event_id: 0,
            data: Some(kv_cache_event::Data::Removed(KvBlocksRemoved {
                block_hashes: due,
                ..Default::default()
            })),
        });
    }

    /// Only consecutive ancestors still on the device without a second copy qualify.
    /// The store must link to the parent above the copied blocks.
    fn prepend_second_copies(&mut self, stored: &mut KvBlocksStored) {
        let Some(parent) = stored.parent_block_hash else {
            return;
        };
        let wanted = self.rng.range(1, 4);
        let mut copies = Vec::new();
        let mut cursor = Some(parent);
        while copies.len() < wanted {
            let Some(hash) = cursor else { break };
            if !self.device.contains(&hash) || self.second.contains_key(&hash) {
                break;
            }
            let Some((_, above)) = self.blocks.get(&hash) else {
                break;
            };
            copies.push(hash);
            cursor = *above;
        }
        if copies.is_empty() {
            return;
        }
        // Collected child to parent; a store lists them root side first.
        copies.reverse();
        let mut blocks: Vec<KvBlock> = copies
            .iter()
            .map(|hash| {
                let (tokens, _) = self.blocks.get(hash).expect("a stored block");
                KvBlock {
                    block_hash: *hash,
                    token_ids: tokens.clone(),
                    block_size: BLOCK as i32,
                    ..Default::default()
                }
            })
            .collect();
        stored.parent_block_hash = self.blocks.get(&copies[0]).and_then(|(_, above)| *above);
        blocks.append(&mut stored.blocks);
        stored.blocks = blocks;
        for hash in copies {
            let at = self.batches + self.rng.range(8, 64);
            self.second.insert(hash, at);
        }
    }

    fn keys(&self) -> impl Iterator<Item = u64> + '_ {
        self.second.keys().map(|&hash| hash as u64)
    }
}
