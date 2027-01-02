use std::collections::{BTreeMap, BTreeSet};

use kv_index::{
    chain_prefix_hash,
    salt::{content_hash_with_seed, namespace_seed, namespaced_request_content_hashes},
    Cap, ContentHash, GroupKind, SequenceHash,
};

use super::*;
use crate::common_proto::{
    kv_cache_event, KvBlock, KvBlocksRemoved, KvBlocksStored, KvCacheCleared, KvCacheEvent,
    KvCacheLocality, KvCacheTier,
};

const BLOCK_SIZE: usize = 4;
const BLOCK_SIZE_I32: i32 = 4;
const LORAS: [&str; 2] = ["lora-a", "lora-b"];
const SALTS: [&str; 2] = ["salt-x", "salt-y"];

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9E37_79B9_7F4A_7C15))
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }

    fn range(&mut self, lo: usize, hi: usize) -> usize {
        lo + self.below(hi - lo + 1)
    }

    fn chance(&mut self, pct: u64) -> bool {
        self.next_u64() % 100 < pct
    }
}

fn small_index() -> KvIndex {
    KvIndex {
        chain: ChainIndex::with_max_workers(8),
        groups: GroupViews::new(),
    }
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct NamespaceSpec {
    lora: Option<String>,
    salt: Option<String>,
}

impl NamespaceSpec {
    fn seed(&self) -> u64 {
        namespace_seed(self.lora.as_deref(), self.salt.as_deref())
    }
}

#[derive(Clone, Debug)]
struct PromptSpec {
    ns: NamespaceSpec,
    blocks: Vec<(SequenceHash, Vec<u32>, ContentHash)>,
    content_hashes: Vec<ContentHash>,
    prefixes: Vec<SequenceHash>,
}

#[derive(Clone, Debug)]
struct RefGroupSpec {
    index: u32,
    kind: GroupKind,
    width: u32,
    placed: u64,
}

type GroupTierCopies = BTreeMap<u32, (u8, u8)>;

#[derive(Default)]
struct RefHybrid {
    groups: Vec<RefGroupSpec>,
    by_engine: BTreeMap<SequenceHash, (SequenceHash, GroupTierCopies)>,
    lingering: BTreeMap<SequenceHash, (SequenceHash, GroupTierCopies)>,
    pending: BTreeMap<SequenceHash, BTreeMap<u32, IndexedTier>>,
    incomplete: bool,
}

impl RefHybrid {
    fn learn(&mut self, index: u32, kind: GroupKind, width: u32) {
        if let Some(g) = self.groups.iter_mut().find(|g| g.index == index) {
            if g.kind == GroupKind::Unknown || kind != GroupKind::Unknown {
                g.kind = kind;
            }
            g.width = g.width.max(width);
        } else {
            self.groups.push(RefGroupSpec {
                index,
                kind,
                width,
                placed: 0,
            });
        }
    }

    fn main_stored(
        &mut self,
        parent: Option<SequenceHash>,
        blocks: &[(SequenceHash, ContentHash)],
    ) {
        let mut prev = match parent {
            Some(p) => match self.by_engine.get(&p) {
                Some((pref, _)) => Some(*pref),
                None => {
                    self.incomplete = true;
                    return;
                }
            },
            None => None,
        };
        for &(hash, content) in blocks {
            let prefix = match prev {
                Some(p) => chain_prefix_hash(p, content),
                None => SequenceHash(content.0),
            };
            let mut held = self
                .lingering
                .remove(&hash)
                .or_else(|| self.by_engine.get(&hash).cloned())
                .map(|(_, m)| m)
                .unwrap_or_default();
            if let Some(wait) = self.pending.remove(&hash) {
                for (g, tier) in wait {
                    inc_group(&mut held, g, tier);
                    if let Some(spec) = self.groups.iter_mut().find(|s| s.index == g) {
                        spec.placed += 1;
                    }
                }
            }
            self.by_engine.insert(hash, (prefix, held));
            prev = Some(prefix);
        }
    }

    fn main_removed(&mut self, hashes: &[SequenceHash]) {
        for &h in hashes {
            if let Some((prefix, held)) = self.by_engine.remove(&h) {
                if !held.is_empty() {
                    self.lingering.insert(h, (prefix, held));
                }
            }
        }
    }

    // `apply_group_removed`/`WorkerGroups` count copies per `(hash, group)` across Device and Host;
    // track held tiers here so removals and drains always target a tier that holds a copy.
    fn group_stored(&mut self, group: u32, hashes: &[SequenceHash], tier: IndexedTier) {
        let mut placed = 0u64;
        for &h in hashes {
            if let Some((_, held)) = self
                .by_engine
                .get_mut(&h)
                .or_else(|| self.lingering.get_mut(&h))
            {
                inc_group(held, group, tier);
                placed += 1;
            } else {
                self.pending
                    .entry(h)
                    .or_default()
                    .entry(group)
                    .or_insert(tier);
            }
        }
        if let Some(spec) = self.groups.iter_mut().find(|s| s.index == group) {
            spec.placed += placed;
        }
    }

    fn group_removed(&mut self, group: u32, hashes: &[SequenceHash], tier: IndexedTier) {
        for &h in hashes {
            if let Some((_, held)) = self.by_engine.get_mut(&h) {
                dec_group(held, group, tier);
            } else if let Some((_, held)) = self.lingering.get_mut(&h) {
                dec_group(held, group, tier);
                if held.is_empty() {
                    self.lingering.remove(&h);
                }
            } else if let Some(wait) = self.pending.get_mut(&h) {
                wait.remove(&group);
                if wait.is_empty() {
                    self.pending.remove(&h);
                }
            }
        }
    }

    fn clear(&mut self) {
        self.by_engine.clear();
        self.lingering.clear();
        self.pending.clear();
        self.incomplete = false;
    }

    fn retained_set(&self) -> BTreeSet<(SequenceHash, u32)> {
        let mut set = BTreeSet::new();
        for (prefix, held) in self.by_engine.values().chain(self.lingering.values()) {
            for &g in held.keys() {
                set.insert((*prefix, g));
            }
        }
        set
    }

    fn retained_prefixes_count(&self) -> usize {
        self.retained_set()
            .into_iter()
            .map(|(p, _)| p)
            .collect::<BTreeSet<_>>()
            .len()
    }

    fn named_blocks(&self) -> usize {
        self.by_engine.len() + self.lingering.len()
    }

    /// Ground-truth cap computed declaratively from the set of retained `(prefix, group)` pairs.
    fn cap(&self, prefixes: &[SequenceHash], depth: u32, block_size: usize) -> Cap {
        if self.incomplete {
            return Cap { depth, by: None };
        }
        let mut cur = (depth as usize).min(prefixes.len());
        let mut by = None;
        if cur == 0 {
            return Cap { depth: 0, by };
        }
        let retained = self.retained_set();
        loop {
            let start = cur;
            for g in &self.groups {
                let valid = match g.kind {
                    GroupKind::SlidingWindow { window } => window > 0,
                    GroupKind::State => true,
                    GroupKind::Main | GroupKind::Unknown => false,
                };
                if !valid || g.placed == 0 {
                    continue;
                }
                let span = if g.width == 0 {
                    1
                } else {
                    let w = g.width as usize;
                    if w < block_size || !w.is_multiple_of(block_size) {
                        continue;
                    }
                    w / block_size
                };
                let whole = cur / span;
                let has = |j: usize| retained.contains(&(prefixes[(j + 1) * span - 1], g.index));
                let hit = match g.kind {
                    GroupKind::SlidingWindow { window } => {
                        let need = (window as usize - 1).div_ceil(span * block_size).max(1);
                        (1..=whole)
                            .rev()
                            .find(|&k| (k >= need && (k - need..k).all(has)) || (0..k).all(has))
                            .map_or(0, |k| k * span)
                    }
                    GroupKind::State => (1..=whole)
                        .rev()
                        .find(|&k| has(k - 1))
                        .map_or(0, |k| k * span),
                    GroupKind::Main | GroupKind::Unknown => cur,
                };
                if hit < cur {
                    cur = hit;
                    by = Some(g.index);
                    if cur == 0 {
                        break;
                    }
                }
            }
            if cur == start || cur == 0 {
                break;
            }
        }
        Cap {
            depth: cur as u32,
            by,
        }
    }
}

fn inc_group(held: &mut GroupTierCopies, group: u32, tier: IndexedTier) {
    let pair = held.entry(group).or_insert((0, 0));
    if pair.0.saturating_add(pair.1) < COPIES_CAP {
        match tier {
            IndexedTier::Device => pair.0 += 1,
            IndexedTier::Host => pair.1 += 1,
        }
    }
}

fn dec_group(held: &mut GroupTierCopies, group: u32, tier: IndexedTier) {
    if let Some(pair) = held.get_mut(&group) {
        let slot = match tier {
            IndexedTier::Device => &mut pair.0,
            IndexedTier::Host => &mut pair.1,
        };
        if *slot > 0 {
            *slot -= 1;
        }
        if pair.0 == 0 && pair.1 == 0 {
            held.remove(&group);
        }
    }
}

#[derive(Default)]
struct RefWorker {
    copies: BTreeMap<SequenceHash, (u8, u8)>,
    blocks: BTreeMap<SequenceHash, (usize, ContentHash, SequenceHash)>,
    block_of_record: i32,
    hybrid: Option<RefHybrid>,
}

impl RefWorker {
    fn note_copy(&mut self, hash: SequenceHash, tier: IndexedTier) {
        let entry = self.copies.entry(hash).or_insert((0, 0));
        let c = match tier {
            IndexedTier::Device => &mut entry.0,
            IndexedTier::Host => &mut entry.1,
        };
        *c = c.saturating_add(1).min(COPIES_CAP);
    }

    fn store_main(
        &mut self,
        parent: Option<SequenceHash>,
        blocks: &[(SequenceHash, ContentHash)],
        tier: IndexedTier,
        block_size: i32,
    ) -> bool {
        if block_size > 0 {
            if block_size > self.block_of_record {
                self.block_of_record = block_size;
            } else if block_size < self.block_of_record {
                return false;
            }
        }
        if blocks.is_empty() {
            return false;
        }
        let (start, mut prev) = match parent {
            Some(p) => match self.blocks.get(&p) {
                Some(&(pos, _, pref)) => (pos + 1, Some(pref)),
                None => {
                    for &(h, _) in blocks {
                        if self.blocks.contains_key(&h) {
                            self.note_copy(h, tier);
                        }
                    }
                    return false;
                }
            },
            None => (0, None),
        };
        for (i, &(hash, content)) in blocks.iter().enumerate() {
            let prefix = match prev {
                Some(p) => chain_prefix_hash(p, content),
                None => SequenceHash(content.0),
            };
            self.blocks.insert(hash, (start + i, content, prefix));
            self.note_copy(hash, tier);
            prev = Some(prefix);
        }
        if let Some(h) = &mut self.hybrid {
            h.main_stored(parent, blocks);
        }
        true
    }

    fn remove_main(&mut self, hashes: &[SequenceHash], tier: IndexedTier) {
        let mut evicted = Vec::new();
        for &h in hashes {
            let Some(pair) = self.copies.get_mut(&h) else {
                continue;
            };
            let c = match tier {
                IndexedTier::Device => &mut pair.0,
                IndexedTier::Host => &mut pair.1,
            };
            if *c == 0 {
                continue;
            }
            *c -= 1;
            if pair.0 == 0 && pair.1 == 0 {
                self.copies.remove(&h);
                self.blocks.remove(&h);
                evicted.push(h);
            }
        }
        if let Some(h) = &mut self.hybrid {
            h.main_removed(&evicted);
        }
    }

    fn clear(&mut self) {
        self.copies.clear();
        self.blocks.clear();
        self.block_of_record = 0;
        if let Some(h) = &mut self.hybrid {
            h.clear();
        }
    }

    fn score(&self, content: &[ContentHash], prefixes: &[SequenceHash]) -> u32 {
        let held: BTreeSet<(usize, ContentHash, SequenceHash)> =
            self.blocks.values().copied().collect();
        content
            .iter()
            .zip(prefixes)
            .enumerate()
            .take_while(|&(pos, (&c, &p))| held.contains(&(pos, c, p)))
            .count() as u32
    }

    fn distinct_places(&self) -> usize {
        self.blocks.values().copied().collect::<BTreeSet<_>>().len()
    }
}

struct RefCluster {
    workers: Vec<RefWorker>,
}

impl RefCluster {
    fn new(n: usize) -> Self {
        Self {
            workers: (0..n).map(|_| RefWorker::default()).collect(),
        }
    }

    fn current_size(&self) -> usize {
        self.workers.iter().map(RefWorker::distinct_places).sum()
    }

    fn entry_count(&self) -> usize {
        self.workers
            .iter()
            .flat_map(|w| w.blocks.values().copied())
            .collect::<BTreeSet<_>>()
            .len()
    }

    fn find_matches(
        &self,
        content: &[ContentHash],
        prefixes: &[SequenceHash],
        ids: &[u32],
    ) -> BTreeMap<u32, u32> {
        let mut out = BTreeMap::new();
        for (idx, w) in self.workers.iter().enumerate() {
            let s = w.score(content, prefixes);
            if s > 0 {
                out.insert(ids[idx], s);
            }
        }
        out
    }
}

fn tier_proto(tier: IndexedTier) -> i32 {
    match tier {
        IndexedTier::Device => KvCacheTier::Device as i32,
        IndexedTier::Host => KvCacheTier::Host as i32,
    }
}

fn make_kv_block(
    hash: SequenceHash,
    tokens: &[u32],
    block_size: i32,
    cache_level: Option<i32>,
) -> KvBlock {
    KvBlock {
        block_hash: hash.0 as i64,
        token_ids: tokens.to_vec(),
        block_size,
        cache_level,
        ..Default::default()
    }
}

fn make_main_stored(
    blocks: Vec<KvBlock>,
    parent: Option<SequenceHash>,
    tier: IndexedTier,
    via_cache_level: bool,
    ns: &NamespaceSpec,
    hybrid: bool,
) -> KvCacheEvent {
    KvCacheEvent {
        event_id: 1,
        data: Some(kv_cache_event::Data::Stored(KvBlocksStored {
            blocks,
            parent_block_hash: parent.map(|h| h.0 as i64),
            tier: (!via_cache_level).then_some(tier_proto(tier)),
            group_idx: hybrid.then_some(0),
            kv_cache_spec_kind: hybrid.then(|| "full_attention".to_owned()),
            lora_name: ns.lora.clone(),
            cache_salt: ns.salt.clone(),
            ..Default::default()
        })),
    }
}

fn make_main_removed(
    hashes: &[SequenceHash],
    tier: IndexedTier,
    via_cache_level: bool,
    hybrid: bool,
) -> KvCacheEvent {
    KvCacheEvent {
        event_id: 1,
        data: Some(kv_cache_event::Data::Removed(KvBlocksRemoved {
            block_hashes: hashes.iter().map(|h| h.0 as i64).collect(),
            tier: (!via_cache_level).then_some(tier_proto(tier)),
            cache_level: via_cache_level.then_some(i32::from(tier == IndexedTier::Host)),
            group_idx: hybrid.then_some(0),
            ..Default::default()
        })),
    }
}

fn make_group_stored(
    group: u32,
    kind: &str,
    window: Option<u32>,
    width: i32,
    hashes: &[SequenceHash],
    tier: IndexedTier,
) -> KvCacheEvent {
    KvCacheEvent {
        event_id: 1,
        data: Some(kv_cache_event::Data::Stored(KvBlocksStored {
            blocks: hashes
                .iter()
                .map(|h| KvBlock {
                    block_hash: h.0 as i64,
                    block_size: width,
                    ..Default::default()
                })
                .collect(),
            tier: Some(tier_proto(tier)),
            group_idx: Some(group),
            kv_cache_spec_kind: Some(kind.to_owned()),
            kv_cache_spec_sliding_window: window,
            ..Default::default()
        })),
    }
}

fn make_group_removed(group: u32, hashes: &[SequenceHash], tier: IndexedTier) -> KvCacheEvent {
    KvCacheEvent {
        event_id: 1,
        data: Some(kv_cache_event::Data::Removed(KvBlocksRemoved {
            block_hashes: hashes.iter().map(|h| h.0 as i64).collect(),
            tier: Some(tier_proto(tier)),
            group_idx: Some(group),
            ..Default::default()
        })),
    }
}

fn clear_event() -> KvCacheEvent {
    KvCacheEvent {
        event_id: 1,
        data: Some(kv_cache_event::Data::Cleared(KvCacheCleared::default())),
    }
}

#[derive(Clone, Copy)]
struct WorkerHybridCfg {
    enabled: bool,
    win_size: u32,
    win_width: u32,
    mamba_width: u32,
}

#[derive(Default)]
struct ApplyCoverage {
    device_stores: u64,
    host_stores: u64,
    dup_copies: u64,
    capped_copies: u64,
    same_tier_removals: u64,
    wrong_tier_removals: u64,
    parentless_stores: u64,
    parentless_held_copy: u64,
    parentless_retries: u64,
    sub_block_main: u64,
    sub_block_group: u64,
    rejected_noise: u64,
    deferred_group_stores: u64,
    pending_group_stores: u64,
    group_removals: u64,
    lingering_transitions: u64,
    shrunk_by_window: u64,
    shrunk_by_mamba: u64,
    span2_caps: u64,
    clears: u64,
    eviction_drained_blocks: u64,
    clear_drained_blocks: u64,
    shared_block_checks: u64,
    cross_ns_isolation_checks: u64,
}

struct PendingRetry {
    prompt_idx: usize,
    start: usize,
    end: usize,
    tier: IndexedTier,
}

struct ApplyHarness<'a> {
    rng: Rng,
    indexer: &'a KvIndex,
    ids: Vec<u32>,
    states: Vec<WorkerIndexState<ChainBlockMap>>,
    cfgs: Vec<WorkerHybridCfg>,
    cluster: RefCluster,
    prompts: Vec<PromptSpec>,
    retries: Vec<Vec<PendingRetry>>,
    trace: Vec<String>,
}

impl<'a> ApplyHarness<'a> {
    fn new(seed: u64, indexer: &'a KvIndex, pool: &[u32]) -> Self {
        let mut rng = Rng::new(seed);
        let n_workers = rng.range(2, pool.len());
        let ids = pool[..n_workers].to_vec();
        let (mut states, mut cfgs) = (Vec::with_capacity(n_workers), Vec::with_capacity(n_workers));
        for &wid in &ids {
            indexer.groups().remove(wid);
            states.push(WorkerIndexState::default());
            cfgs.push(WorkerHybridCfg {
                enabled: rng.chance(60),
                win_size: [4u32, 8, 12][rng.below(3)],
                win_width: if rng.chance(65) { 4 } else { 8 },
                mamba_width: if rng.chance(65) { 4 } else { 8 },
            });
        }
        let prompts = build_prompts(&mut rng);
        let retries = (0..n_workers).map(|_| Vec::new()).collect();
        Self {
            rng,
            indexer,
            ids,
            states,
            cfgs,
            cluster: RefCluster::new(n_workers),
            prompts,
            retries,
            trace: Vec::new(),
        }
    }

    fn pick_tier(&mut self) -> IndexedTier {
        if self.rng.chance(35) {
            IndexedTier::Host
        } else {
            IndexedTier::Device
        }
    }

    fn ensure_hybrid_ref(&mut self, w: usize) {
        if self.cfgs[w].enabled && self.cluster.workers[w].hybrid.is_none() {
            let incomplete = !self.cluster.workers[w].blocks.is_empty();
            self.cluster.workers[w].hybrid = Some(RefHybrid {
                incomplete,
                ..Default::default()
            });
        }
    }

    fn run_step(&mut self, seed: u64, step: usize, cov: &mut ApplyCoverage) {
        let w = self.rng.below(self.ids.len());
        let roll = self.rng.below(100);
        if roll < 7 {
            self.trace.push(format!("step {step}: w={w} clear"));
            apply_events(
                &[clear_event()],
                self.ids[w],
                self.indexer,
                &mut self.states[w],
            );
            self.cluster.workers[w].clear();
            cov.clears += 1;
        } else if roll < 42 || self.cluster.workers[w].blocks.is_empty() {
            self.step_store_chain(w, step, cov);
        } else if roll < 54 {
            self.step_parentless_or_retry(w, step, cov);
        } else if roll < 66 {
            self.step_dup_copy(w, step, cov);
        } else if roll < 78 {
            self.step_remove_main(w, step, cov);
        } else if roll < 88 {
            self.step_group_event(w, step, cov);
        } else if roll < 94 {
            self.step_sub_block(w, step, cov);
        } else {
            self.step_noise(w, step, cov);
        }
        self.assert_all(seed, step, cov);
    }

    fn step_store_chain(&mut self, w: usize, step: usize, cov: &mut ApplyCoverage) {
        let p_idx = self.rng.below(self.prompts.len());
        let prompt = self.prompts[p_idx].clone();
        let tier = self.pick_tier();
        let via_level = self.rng.chance(30);
        let held_len = (0..prompt.blocks.len())
            .take_while(|&i| {
                self.cluster.workers[w]
                    .blocks
                    .contains_key(&prompt.blocks[i].0)
            })
            .count();
        let start = if held_len > 0 && held_len < prompt.blocks.len() && self.rng.chance(65) {
            held_len
        } else {
            0
        };
        let cfg = self.cfgs[w];
        let min_len = if cfg.enabled && self.cluster.workers[w].hybrid.is_none() {
            (cfg.win_width as usize / BLOCK_SIZE).max(1)
        } else {
            1
        };
        let avail = prompt.blocks.len() - start;
        let max_len = avail.min(3).max(min_len.min(avail));
        let end = start + self.rng.range(min_len.min(max_len), max_len);
        let parent = (start > 0).then(|| prompt.blocks[start - 1].0);
        let level = via_level.then_some(i32::from(tier == IndexedTier::Host));
        let kv_blocks: Vec<KvBlock> = prompt.blocks[start..end]
            .iter()
            .map(|(h, toks, _)| make_kv_block(*h, toks, BLOCK_SIZE_I32, level))
            .collect();
        let pairs: Vec<(SequenceHash, ContentHash)> = prompt.blocks[start..end]
            .iter()
            .map(|(h, _, c)| (*h, *c))
            .collect();
        let main_ev = make_main_stored(kv_blocks, parent, tier, via_level, &prompt.ns, cfg.enabled);
        let mut batch = Vec::new();
        let mut deferred = Vec::new();

        if cfg.enabled && (self.cluster.workers[w].hybrid.is_none() || self.rng.chance(70)) {
            self.ensure_hybrid_ref(w);
            let span1 = (cfg.win_width as usize / BLOCK_SIZE).max(1);
            let g1: Vec<SequenceHash> = (start..end)
                .filter(|&i| (i + 1) % span1 == 0)
                .map(|i| prompt.blocks[i].0)
                .collect();
            if !g1.is_empty() {
                batch.push(make_group_stored(
                    1,
                    "sliding_window",
                    Some(cfg.win_size),
                    cfg.win_width as i32,
                    &g1,
                    tier,
                ));
                deferred.push((
                    1,
                    GroupKind::SlidingWindow {
                        window: cfg.win_size,
                    },
                    cfg.win_width,
                    g1,
                ));
                cov.deferred_group_stores += 1;
            }
            let span2 = (cfg.mamba_width as usize / BLOCK_SIZE).max(1);
            let g2: Vec<SequenceHash> = (start..end)
                .filter(|&i| (i + 1) % span2 == 0)
                .map(|i| prompt.blocks[i].0)
                .collect();
            if !g2.is_empty() {
                batch.push(make_group_stored(
                    2,
                    "mamba",
                    None,
                    cfg.mamba_width as i32,
                    &g2,
                    tier,
                ));
                deferred.push((2, GroupKind::State, cfg.mamba_width, g2));
                cov.deferred_group_stores += 1;
            }
        }
        batch.push(main_ev);
        self.trace.push(format!(
            "step {step}: w={w} store p={p_idx} [{start}..{end}) tier={tier:?}"
        ));
        match tier {
            IndexedTier::Device => cov.device_stores += 1,
            IndexedTier::Host => cov.host_stores += 1,
        }
        apply_events(&batch, self.ids[w], self.indexer, &mut self.states[w]);
        self.cluster.workers[w].store_main(parent, &pairs, tier, BLOCK_SIZE_I32);
        if let Some(h) = &mut self.cluster.workers[w].hybrid {
            for (g, kind, width, hashes) in deferred {
                h.learn(g, kind, width);
                h.group_stored(g, &hashes, tier);
            }
        }
    }

    fn step_parentless_or_retry(&mut self, w: usize, step: usize, cov: &mut ApplyCoverage) {
        let cfg = self.cfgs[w];
        if let Some(retry) = self.retries[w].pop() {
            let prompt = self.prompts[retry.prompt_idx].clone();
            let pre_kv: Vec<KvBlock> = prompt.blocks[0..retry.start]
                .iter()
                .map(|(h, toks, _)| make_kv_block(*h, toks, BLOCK_SIZE_I32, None))
                .collect();
            let pre_pairs: Vec<(SequenceHash, ContentHash)> = prompt.blocks[0..retry.start]
                .iter()
                .map(|(h, _, c)| (*h, *c))
                .collect();
            let post_kv: Vec<KvBlock> = prompt.blocks[retry.start..retry.end]
                .iter()
                .map(|(h, toks, _)| make_kv_block(*h, toks, BLOCK_SIZE_I32, None))
                .collect();
            let post_pairs: Vec<(SequenceHash, ContentHash)> = prompt.blocks
                [retry.start..retry.end]
                .iter()
                .map(|(h, _, c)| (*h, *c))
                .collect();
            let parent = Some(prompt.blocks[retry.start - 1].0);
            let evs = vec![
                make_main_stored(pre_kv, None, retry.tier, false, &prompt.ns, cfg.enabled),
                make_main_stored(post_kv, parent, retry.tier, false, &prompt.ns, cfg.enabled),
            ];
            self.trace.push(format!(
                "step {step}: w={w} parentless_retry p={}",
                retry.prompt_idx
            ));
            apply_events(&evs, self.ids[w], self.indexer, &mut self.states[w]);
            self.cluster.workers[w].store_main(None, &pre_pairs, retry.tier, BLOCK_SIZE_I32);
            self.cluster.workers[w].store_main(parent, &post_pairs, retry.tier, BLOCK_SIZE_I32);
            cov.parentless_retries += 1;
            return;
        }
        let p_idx = self.rng.below(self.prompts.len());
        let prompt = self.prompts[p_idx].clone();
        let tier = self.pick_tier();
        let held_keys: Vec<SequenceHash> = self.cluster.workers[w].blocks.keys().copied().collect();
        let held_hash = (!held_keys.is_empty()).then(|| held_keys[self.rng.below(held_keys.len())]);
        if let Some(existing) = held_hash.filter(|_| self.rng.chance(40)) {
            let missing = SequenceHash(0xBAD0_0000 + step as u64);
            let ev = make_main_stored(
                vec![make_kv_block(existing, &[1, 2, 3, 4], BLOCK_SIZE_I32, None)],
                Some(missing),
                tier,
                false,
                &prompt.ns,
                cfg.enabled,
            );
            self.trace.push(format!(
                "step {step}: w={w} parentless_held hash={}",
                existing.0
            ));
            apply_events(&[ev], self.ids[w], self.indexer, &mut self.states[w]);
            self.cluster.workers[w].store_main(
                Some(missing),
                &[(existing, ContentHash(0))],
                tier,
                BLOCK_SIZE_I32,
            );
            cov.parentless_stores += 1;
            cov.parentless_held_copy += 1;
            return;
        }
        if let Some(start) = (1..prompt.blocks.len()).find(|&i| {
            !self.cluster.workers[w]
                .blocks
                .contains_key(&prompt.blocks[i - 1].0)
        }) {
            let end = (start + 2).min(prompt.blocks.len());
            let parent = Some(prompt.blocks[start - 1].0);
            let kv: Vec<KvBlock> = prompt.blocks[start..end]
                .iter()
                .map(|(h, toks, _)| make_kv_block(*h, toks, BLOCK_SIZE_I32, None))
                .collect();
            let pairs: Vec<(SequenceHash, ContentHash)> = prompt.blocks[start..end]
                .iter()
                .map(|(h, _, c)| (*h, *c))
                .collect();
            let ev = make_main_stored(kv, parent, tier, false, &prompt.ns, cfg.enabled);
            self.trace.push(format!(
                "step {step}: w={w} parentless p={p_idx} [{start}..{end})"
            ));
            apply_events(&[ev], self.ids[w], self.indexer, &mut self.states[w]);
            self.cluster.workers[w].store_main(parent, &pairs, tier, BLOCK_SIZE_I32);
            self.retries[w].push(PendingRetry {
                prompt_idx: p_idx,
                start,
                end,
                tier,
            });
            cov.parentless_stores += 1;
        }
    }

    fn step_dup_copy(&mut self, w: usize, step: usize, cov: &mut ApplyCoverage) {
        let held: Vec<SequenceHash> = self.cluster.workers[w].blocks.keys().copied().collect();
        if held.is_empty() {
            return;
        }
        let hash = held[self.rng.below(held.len())];
        let found = self.prompts.iter().find_map(|p| {
            p.blocks.iter().enumerate().find_map(|(i, (h, toks, c))| {
                (*h == hash).then(|| {
                    (
                        p.ns.clone(),
                        toks.clone(),
                        *c,
                        (i > 0).then(|| p.blocks[i - 1].0),
                    )
                })
            })
        });
        let Some((ns, toks, c, parent)) = found else {
            return;
        };
        if parent.is_some_and(|p| !self.cluster.workers[w].blocks.contains_key(&p)) {
            return;
        }
        let tier = self.pick_tier();
        let cur0 = self.cluster.workers[w]
            .copies
            .get(&hash)
            .map_or(0, |&(d, h)| if tier == IndexedTier::Device { d } else { h });
        let reps = if self.rng.chance(18) {
            (COPIES_CAP as usize).saturating_sub(cur0 as usize) + 2
        } else {
            1
        };
        let mut evs = Vec::with_capacity(reps);
        for _ in 0..reps {
            let cur = self.cluster.workers[w]
                .copies
                .get(&hash)
                .map_or(0, |&(d, h)| if tier == IndexedTier::Device { d } else { h });
            cov.dup_copies += 1;
            if cur >= COPIES_CAP {
                cov.capped_copies += 1;
            }
            evs.push(make_main_stored(
                vec![make_kv_block(hash, &toks, BLOCK_SIZE_I32, None)],
                parent,
                tier,
                false,
                &ns,
                self.cfgs[w].enabled,
            ));
            self.cluster.workers[w].store_main(parent, &[(hash, c)], tier, BLOCK_SIZE_I32);
        }
        self.trace.push(format!(
            "step {step}: w={w} dup hash={} tier={tier:?} x{reps}",
            hash.0
        ));
        apply_events(&evs, self.ids[w], self.indexer, &mut self.states[w]);
    }

    fn step_remove_main(&mut self, w: usize, step: usize, cov: &mut ApplyCoverage) {
        let held: Vec<(SequenceHash, (u8, u8))> = self.cluster.workers[w]
            .copies
            .iter()
            .map(|(&h, &c)| (h, c))
            .collect();
        if held.is_empty() {
            return;
        }
        let (hash, (dev, host)) = held[self.rng.below(held.len())];
        let wrong_tier = self.rng.chance(25) && (dev == 0 || host == 0);
        let tier = if wrong_tier {
            cov.wrong_tier_removals += 1;
            if dev == 0 {
                IndexedTier::Device
            } else {
                IndexedTier::Host
            }
        } else {
            cov.same_tier_removals += 1;
            if dev > 0 && (host == 0 || self.rng.chance(55)) {
                IndexedTier::Device
            } else {
                IndexedTier::Host
            }
        };
        if !wrong_tier
            && dev + host == 1
            && self.cluster.workers[w]
                .hybrid
                .as_ref()
                .and_then(|h| h.by_engine.get(&hash))
                .is_some_and(|(_, m)| !m.is_empty())
        {
            cov.lingering_transitions += 1;
        }
        let ev = make_main_removed(&[hash], tier, self.rng.chance(30), self.cfgs[w].enabled);
        self.trace.push(format!(
            "step {step}: w={w} rm_main hash={} tier={tier:?}",
            hash.0
        ));
        apply_events(&[ev], self.ids[w], self.indexer, &mut self.states[w]);
        self.cluster.workers[w].remove_main(&[hash], tier);
    }

    fn step_group_event(&mut self, w: usize, step: usize, cov: &mut ApplyCoverage) {
        let cfg = self.cfgs[w];
        if !cfg.enabled || self.cluster.workers[w].hybrid.is_none() {
            return;
        }
        let group = if self.rng.chance(55) { 1u32 } else { 2u32 };
        let (kind_str, kind, window, width) = if group == 1 {
            (
                "sliding_window",
                GroupKind::SlidingWindow {
                    window: cfg.win_size,
                },
                Some(cfg.win_size),
                cfg.win_width,
            )
        } else {
            ("mamba", GroupKind::State, None, cfg.mamba_width)
        };
        if self.rng.chance(55) {
            let target = self.cluster.workers[w].hybrid.as_ref().and_then(|h| {
                let cands: Vec<(SequenceHash, u8, u8)> = h
                    .by_engine
                    .iter()
                    .chain(h.lingering.iter())
                    .filter_map(|(&hash, (_, m))| m.get(&group).map(|&(d, ho)| (hash, d, ho)))
                    .collect();
                (!cands.is_empty()).then(|| cands[self.rng.below(cands.len())])
            });
            if let Some((hash, dev, host)) = target {
                let tier = if dev > 0 && (host == 0 || self.rng.chance(50)) {
                    IndexedTier::Device
                } else {
                    IndexedTier::Host
                };
                self.trace.push(format!(
                    "step {step}: w={w} rm_group g={group} hash={} tier={tier:?}",
                    hash.0
                ));
                apply_events(
                    &[make_group_removed(group, &[hash], tier)],
                    self.ids[w],
                    self.indexer,
                    &mut self.states[w],
                );
                if let Some(h) = &mut self.cluster.workers[w].hybrid {
                    h.group_removed(group, &[hash], tier);
                }
                cov.group_removals += 1;
            }
        } else {
            let p_idx = self.rng.below(self.prompts.len());
            let span = (width as usize / BLOCK_SIZE).max(1);
            let aligned: Vec<usize> = (0..self.prompts[p_idx].blocks.len())
                .filter(|&i| (i + 1) % span == 0)
                .collect();
            let b_idx = aligned[self.rng.below(aligned.len())];
            let hash = self.prompts[p_idx].blocks[b_idx].0;
            if self.cluster.workers[w].hybrid.as_ref().is_some_and(|h| {
                !h.by_engine.contains_key(&hash) && !h.lingering.contains_key(&hash)
            }) {
                cov.pending_group_stores += 1;
            }
            let tier = self.pick_tier();
            let ev = make_group_stored(group, kind_str, window, width as i32, &[hash], tier);
            self.trace.push(format!(
                "step {step}: w={w} store_group g={group} hash={}",
                hash.0
            ));
            apply_events(&[ev], self.ids[w], self.indexer, &mut self.states[w]);
            if let Some(h) = &mut self.cluster.workers[w].hybrid {
                h.learn(group, kind, width);
                h.group_stored(group, &[hash], tier);
            }
        }
    }

    fn step_sub_block(&mut self, w: usize, step: usize, cov: &mut ApplyCoverage) {
        if self.cluster.workers[w].block_of_record <= 2 {
            return;
        }
        let cfg = self.cfgs[w];
        if cfg.enabled && self.cluster.workers[w].hybrid.is_some() && self.rng.chance(45) {
            let ev = make_group_stored(
                1,
                "sliding_window",
                Some(cfg.win_size),
                2,
                &[SequenceHash(999)],
                IndexedTier::Device,
            );
            self.trace
                .push(format!("step {step}: w={w} sub_block_group"));
            apply_events(&[ev], self.ids[w], self.indexer, &mut self.states[w]);
            cov.sub_block_group += 1;
        } else {
            let ev = make_main_stored(
                vec![make_kv_block(SequenceHash(888), &[1, 2], 2, None)],
                None,
                IndexedTier::Device,
                false,
                &NamespaceSpec {
                    lora: None,
                    salt: None,
                },
                cfg.enabled,
            );
            self.trace
                .push(format!("step {step}: w={w} sub_block_main"));
            apply_events(&[ev], self.ids[w], self.indexer, &mut self.states[w]);
            cov.sub_block_main += 1;
        }
    }

    fn step_noise(&mut self, w: usize, step: usize, cov: &mut ApplyCoverage) {
        cov.rejected_noise += 1;
        let stored = match self.rng.below(4) {
            0 => KvBlocksStored {
                blocks: vec![make_kv_block(
                    SequenceHash(7001),
                    &[1, 2, 3, 4],
                    BLOCK_SIZE_I32,
                    Some(2),
                )],
                tier: Some(KvCacheTier::Disk as i32),
                ..Default::default()
            },
            1 => KvBlocksStored {
                blocks: vec![make_kv_block(
                    SequenceHash(7002),
                    &[1, 2, 3, 4],
                    BLOCK_SIZE_I32,
                    None,
                )],
                ownership: Some("kvcr".to_owned()),
                ..Default::default()
            },
            2 => KvBlocksStored {
                blocks: vec![make_kv_block(
                    SequenceHash(7003),
                    &[1, 2, 3, 4],
                    BLOCK_SIZE_I32,
                    None,
                )],
                locality: Some(KvCacheLocality::Remote as i32),
                ..Default::default()
            },
            _ => KvBlocksStored {
                blocks: vec![make_kv_block(SequenceHash(7004), &[], BLOCK_SIZE_I32, None)],
                ..Default::default()
            },
        };
        let ev = KvCacheEvent {
            event_id: 1,
            data: Some(kv_cache_event::Data::Stored(stored)),
        };
        self.trace
            .push(format!("step {step}: w={w} rejected_noise"));
        apply_events(&[ev], self.ids[w], self.indexer, &mut self.states[w]);
    }

    fn assert_all(&self, seed: u64, step: usize, cov: &mut ApplyCoverage) {
        let tr = || self.trace.join("\n");
        let (want_size, want_entries) = (self.cluster.current_size(), self.cluster.entry_count());
        if want_size > want_entries {
            cov.shared_block_checks += 1;
        }
        assert_eq!(
            self.indexer.current_size(),
            want_size,
            "seed={seed} step={step}: current_size\n{}",
            tr()
        );
        assert_eq!(
            self.indexer.chain.entry_count(),
            want_entries,
            "seed={seed} step={step}: entry_count\n{}",
            tr()
        );

        for (w, &wid) in self.ids.iter().enumerate() {
            let (rw, wb) = (&self.cluster.workers[w], &self.states[w]);
            assert_eq!(
                wb.blocks.len(),
                rw.blocks.len(),
                "seed={seed} step={step} w={w}: blocks.len\n{}",
                tr()
            );
            assert_eq!(
                self.indexer.chain.worker_block_count(wid),
                rw.distinct_places(),
                "seed={seed} step={step} w={w}: worker_block_count\n{}",
                tr()
            );
            assert_eq!(
                wb.block_of_record(),
                u32::try_from(rw.block_of_record).ok().filter(|&v| v > 0),
                "seed={seed} step={step} w={w}: block_of_record"
            );
            for (&hash, &(wd, wh)) in &rw.copies {
                assert!(
                    wb.blocks.contains_key(hash),
                    "seed={seed} step={step} w={w}: missing {}",
                    hash.0
                );
                let got = wb
                    .copies
                    .get(&hash)
                    .copied()
                    .unwrap_or(Copies { device: 1, host: 0 });
                assert_eq!(
                    (got.device, got.host),
                    (wd, wh),
                    "seed={seed} step={step} w={w}: copies {}\n{}",
                    hash.0,
                    tr()
                );
            }
            for &hash in wb.copies.keys() {
                assert!(
                    rw.copies.contains_key(&hash),
                    "seed={seed} step={step} w={w}: phantom copy {}",
                    hash.0
                );
            }
            if let Some(ref_h) = &rw.hybrid {
                let view = wb.groups.as_ref().expect("hybrid view");
                assert_eq!(
                    (
                        view.is_complete(),
                        view.named_blocks(),
                        view.retained_blocks(),
                        view.pending_blocks()
                    ),
                    (
                        !ref_h.incomplete,
                        ref_h.named_blocks(),
                        ref_h.retained_prefixes_count(),
                        ref_h.pending.len()
                    ),
                    "seed={seed} step={step} w={w}: WorkerGroups counts\n{}",
                    tr()
                );
            }
        }

        for (p_idx, prompt) in self.prompts.iter().enumerate() {
            let want_scores =
                self.cluster
                    .find_matches(&prompt.content_hashes, &prompt.prefixes, &self.ids);
            let got: BTreeMap<u32, u32> = self
                .indexer
                .find_matches(&prompt.content_hashes, false)
                .scores
                .into_iter()
                .collect();
            assert_eq!(
                got,
                want_scores,
                "seed={seed} step={step} p={p_idx}: find_matches(false)\n{}",
                tr()
            );
            let got_early: BTreeMap<u32, u32> = self
                .indexer
                .find_matches(&prompt.content_hashes, true)
                .scores
                .into_iter()
                .collect();
            let want_early: BTreeMap<u32, u32> = want_scores.keys().map(|&w| (w, 1)).collect();
            assert_eq!(
                got_early,
                want_early,
                "seed={seed} step={step} p={p_idx}: find_matches(true)\n{}",
                tr()
            );
            if p_idx < 5 {
                let root_toks = &prompt.blocks[0].1;
                for (w, &wid) in self.ids.iter().enumerate() {
                    if !want_scores.contains_key(&wid)
                        && self.prompts.iter().enumerate().any(|(other_i, other)| {
                            other_i < 5
                                && other.ns != prompt.ns
                                && other.blocks[0].1 == *root_toks
                                && self.cluster.workers[w]
                                    .blocks
                                    .contains_key(&other.blocks[0].0)
                        })
                    {
                        cov.cross_ns_isolation_checks += 1;
                    }
                }
            }

            for (w, &wid) in self.ids.iter().enumerate() {
                let Some(ref_h) = &self.cluster.workers[w].hybrid else {
                    continue;
                };
                let view = self.states[w].groups.as_ref().expect("group view");
                let uncapped = want_scores.get(&wid).copied().unwrap_or(0);
                let got_cap = view.cap(&prompt.prefixes, uncapped, BLOCK_SIZE);
                let want_cap = ref_h.cap(&prompt.prefixes, uncapped, BLOCK_SIZE);
                assert_eq!(
                    got_cap,
                    want_cap,
                    "seed={seed} step={step} w={w} p={p_idx}: cap\n{}",
                    tr()
                );
                if got_cap.depth < uncapped {
                    if got_cap.by == Some(1) {
                        cov.shrunk_by_window += 1;
                        if self.cfgs[w].win_width > BLOCK_SIZE as u32 {
                            cov.span2_caps += 1;
                        }
                    } else if got_cap.by == Some(2) {
                        cov.shrunk_by_mamba += 1;
                        if self.cfgs[w].mamba_width > BLOCK_SIZE as u32 {
                            cov.span2_caps += 1;
                        }
                    }
                }
            }
        }
    }

    fn drain_and_verify(&mut self, seed: u64, by_eviction: bool, cov: &mut ApplyCoverage) {
        let live_before = self.indexer.current_size() as u64;
        if by_eviction {
            cov.eviction_drained_blocks += live_before;
            for w in 0..self.ids.len() {
                let copies: Vec<(SequenceHash, u8, u8)> = self.cluster.workers[w]
                    .copies
                    .iter()
                    .map(|(&h, &(d, ho))| (h, d, ho))
                    .collect();
                for (h, d, ho) in copies {
                    for (tier, count) in [(IndexedTier::Device, d), (IndexedTier::Host, ho)] {
                        for _ in 0..count {
                            let ev = make_main_removed(&[h], tier, false, self.cfgs[w].enabled);
                            apply_events(&[ev], self.ids[w], self.indexer, &mut self.states[w]);
                            self.cluster.workers[w].remove_main(&[h], tier);
                        }
                    }
                }
                if let Some(ref_h) = &self.cluster.workers[w].hybrid {
                    let group_rm: Vec<(u32, SequenceHash, IndexedTier, u8)> =
                        ref_h
                            .lingering
                            .iter()
                            .flat_map(|(&h, (_, m))| {
                                m.iter().flat_map(move |(&g, &(d, ho))| {
                                    [
                                        (g, h, IndexedTier::Device, d),
                                        (g, h, IndexedTier::Host, ho),
                                    ]
                                })
                            })
                            .chain(ref_h.pending.iter().flat_map(|(&h, gs)| {
                                gs.iter().map(move |(&g, &tier)| (g, h, tier, 1))
                            }))
                            .collect();
                    for (g, h, tier, count) in group_rm {
                        for _ in 0..count {
                            apply_events(
                                &[make_group_removed(g, &[h], tier)],
                                self.ids[w],
                                self.indexer,
                                &mut self.states[w],
                            );
                            if let Some(ref_h) = &mut self.cluster.workers[w].hybrid {
                                ref_h.group_removed(g, &[h], tier);
                            }
                        }
                    }
                }
            }
        } else {
            cov.clear_drained_blocks += live_before;
            let clear = clear_event();
            for w in 0..self.ids.len() {
                apply_events(
                    std::slice::from_ref(&clear),
                    self.ids[w],
                    self.indexer,
                    &mut self.states[w],
                );
                self.cluster.workers[w].clear();
            }
        }

        assert_eq!(
            (
                self.indexer.current_size(),
                self.indexer.chain.entry_count()
            ),
            (0, 0),
            "seed={seed}: drain"
        );
        for (w, st) in self.states.iter().enumerate() {
            assert_eq!(st.blocks.len(), 0, "seed={seed} w={w}: drain blocks");
            assert!(st.copies.is_empty(), "seed={seed} w={w}: drain copies");
            if let Some(view) = &st.groups {
                assert_eq!(
                    (
                        view.named_blocks(),
                        view.retained_blocks(),
                        view.pending_blocks()
                    ),
                    (0, 0, 0),
                    "seed={seed} w={w}: drain view"
                );
            }
        }
        for prompt in &self.prompts {
            assert!(
                self.indexer
                    .find_matches(&prompt.content_hashes, false)
                    .scores
                    .is_empty(),
                "seed={seed}: post-drain hit"
            );
        }
    }
}

fn build_prompts(rng: &mut Rng) -> Vec<PromptSpec> {
    let shared_root: Vec<u32> = (0..BLOCK_SIZE).map(|i| 100 + i as u32).collect();
    let shared_b1: Vec<u32> = (0..BLOCK_SIZE).map(|i| 200 + i as u32).collect();
    let mut next_hash = 10u64;
    let mut hash_table: BTreeMap<(NamespaceSpec, Vec<u32>), SequenceHash> = BTreeMap::new();
    let mut out = Vec::with_capacity(6);

    for p in 0..6usize {
        let ns = match p {
            0 | 1 => NamespaceSpec {
                lora: None,
                salt: None,
            },
            2 => NamespaceSpec {
                lora: Some(LORAS[0].to_owned()),
                salt: None,
            },
            3 => NamespaceSpec {
                lora: None,
                salt: Some(SALTS[0].to_owned()),
            },
            4 => NamespaceSpec {
                lora: Some(LORAS[1].to_owned()),
                salt: Some(SALTS[1].to_owned()),
            },
            _ => NamespaceSpec {
                lora: rng
                    .chance(50)
                    .then(|| LORAS[rng.below(LORAS.len())].to_owned()),
                salt: rng
                    .chance(50)
                    .then(|| SALTS[rng.below(SALTS.len())].to_owned()),
            },
        };
        let n_blocks = rng.range(4, 6);
        let (mut all_tokens, mut blocks) = (
            Vec::with_capacity(n_blocks * BLOCK_SIZE),
            Vec::with_capacity(n_blocks),
        );
        let seed = ns.seed();
        for b in 0..n_blocks {
            let toks = if b == 0 && p < 5 {
                shared_root.clone()
            } else if b == 1 && p < 5 && rng.chance(50) {
                shared_b1.clone()
            } else {
                let base =
                    (p as u32 + 1) * 1_000 + (b as u32 + 1) * 10 + (rng.below(3) as u32) * 100;
                (0..BLOCK_SIZE).map(|i| base + i as u32).collect()
            };
            all_tokens.extend_from_slice(&toks);
            let seq_hash = *hash_table
                .entry((ns.clone(), all_tokens.clone()))
                .or_insert_with(|| {
                    let h = SequenceHash(next_hash);
                    next_hash += 1;
                    h
                });
            blocks.push((seq_hash, toks.clone(), content_hash_with_seed(&toks, seed)));
        }
        let content_hashes = namespaced_request_content_hashes(
            &all_tokens,
            BLOCK_SIZE,
            ns.lora.as_deref(),
            ns.salt.as_deref(),
        );
        let prefixes = request_prefix_hashes(&content_hashes);
        out.push(PromptSpec {
            ns,
            blocks,
            content_hashes,
            prefixes,
        });
    }
    out
}

#[test]
fn worker_apply_differential_fuzz_multi_worker_and_hybrid() {
    let mut cov = ApplyCoverage::default();
    let indexer = small_index();
    let pool: Vec<u32> = (0..3)
        .map(|w| {
            indexer
                .intern_worker(&format!("http://fuzz-w{w}:8000"))
                .expect("worker id")
        })
        .collect();
    for seed in 0..600u64 {
        let mut h = ApplyHarness::new(0xA991_0000 + seed, &indexer, &pool);
        let steps = h.rng.range(8, 20);
        for step in 0..steps {
            h.run_step(seed, step, &mut cov);
        }
        h.drain_and_verify(seed, seed % 2 == 0, &mut cov);
    }

    assert!(cov.device_stores > 500 && cov.host_stores > 200);
    assert!(cov.dup_copies > 200 && cov.capped_copies > 10);
    assert!(cov.same_tier_removals > 200 && cov.wrong_tier_removals > 40);
    assert!(
        cov.parentless_stores > 200 && cov.parentless_held_copy > 50 && cov.parentless_retries > 50
    );
    assert!(cov.sub_block_main > 100 && cov.sub_block_group > 50 && cov.rejected_noise > 200);
    assert!(cov.deferred_group_stores > 500 && cov.pending_group_stores > 50);
    assert!(cov.group_removals > 100 && cov.lingering_transitions > 50);
    assert!(cov.shrunk_by_window > 50 && cov.shrunk_by_mamba > 50 && cov.span2_caps > 20);
    assert!(cov.clears > 200 && cov.shared_block_checks > 200);
    assert!(cov.cross_ns_isolation_checks > 200);
    assert!(cov.eviction_drained_blocks > 500 && cov.clear_drained_blocks > 500);
}

#[test]
fn worker_apply_differential_fuzz_coupled_hybrid_and_restart() {
    let mut coupled_caps = 0u64;
    let mut part_a_evicted_groups = 0u64;
    let mut restart_groups_hit = 0u32;
    let mut restart_host_shrunk = 0u64;
    let mut restart_depth_lost = 0u64;

    // Part A: 60 seeds of 3-group coupled capping + twin shared_holders on WorkerGroups.
    let indexer_a = small_index();
    let w1_a = indexer_a
        .intern_worker("http://coupled:8000")
        .expect("worker id");
    for seed in 0..60u64 {
        let mut rng = Rng::new(0xC009_0000 + seed);
        let indexer = &indexer_a;
        let w1 = w1_a;
        indexer.groups().remove(w1);
        let mut wb = WorkerIndexState::default();
        let mut ref_h = RefHybrid::default();
        let ns = NamespaceSpec {
            lora: None,
            salt: None,
        };
        let toks: Vec<Vec<u32>> = (0..6)
            .map(|b| (0..BLOCK_SIZE).map(|i| 500 + (b * 10 + i) as u32).collect())
            .collect();
        let all_tokens: Vec<u32> = toks.iter().flatten().copied().collect();
        let content = compute_request_content_hashes(&all_tokens, BLOCK_SIZE);
        let prefixes = request_prefix_hashes(&content);
        let twin_a: Vec<SequenceHash> = (1..=6).map(SequenceHash).collect();
        let twin_b: Vec<SequenceHash> = (101..=106).map(SequenceHash).collect();

        // Store both twin chains on main alongside all 3 non-main groups so shared_holders activates.
        let kv_a: Vec<KvBlock> = (0..6)
            .map(|i| make_kv_block(twin_a[i], &toks[i], BLOCK_SIZE_I32, None))
            .collect();
        let kv_b: Vec<KvBlock> = (0..6)
            .map(|i| make_kv_block(twin_b[i], &toks[i], BLOCK_SIZE_I32, None))
            .collect();
        let span2_a = vec![twin_a[1], twin_a[3], twin_a[5]];
        let span2_b = vec![twin_b[1], twin_b[3], twin_b[5]];
        let init = vec![
            make_group_stored(
                1,
                "sliding_window",
                Some(8),
                BLOCK_SIZE_I32,
                &twin_a,
                IndexedTier::Device,
            ),
            make_group_stored(
                2,
                "mamba",
                None,
                BLOCK_SIZE_I32,
                &twin_a,
                IndexedTier::Device,
            ),
            make_group_stored(
                3,
                "sliding_window",
                Some(12),
                8,
                &span2_a,
                IndexedTier::Device,
            ),
            make_main_stored(kv_a, None, IndexedTier::Device, false, &ns, true),
            make_main_stored(kv_b, None, IndexedTier::Device, false, &ns, true),
            make_group_stored(
                1,
                "sliding_window",
                Some(8),
                BLOCK_SIZE_I32,
                &twin_b,
                IndexedTier::Device,
            ),
            make_group_stored(
                3,
                "sliding_window",
                Some(12),
                8,
                &span2_b,
                IndexedTier::Device,
            ),
        ];
        apply_events(&init, w1, indexer, &mut wb);
        let pairs_a: Vec<_> = (0..6).map(|i| (twin_a[i], content[i])).collect();
        let pairs_b: Vec<_> = (0..6).map(|i| (twin_b[i], content[i])).collect();
        ref_h.main_stored(None, &pairs_a);
        ref_h.main_stored(None, &pairs_b);
        ref_h.learn(1, GroupKind::SlidingWindow { window: 8 }, 4);
        ref_h.learn(2, GroupKind::State, 4);
        ref_h.learn(3, GroupKind::SlidingWindow { window: 12 }, 8);
        ref_h.group_stored(1, &twin_a, IndexedTier::Device);
        ref_h.group_stored(2, &twin_a, IndexedTier::Device);
        ref_h.group_stored(3, &span2_a, IndexedTier::Device);
        ref_h.group_stored(1, &twin_b, IndexedTier::Device);
        ref_h.group_stored(3, &span2_b, IndexedTier::Device);

        for step in 0..16usize {
            let group = [1u32, 2, 3][rng.below(3)];
            let chain = if rng.chance(50) { &twin_a } else { &twin_b };
            let idx = if group == 3 {
                [1usize, 3, 5][rng.below(3)]
            } else {
                rng.below(6)
            };
            let hash = chain[idx];
            if rng.chance(60) {
                apply_events(
                    &[make_group_removed(group, &[hash], IndexedTier::Device)],
                    w1,
                    indexer,
                    &mut wb,
                );
                ref_h.group_removed(group, &[hash], IndexedTier::Device);
            } else {
                let (k, w, wid) = match group {
                    1 => ("sliding_window", Some(8), 4),
                    2 => ("mamba", None, 4),
                    _ => ("sliding_window", Some(12), 8),
                };
                apply_events(
                    &[make_group_stored(
                        group,
                        k,
                        w,
                        wid,
                        &[hash],
                        IndexedTier::Device,
                    )],
                    w1,
                    indexer,
                    &mut wb,
                );
                ref_h.group_stored(group, &[hash], IndexedTier::Device);
            }
            let view = wb.groups.as_ref().expect("coupled view");
            assert_eq!(
                (
                    view.named_blocks(),
                    view.retained_blocks(),
                    view.pending_blocks()
                ),
                (
                    ref_h.named_blocks(),
                    ref_h.retained_prefixes_count(),
                    ref_h.pending.len()
                ),
                "seed={seed} step={step}: coupled counts"
            );
            let got = view.cap(&prefixes, 6, BLOCK_SIZE);
            let want = ref_h.cap(&prefixes, 6, BLOCK_SIZE);
            assert_eq!(got, want, "seed={seed} step={step}: coupled cap");
            if got.depth < 6 {
                coupled_caps += 1;
            }
        }
        if seed % 2 == 0 {
            let mut all_main = twin_a.clone();
            all_main.extend_from_slice(&twin_b);
            apply_events(
                &[make_main_removed(
                    &all_main,
                    IndexedTier::Device,
                    false,
                    true,
                )],
                w1,
                indexer,
                &mut wb,
            );
            ref_h.main_removed(&all_main);
            let group_rm: Vec<(u32, SequenceHash, u8)> = ref_h
                .lingering
                .iter()
                .flat_map(|(&h, (_, m))| m.iter().map(move |(&g, &(d, _))| (g, h, d)))
                .collect();
            for (g, h, count) in group_rm {
                part_a_evicted_groups += u64::from(count);
                for _ in 0..count {
                    apply_events(
                        &[make_group_removed(g, &[h], IndexedTier::Device)],
                        w1,
                        indexer,
                        &mut wb,
                    );
                    ref_h.group_removed(g, &[h], IndexedTier::Device);
                }
            }
        } else {
            apply_events(&[clear_event()], w1, indexer, &mut wb);
        }
        assert_eq!(
            (indexer.current_size(), indexer.chain.entry_count()),
            (0, 0)
        );
        assert!(wb.copies.is_empty());
        let view = wb.groups.as_ref().expect("view");
        assert_eq!(
            (
                view.named_blocks(),
                view.retained_blocks(),
                view.pending_blocks()
            ),
            (0, 0, 0)
        );
    }

    // Part B: 60 seeds of window-only -> full_attention restart via main_group_shown.
    let indexer_b = small_index();
    let w1_b = indexer_b
        .intern_worker("http://restart:8000")
        .expect("worker id");
    for seed in 0..60u64 {
        let mut rng = Rng::new(0x9E57_0000 + seed);
        let indexer = &indexer_b;
        let w1 = w1_b;
        indexer.groups().remove(w1);
        let mut wb = WorkerIndexState::default();
        let n = rng.range(3, 6);
        let group = [1u32, 2, 3][rng.below(3)];
        let win = [4u32, 8, 12][rng.below(3)];
        let tier = if rng.chance(35) {
            IndexedTier::Host
        } else {
            IndexedTier::Device
        };
        let base = 800 + (seed as u32) * 64;
        let toks: Vec<Vec<u32>> = (0..n)
            .map(|b| {
                (0..BLOCK_SIZE)
                    .map(|i| base + (b * 10 + i) as u32)
                    .collect()
            })
            .collect();
        let all_tokens: Vec<u32> = toks.iter().flatten().copied().collect();
        let content = compute_request_content_hashes(&all_tokens, BLOCK_SIZE);
        let prefixes = request_prefix_hashes(&content);
        let hashes: Vec<SequenceHash> = (1..=n as u64).map(SequenceHash).collect();

        let win_ev = KvCacheEvent {
            event_id: 1,
            data: Some(kv_cache_event::Data::Stored(KvBlocksStored {
                blocks: (0..n)
                    .map(|i| make_kv_block(hashes[i], &toks[i], BLOCK_SIZE_I32, None))
                    .collect(),
                tier: Some(tier_proto(tier)),
                group_idx: Some(group),
                kv_cache_spec_kind: Some("sliding_window".to_owned()),
                kv_cache_spec_sliding_window: Some(win),
                ..Default::default()
            })),
        };
        apply_events(&[win_ev], w1, indexer, &mut wb);
        assert_eq!(wb.blocks.len(), n, "seed={seed}: pre-restart signal");

        // Arrival of full_attention drops the old main signal and queues it into WorkerGroups pending.
        let ns = NamespaceSpec {
            lora: None,
            salt: None,
        };
        let kv_main: Vec<KvBlock> = (0..n)
            .map(|i| make_kv_block(hashes[i], &toks[i], BLOCK_SIZE_I32, None))
            .collect();
        let main_ev = make_main_stored(kv_main, None, tier, false, &ns, true);
        let g_learn = make_group_stored(
            group,
            "sliding_window",
            Some(win),
            BLOCK_SIZE_I32,
            &[hashes[0]],
            tier,
        );
        apply_events(&[main_ev, g_learn], w1, indexer, &mut wb);
        assert_eq!(wb.counters.main_signal_dropped, n as u64);

        let mut ref_h = RefHybrid::default();
        let pairs: Vec<_> = (0..n).map(|i| (hashes[i], content[i])).collect();
        ref_h.main_stored(None, &pairs);
        ref_h.learn(
            group,
            GroupKind::SlidingWindow { window: win },
            BLOCK_SIZE as u32,
        );
        ref_h.group_stored(group, &hashes, tier);
        ref_h.group_stored(group, &[hashes[0]], tier);

        let view = wb.groups.clone().expect("restarted view");
        assert!(view.is_complete(), "seed={seed}: view complete");
        assert_eq!((view.pending_blocks(), view.retained_blocks()), (0, n));
        assert_eq!(view.cap(&prefixes, n as u32, BLOCK_SIZE).depth, n as u32);

        // Removing a post-restart group block inside the trailing window must shrink cap.
        let need = (win as usize - 1).div_ceil(BLOCK_SIZE).max(1);
        let cut = rng.range(n.saturating_sub(need).max(1), n - 1);
        apply_events(
            &[make_group_removed(group, &[hashes[cut]], tier)],
            w1,
            indexer,
            &mut wb,
        );
        ref_h.group_removed(group, &[hashes[cut]], tier);
        let shrunk = view.cap(&prefixes, n as u32, BLOCK_SIZE);
        assert_eq!(
            shrunk,
            ref_h.cap(&prefixes, n as u32, BLOCK_SIZE),
            "seed={seed}: post-restart cap"
        );
        assert!(
            shrunk.depth < n as u32 && shrunk.by == Some(group),
            "seed={seed}: post-restart removal must shrink cap (got {shrunk:?})"
        );
        restart_groups_hit |= 1u32 << group;
        restart_host_shrunk += u64::from(tier == IndexedTier::Host);
        restart_depth_lost += u64::from(n as u32 - shrunk.depth);
        apply_events(&[clear_event()], w1, indexer, &mut wb);
        assert_eq!(
            (indexer.current_size(), indexer.chain.entry_count()),
            (0, 0)
        );
    }

    assert!(coupled_caps > 100 && part_a_evicted_groups > 100);
    assert!(restart_groups_hit == 0b1110 && restart_host_shrunk > 10 && restart_depth_lost > 60);
}
