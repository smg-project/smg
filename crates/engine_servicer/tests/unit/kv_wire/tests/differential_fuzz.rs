use std::collections::{BTreeMap, BTreeSet};

use smg_grpc_client::common_proto::{
    self as common, kv_block_extra_key, kv_cache_event, KvCacheTier,
};

use super::super::*;
use crate::{
    engine_hash::{self, Digest32, EngineHash, VllmExtraKey},
    kv_state::{LiveState, RankCut, Snapshot, SnapshotChunks, COPIES_CAP},
};

const BLOCK_SIZE: usize = 4;
const RANKS: usize = 2;
const MAIN_LANE: u32 = 0;

const LORAS: [&str; 2] = ["adapter-a", "adapter-b"];
const SALTS: [&str; 2] = ["salt-alpha", "salt-beta"];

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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RankTopology {
    SingleGroup,
    Hybrid,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct RefMainBlock {
    hash: i64,
    parent: Option<i64>,
    digest: Digest32,
    tokens: Vec<u32>,
    bigram_pairs: Option<Vec<(u32, u32)>>,
    copies: u32,
    lora_id: Option<i64>,
    lora_name: Option<String>,
    cache_salt: Option<String>,
    extra_keys: Option<Vec<ExtraKey>>,
    verifiable: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct RefGapParent {
    digest: Digest32,
    lora_name: Option<String>,
    cache_salt: Option<String>,
    verifiable: bool,
    is_bigram: bool,
}

impl RefGapParent {
    fn from_main(b: &RefMainBlock) -> Self {
        Self {
            digest: b.digest,
            lora_name: b.lora_name.clone(),
            cache_salt: b.cache_salt.clone(),
            verifiable: b.verifiable,
            is_bigram: b.bigram_pairs.is_some(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct RefGroupBlock {
    copies: u32,
    kind: String,
    window: Option<u32>,
}

struct GenGroupStore {
    wire: WireEvent,
    tier: i32,
    group: u32,
    kind: String,
    win: Option<u32>,
    hashes: Vec<i64>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct RefRank {
    main: BTreeMap<(i32, i64), RefMainBlock>,
    gap_parents: BTreeMap<(i32, i64), RefGapParent>,
    groups: BTreeMap<(i32, u32, i64), RefGroupBlock>,
    group_specs: BTreeMap<u32, (String, Option<u32>)>,
    suppressed_groups: BTreeSet<u32>,
    main_shown: bool,
}

fn merge_positive_window(primary: Option<u32>, fallback: Option<u32>) -> Option<u32> {
    primary
        .filter(|&w| w > 0)
        .or_else(|| fallback.filter(|&w| w > 0))
        .or(primary)
        .or(fallback)
}

#[derive(Default)]
struct RelayRef {
    ranks: [RefRank; RANKS],
}

impl RelayRef {
    fn summary(&self) -> (usize, u64, usize) {
        let mut entries = 0;
        let mut copies = 0u64;
        let mut ranks = 0;
        for r in &self.ranks {
            let n = r.main.len() + r.groups.len();
            entries += n;
            ranks += usize::from(n > 0);
            copies += r.main.values().map(|b| u64::from(b.copies)).sum::<u64>();
            copies += r.groups.values().map(|b| u64::from(b.copies)).sum::<u64>();
        }
        (entries, copies, ranks)
    }

    fn has_parent_digest(&self, rank: usize, parent: Option<i64>) -> bool {
        let Some(p) = parent else {
            return true;
        };
        let r = &self.ranks[rank];
        r.main.iter().any(|(&(_, h), m)| h == p && m.verifiable)
            || r.gap_parents
                .iter()
                .any(|(&(_, h), g)| h == p && g.verifiable)
    }

    fn expected_snap_view(
        &self,
        engine: EngineHash,
        topos: [RankTopology; RANKS],
    ) -> StateSnapView {
        let mut out = StateSnapView::new();
        for (rank, r) in self.ranks.iter().enumerate() {
            let dp = Some(rank as i32);
            let grouped =
                engine == EngineHash::VllmSha256Cbor || topos[rank] == RankTopology::Hybrid;
            for (&(tier, hash), b) in &r.main {
                let grp = (
                    grouped.then_some(0),
                    grouped.then(|| "full_attention".to_owned()),
                    None,
                );
                let ns = (b.lora_name.clone(), b.cache_salt.clone());
                out.insert(
                    (dp, tier, MAIN_LANE, hash),
                    snap_block(b.copies, b.tokens.clone(), ns, grp),
                );
            }
            for (&(tier, group, hash), g) in &r.groups {
                let grp = (Some(group), Some(g.kind.clone()), g.window);
                out.insert(
                    (dp, tier, group + 1, hash),
                    snap_block(g.copies, Vec::new(), (None, None), grp),
                );
            }
        }
        out
    }

    fn record_main(&mut self, rank: usize, tier: i32, block: RefMainBlock) {
        let r = &mut self.ranks[rank];
        r.main_shown = true;
        r.gap_parents.remove(&(tier, block.hash));
        match r.main.get_mut(&(tier, block.hash)) {
            Some(existing) => {
                existing.copies = existing.copies.saturating_add(1).min(COPIES_CAP);
                existing.verifiable |= block.verifiable;
            }
            None => {
                r.main.insert((tier, block.hash), block);
            }
        }
    }

    fn remove_main(&mut self, rank: usize, tier: i32, hash: i64) {
        let r = &mut self.ranks[rank];
        match r.main.get_mut(&(tier, hash)) {
            Some(b) if b.copies > 1 => b.copies -= 1,
            Some(_) => {
                if let Some(evicted) = r.main.remove(&(tier, hash)) {
                    if evicted.verifiable {
                        for (&(_, h), other) in &mut r.main {
                            if h == hash {
                                other.verifiable = true;
                            }
                        }
                    }
                }
            }
            None => _ = r.gap_parents.remove(&(tier, hash)),
        }
    }

    fn record_group(
        &mut self,
        rank: usize,
        tier: i32,
        group: u32,
        hash: i64,
        kind: &str,
        win: Option<u32>,
    ) {
        let r = &mut self.ranks[rank];
        r.suppressed_groups.remove(&group);
        let prev = r
            .group_specs
            .get(&group)
            .filter(|(k, _)| k == kind)
            .and_then(|(_, w)| *w);
        let merged = merge_positive_window(win, prev);
        r.group_specs.insert(group, (kind.to_owned(), merged));
        if let Some(g) = r.groups.get_mut(&(tier, group, hash)) {
            g.copies = g.copies.saturating_add(1).min(COPIES_CAP);
        } else {
            let b = RefGroupBlock {
                copies: 1,
                kind: kind.to_owned(),
                window: merged,
            };
            r.groups.insert((tier, group, hash), b);
        }
    }

    fn remove_group(&mut self, rank: usize, tier: i32, group: u32, hash: i64) {
        let r = &mut self.ranks[rank];
        if r.suppressed_groups.contains(&group) {
            return;
        }
        match r.groups.get_mut(&(tier, group, hash)) {
            Some(g) if g.copies > 1 => g.copies -= 1,
            Some(_) => _ = r.groups.remove(&(tier, group, hash)),
            None => {}
        }
    }

    fn clear_rank(&mut self, rank: usize) {
        let r = &mut self.ranks[rank];
        r.main.clear();
        r.gap_parents.clear();
        r.groups.clear();
        r.suppressed_groups.extend(r.group_specs.keys().copied());
    }

    fn expected_snap_rehash_checked(&self, engine: EngineHash) -> u64 {
        let mut total = 0u64;
        for r in &self.ranks {
            'blk: for (&(tier, _), b) in &r.main {
                let mut cur = Some(b);
                while let Some(blk) = cur {
                    let vllm_lora = engine == EngineHash::VllmSha256Cbor
                        && (blk.lora_name.is_some() || blk.lora_id.is_some());
                    if blk.bigram_pairs.is_some() || vllm_lora {
                        continue 'blk;
                    }
                    cur =
                        match blk.parent {
                            None => None,
                            Some(p) => match r.main.get(&(tier, p)).or_else(|| {
                                r.main.iter().find(|(&(_, h), _)| h == p).map(|(_, b)| b)
                            }) {
                                Some(pb) => Some(pb),
                                None => continue 'blk,
                            },
                        };
                }
                total += u64::from(b.copies);
            }
        }
        total
    }

    fn clear_gap_rank(&mut self, rank: usize) {
        let r = &mut self.ranks[rank];
        for ((tier, hash), b) in std::mem::take(&mut r.main) {
            r.gap_parents
                .insert((tier, hash), RefGapParent::from_main(&b));
        }
        r.groups.clear();
        r.suppressed_groups.extend(r.group_specs.keys().copied());
    }
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct BlockSnapView {
    copies: u32,
    block_size: i32,
    tokens: Vec<u32>,
    lora_name: Option<String>,
    cache_salt: Option<String>,
    group_idx: Option<u32>,
    spec_kind: Option<String>,
    sliding_window: Option<u32>,
}

type StateSnapView = BTreeMap<(Option<i32>, i32, u32, i64), BlockSnapView>;

fn snap_block(
    copies: u32,
    tokens: Vec<u32>,
    ns: (Option<String>, Option<String>),
    grp: (Option<u32>, Option<String>, Option<u32>),
) -> BlockSnapView {
    BlockSnapView {
        copies,
        block_size: BLOCK_SIZE as i32,
        tokens,
        lora_name: ns.0,
        cache_salt: ns.1,
        group_idx: grp.0,
        spec_kind: grp.1,
        sliding_window: grp.2,
    }
}

fn replay_chunks(chunks: &[common::KvEventBatch]) -> LiveState {
    let mut replayed = LiveState::new();
    for c in chunks {
        replayed.apply(c);
    }
    replayed
}

fn snapshot_view(snap: &Snapshot) -> StateSnapView {
    let mut out = StateSnapView::new();
    for (rank, entries) in &snap.ranks {
        for e in entries {
            let b = &e.block;
            let key = (*rank, b.tier, b.lane, b.hash);
            let ns = (b.tail.lora_name.clone(), b.tail.cache_salt.clone());
            let grp = (
                b.tail.group_idx,
                b.tail.kv_cache_spec_kind.clone(),
                b.tail.kv_cache_spec_sliding_window,
            );
            let mut v = snap_block(e.copies, b.tokens.to_vec(), ns, grp);
            v.block_size = b.block_size;
            assert!(out.insert(key, v).is_none(), "duplicate key {key:?}");
        }
    }
    out
}

fn filter_rank(view: &StateSnapView, target: Option<i32>) -> StateSnapView {
    view.iter()
        .filter(|((r, _, _, _), _)| *r == target)
        .map(|(k, v)| (*k, v.clone()))
        .collect()
}

fn rank_snapshot_view(snap: &Snapshot, target: Option<i32>) -> StateSnapView {
    filter_rank(&snapshot_view(snap), target)
}

type EmittedExtra = (Option<i64>, Option<i64>, Option<i32>, Vec<String>);
type EmittedChunkMap = BTreeMap<(Option<i32>, i32, Option<u32>, i64), Vec<EmittedExtra>>;

fn emitted_chunk_view(chunks: &[common::KvEventBatch]) -> EmittedChunkMap {
    let mut out: EmittedChunkMap = BTreeMap::new();
    for chunk in chunks {
        for ev in &chunk.events {
            let Some(kv_cache_event::Data::Stored(s)) = &ev.data else {
                continue;
            };
            let tier = s.tier.unwrap_or(KvCacheTier::Device as i32);
            let mut parent = s.parent_block_hash;
            for b in &s.blocks {
                let keys = b
                    .extra_keys
                    .iter()
                    .map(|k| format!("{:?}", k.key))
                    .collect();
                out.entry((chunk.dp_rank, tier, s.group_idx, b.block_hash))
                    .or_default()
                    .push((parent, b.lora_id, b.cache_level, keys));
                parent = Some(b.block_hash);
            }
        }
    }
    for rows in out.values_mut() {
        rows.sort();
    }
    out
}

fn engine_for(seed: u64) -> EngineHash {
    if seed.is_multiple_of(2) {
        EngineHash::VllmSha256Cbor
    } else {
        EngineHash::Sglang
    }
}

fn medium_for(engine: EngineHash, tier: KvCacheTier) -> &'static str {
    match (engine, tier) {
        (EngineHash::Sglang, KvCacheTier::Host) => "CPU_PINNED",
        (EngineHash::VllmSha256Cbor, KvCacheTier::Host) => "CPU",
        _ => "GPU",
    }
}

fn main_tail(engine: EngineHash, topo: RankTopology, tier: KvCacheTier) -> EventTail {
    let with_group = engine == EngineHash::VllmSha256Cbor || topo == RankTopology::Hybrid;
    EventTail {
        medium: Some(medium_for(engine, tier).into()),
        group_idx: with_group.then_some(0),
        kv_cache_spec_kind: with_group.then(|| "full_attention".into()),
        ..EventTail::default()
    }
}

fn group_tail(
    engine: EngineHash,
    tier: KvCacheTier,
    group: u32,
    kind: Option<&'static str>,
    win: Option<u32>,
) -> EventTail {
    EventTail {
        medium: Some(medium_for(engine, tier).into()),
        group_idx: Some(group),
        kv_cache_spec_kind: kind.map(Into::into),
        kv_cache_spec_sliding_window: win,
        ..EventTail::default()
    }
}

fn flip_tier(tier_i: i32, wrong: bool) -> KvCacheTier {
    let is_host = (tier_i == KvCacheTier::Host as i32) ^ wrong;
    if is_host {
        KvCacheTier::Host
    } else {
        KvCacheTier::Device
    }
}

fn wire_removed(hash: i64, tail: EventTail) -> WireEvent {
    WireEvent::BlockRemoved(WireRemoved {
        block_hashes: vec![BlockHash(hash)],
        tail,
    })
}

fn stored_with_ns(
    hashes: Vec<i64>,
    parent: Option<i64>,
    tokens: Vec<u32>,
    lora: (Option<i64>, Option<String>),
    cache_salt: Option<String>,
    tail: EventTail,
) -> WireEvent {
    WireEvent::BlockStored(WireStored {
        block_hashes: hashes.into_iter().map(BlockHash).collect(),
        parent_block_hash: parent.map(BlockHash),
        token_ids: WireTokens::Ids(tokens),
        block_size: BLOCK_SIZE as i64,
        lora_id: lora.0,
        lora_name: lora.1,
        cache_salt,
        extra_keys: None,
        tail,
    })
}

fn simple_stored(
    hashes: Vec<i64>,
    parent: Option<i64>,
    tokens: Vec<u32>,
    tail: EventTail,
) -> WireEvent {
    stored_with_ns(hashes, parent, tokens, (None, None), None, tail)
}

fn norm_one(
    norm: &mut Normalizer,
    seq: u64,
    dp_rank: i32,
    ev: WireEvent,
    eid: &mut u64,
) -> common::KvEventBatch {
    let wb = WireBatch {
        ts: seq as f64,
        events: vec![ev],
        dp_rank: Some(dp_rank),
    };
    norm.normalize_batch(wb, seq, eid)
}

fn hash_block(
    engine: EngineHash,
    prior: Option<&Digest32>,
    tokens: &[u32],
    bigram_words: Option<&[u32]>,
    vllm_keys_opt: Option<&[VllmExtraKey]>,
) -> (Digest32, i64) {
    match engine {
        EngineHash::Sglang => {
            let digest = engine_hash::sglang_page(prior, bigram_words.unwrap_or(tokens));
            (digest, engine_hash::sglang_event_int(&digest))
        }
        EngineHash::VllmSha256Cbor => {
            let digest = engine_hash::vllm_block(prior, tokens, vllm_keys_opt);
            (digest, engine_hash::vllm_event_int(&digest))
        }
    }
}

fn vllm_extra_keys(keys: &[ExtraKey], index: usize) -> Option<Vec<VllmExtraKey>> {
    if keys.is_empty() {
        return None;
    }
    let mut out = Vec::with_capacity(keys.len());
    for key in keys {
        match key {
            ExtraKey::Text(s) if index == 0 => out.push(VllmExtraKey::CacheSalt(s.clone())),
            ExtraKey::Multimodal { identifier, offset } => out.push(VllmExtraKey::Mm {
                identifier: identifier.clone(),
                offset: *offset,
            }),
            ExtraKey::Blob(b) => out.push(VllmExtraKey::PromptEmbeds(b.clone())),
            _ => return None,
        }
    }
    Some(out)
}

#[derive(Default)]
struct RelayCoverage {
    vllm_checked: u64,
    sglang_checked: u64,
    host_stores: u64,
    host_removals: u64,
    wrong_tier_removals: u64,
    dup_stores: u64,
    capped_stores: u64,
    lora_stores: u64,
    salt_stores: u64,
    extra_key_stores: u64,
    bigram_stores: u64,
    window_group_stores: u64,
    mamba_group_stores: u64,
    kindless_group_stores: u64,
    group_removals: u64,
    clears: u64,
    gap_clears: u64,
    post_gap_extends: u64,
    post_gap_checked: u64,
    suppressed_group_drops: u64,
    snap_rehash_checked: u64,
    vllm_eviction_drained_copies: u64,
    sglang_eviction_drained_copies: u64,
    clear_drained_copies: u64,
    foreign_or_remote_drops: u64,
    stepped_snapshots: u64,
    abandoned_snapshots: u64,
}

struct RelayHarness {
    rng: Rng,
    engine: EngineHash,
    topos: [RankTopology; RANKS],
    next_tok: u32,
    normalizer: Normalizer,
    state: LiveState,
    model: RelayRef,
    seq: u64,
    event_id: u64,
    cuts: BTreeMap<Option<i32>, RankCut>,
    trace: Vec<String>,
}

#[derive(Default)]
struct StepExpect {
    ns: Vec<(i32, i64, Option<String>, Option<String>)>,
    checked: u64,
    suppressed_drops: u64,
}

impl RelayHarness {
    fn new(seed: u64, engine: EngineHash) -> Self {
        let mut rng = Rng::new(seed);
        let topos = [(); RANKS].map(|()| {
            if rng.chance(60) {
                RankTopology::Hybrid
            } else {
                RankTopology::SingleGroup
            }
        });
        Self {
            rng,
            engine,
            topos,
            next_tok: 1,
            normalizer: Normalizer::with_hash_check(engine),
            state: LiveState::new(),
            model: RelayRef::default(),
            seq: 0,
            event_id: 0,
            cuts: BTreeMap::new(),
            trace: Vec::new(),
        }
    }

    fn pick_tier(&mut self) -> KvCacheTier {
        if self.rng.chance(35) {
            KvCacheTier::Host
        } else {
            KvCacheTier::Device
        }
    }

    fn pick_chain_parent(
        &mut self,
        rank: usize,
        tier_i: i32,
    ) -> (Option<(i64, RefGapParent)>, bool) {
        let r = &self.model.ranks[rank];
        let gap: Vec<(i64, RefGapParent)> = r
            .gap_parents
            .iter()
            .filter(|((t, _), _)| *t == tier_i)
            .map(|((_, h), p)| (*h, p.clone()))
            .collect();
        if !gap.is_empty() && self.rng.chance(55) {
            return (Some(gap[self.rng.below(gap.len())].clone()), true);
        }
        let live: Vec<(i64, RefGapParent)> = r
            .main
            .iter()
            .filter(|((t, _), _)| *t == tier_i)
            .map(|((_, h), b)| (*h, RefGapParent::from_main(b)))
            .collect();
        if !live.is_empty() && self.rng.chance(60) {
            return (Some(live[self.rng.below(live.len())].clone()), false);
        }
        (None, false)
    }

    fn gen_main_chain(
        &mut self,
        rank: usize,
        tier: KvCacheTier,
        cov: &mut RelayCoverage,
    ) -> (WireEvent, Vec<RefMainBlock>, u64) {
        let (picked, from_gap) = self.pick_chain_parent(rank, tier as i32);
        if from_gap {
            cov.post_gap_extends += 1;
        }
        let parent_hash = picked.as_ref().map(|(h, _)| *h);
        let mut prior_digest = picked.as_ref().map(|(_, p)| p.digest);
        let parent_is_bigram = picked.as_ref().is_some_and(|(_, p)| p.is_bigram);

        let (mut wire_lora_id, mut wire_lora_name, mut wire_salt) = (None, None, None);
        let mut wire_extra_keys: Option<Vec<Option<Vec<ExtraKey>>>> = None;
        let (eff_lora, eff_salt, verifiable) = if let Some((_, p)) = picked {
            if self.rng.chance(25) {
                wire_lora_name.clone_from(&p.lora_name);
                wire_salt.clone_from(&p.cache_salt);
            }
            if p.lora_name.is_some() {
                wire_lora_id = Some(1);
            }
            (p.lora_name, p.cache_salt, p.verifiable)
        } else {
            let lora = self
                .rng
                .chance(30)
                .then(|| LORAS[self.rng.below(2)].to_owned());
            let salt = self
                .rng
                .chance(40)
                .then(|| SALTS[self.rng.below(2)].to_owned());
            if let Some(ref l) = lora {
                wire_lora_name = Some(l.clone());
                wire_lora_id = Some(if l == LORAS[0] { 1 } else { 2 });
                cov.lora_stores += 1;
            }
            let is_vllm = self.engine == EngineHash::VllmSha256Cbor;
            if let Some(ref s) = salt {
                cov.salt_stores += 1;
                if is_vllm && lora.is_none() && self.rng.chance(50) {
                    let mut k0 = vec![ExtraKey::Text(s.clone())];
                    if self.rng.chance(45) {
                        k0.push(ExtraKey::Multimodal {
                            identifier: "img-0".to_owned(),
                            offset: 0,
                        });
                    }
                    wire_extra_keys = Some(vec![Some(k0)]);
                    cov.extra_key_stores += 1;
                } else {
                    wire_salt = Some(s.clone());
                }
            } else if is_vllm && lora.is_none() && self.rng.chance(35) {
                wire_extra_keys = Some(vec![Some(vec![ExtraKey::Blob(vec![0xAA, 0xBB, 0xCC])])]);
                cov.extra_key_stores += 1;
            }
            if !is_vllm {
                prior_digest = salt.as_deref().map(engine_hash::sglang_salt_seed);
            }
            let ver = !is_vllm || lora.is_none();
            (lora, salt, ver)
        };

        let len = self.rng.range(1, 3);
        let use_bigrams = self.engine == EngineHash::Sglang
            && (parent_hash.is_none() || parent_is_bigram)
            && self.rng.chance(25);
        cov.bigram_stores += u64::from(use_bigrams);
        let checked = if verifiable { len as u64 } else { 0 };
        if from_gap {
            cov.post_gap_checked += checked;
        }
        if let Some(ref mut kv) = wire_extra_keys {
            while kv.len() < len {
                let off = kv.len() as i64;
                kv.push(self.rng.chance(35).then(|| {
                    vec![ExtraKey::Multimodal {
                        identifier: "img-1".to_owned(),
                        offset: off,
                    }]
                }));
            }
        }
        let (mut hashes, mut all_toks, mut all_bi, mut created) = (vec![], vec![], vec![], vec![]);
        let mut cur_parent = parent_hash;
        for idx in 0..len {
            let toks = next_tokens(&mut self.next_tok);
            let pairs = use_bigrams.then(|| toks.iter().map(|&t| (t, t + 1)).collect::<Vec<_>>());
            let words = pairs
                .as_ref()
                .map(|p| p.iter().flat_map(|&(a, b)| [a, b]).collect::<Vec<_>>());
            let bkeys = wire_extra_keys
                .as_ref()
                .and_then(|v| v.get(idx))
                .and_then(Option::as_deref);
            let vk = bkeys.and_then(|k| vllm_extra_keys(k, idx));
            let (digest, hash) = hash_block(
                self.engine,
                prior_digest.as_ref(),
                &toks,
                words.as_deref(),
                vk.as_deref(),
            );
            hashes.push(BlockHash(hash));
            all_toks.extend_from_slice(&toks);
            if let Some(ref p) = pairs {
                all_bi.extend_from_slice(p);
            }
            created.push(RefMainBlock {
                hash,
                parent: cur_parent,
                digest,
                tokens: toks,
                bigram_pairs: pairs,
                copies: 1,
                lora_id: wire_lora_id,
                lora_name: eff_lora.clone(),
                cache_salt: eff_salt.clone(),
                extra_keys: bkeys.map(<[ExtraKey]>::to_vec),
                verifiable,
            });
            prior_digest = Some(digest);
            cur_parent = Some(hash);
        }
        cov.host_stores += u64::from(tier == KvCacheTier::Host);
        let token_ids = if use_bigrams {
            WireTokens::Bigrams(all_bi)
        } else {
            WireTokens::Ids(all_toks)
        };
        let wire = WireEvent::BlockStored(WireStored {
            block_hashes: hashes,
            parent_block_hash: parent_hash.map(BlockHash),
            token_ids,
            block_size: BLOCK_SIZE as i64,
            lora_id: wire_lora_id,
            lora_name: wire_lora_name,
            cache_salt: wire_salt,
            extra_keys: wire_extra_keys,
            tail: main_tail(self.engine, self.topos[rank], tier),
        });
        (wire, created, checked)
    }

    fn gen_dup_or_offload(
        &mut self,
        rank: usize,
        cov: &mut RelayCoverage,
    ) -> Option<(Vec<WireEvent>, i32, RefMainBlock, u64)> {
        let cands: Vec<(i32, RefMainBlock)> = self.model.ranks[rank]
            .main
            .iter()
            .map(|(&(t, _), b)| (t, b.clone()))
            .collect();
        if cands.is_empty() {
            return None;
        }
        let (src_t, b) = cands[self.rng.below(cands.len())].clone();
        let offload = src_t == KvCacheTier::Device as i32 && self.rng.chance(30);
        let dst = if offload || src_t == KvCacheTier::Host as i32 {
            KvCacheTier::Host
        } else {
            KvCacheTier::Device
        };
        let extra = b.extra_keys.clone().map(|k| vec![Some(k)]);
        let has_txt = extra
            .as_ref()
            .and_then(|v| v[0].as_ref())
            .is_some_and(|ks| ks.iter().any(|k| matches!(k, ExtraKey::Text(_))));
        let wire_salt = (!(self.engine == EngineHash::VllmSha256Cbor && has_txt))
            .then(|| b.cache_salt.clone())
            .flatten();
        let token_ids = match &b.bigram_pairs {
            Some(p) => WireTokens::Bigrams(p.clone()),
            None => WireTokens::Ids(b.tokens.clone()),
        };
        let wire = WireEvent::BlockStored(WireStored {
            block_hashes: vec![BlockHash(b.hash)],
            parent_block_hash: b.parent.map(BlockHash),
            token_ids,
            block_size: BLOCK_SIZE as i64,
            lora_id: b.lora_id,
            lora_name: b.lora_name.clone(),
            cache_salt: wire_salt,
            extra_keys: extra,
            tail: main_tail(self.engine, self.topos[rank], dst),
        });
        let reps = if !offload && self.rng.chance(15) {
            (COPIES_CAP as usize).saturating_sub(b.copies as usize) + 2
        } else {
            1
        };
        let mut cur = if offload { 0 } else { b.copies };
        for _ in 0..reps {
            if offload {
                cov.host_stores += 1;
            } else {
                cov.dup_stores += 1;
                cov.capped_stores += u64::from(cur >= COPIES_CAP);
            }
            cur = cur.saturating_add(1).min(COPIES_CAP);
        }
        let dst_i = dst as i32;
        let chk1 = (self.engine == EngineHash::Sglang
            || (b.lora_name.is_none() && b.lora_id.is_none()))
            && self.model.has_parent_digest(rank, b.parent);
        let checked = if chk1 { reps as u64 } else { 0 };
        let mut ref_b = b;
        (ref_b.copies, ref_b.verifiable) = (1, chk1);
        Some((vec![wire; reps], dst_i, ref_b, checked))
    }

    fn gen_group_store(&mut self, rank: usize, cov: &mut RelayCoverage) -> Option<GenGroupStore> {
        if self.topos[rank] != RankTopology::Hybrid || !self.model.ranks[rank].main_shown {
            return None;
        }
        let group = if self.rng.chance(55) { 1u32 } else { 2u32 };
        let (kind, win) = if group == 1 {
            cov.window_group_stores += 1;
            (
                "sliding_window",
                Some(if self.rng.chance(50) { 16 } else { 32 }),
            )
        } else {
            cov.mamba_group_stores += 1;
            ("mamba", None)
        };
        let tier = self.pick_tier();
        let tier_i = tier as i32;
        let mh: Vec<i64> = self.model.ranks[rank]
            .main
            .keys()
            .filter(|(t, _)| *t == tier_i)
            .map(|(_, h)| *h)
            .collect();
        let mut hashes = Vec::new();
        for _ in 0..self.rng.range(1, 2) {
            let h = if !mh.is_empty() && self.rng.chance(75) {
                mh[self.rng.below(mh.len())]
            } else {
                self.next_tok += 1;
                900_000 + i64::from(self.next_tok)
            };
            if !hashes.contains(&h) {
                hashes.push(h);
            }
        }
        let omit = self.model.ranks[rank].group_specs.contains_key(&group) && self.rng.chance(30);
        cov.kindless_group_stores += u64::from(omit);
        let eff_win = if omit {
            self.model.ranks[rank]
                .group_specs
                .get(&group)
                .and_then(|(_, w)| *w)
        } else {
            win
        };
        let tail = group_tail(
            self.engine,
            tier,
            group,
            (!omit).then_some(kind),
            (!omit).then_some(win).flatten(),
        );
        let wire = simple_stored(hashes.clone(), None, Vec::new(), tail);
        Some(GenGroupStore {
            wire,
            tier: tier_i,
            group,
            kind: kind.to_owned(),
            win: eff_win,
            hashes,
        })
    }

    fn stage_main(
        &mut self,
        rank: usize,
        tier_i: i32,
        blocks: Vec<RefMainBlock>,
        expect: &mut StepExpect,
    ) {
        for b in blocks {
            expect
                .ns
                .push((tier_i, b.hash, b.lora_name.clone(), b.cache_salt.clone()));
            self.model.record_main(rank, tier_i, b);
        }
    }

    fn apply_batch_and_check(
        &mut self,
        rank: usize,
        events: Vec<WireEvent>,
        expect: &StepExpect,
        seed: u64,
        step: usize,
    ) {
        let other = 1 - rank;
        let other_before = rank_snapshot_view(&self.state.snapshot(), Some(other as i32));
        let chk0 = self.normalizer.counts().hash_checked;
        let sup0 = self
            .normalizer
            .counts()
            .dropped(DropReason::NonMainAttentionGroup);
        self.seq += 1;
        let seq = self.seq;
        let wb = WireBatch {
            ts: 1_700_000_000.0 + seq as f64,
            events,
            dp_rank: Some(rank as i32),
        };
        let normalized = self.normalizer.normalize_batch(wb, seq, &mut self.event_id);
        let tr = || self.trace.join("\n");
        let got_chk = self.normalizer.counts().hash_checked - chk0;
        let got_sup = self
            .normalizer
            .counts()
            .dropped(DropReason::NonMainAttentionGroup)
            - sup0;
        assert_eq!(
            (got_chk, got_sup),
            (expect.checked, expect.suppressed_drops),
            "seed={seed} step={step}: checked/suppressed delta\n{}",
            tr()
        );
        self.cuts.insert(
            Some(rank as i32),
            RankCut {
                through: seq,
                unknown_before: 0,
            },
        );
        if !expect.ns.is_empty() {
            let mut got = Vec::new();
            for ev in &normalized.events {
                if let Some(kv_cache_event::Data::Stored(s)) = &ev.data {
                    if s.blocks.iter().all(|b| !b.token_ids.is_empty()) {
                        let tier = s.tier.unwrap_or(KvCacheTier::Device as i32);
                        for b in &s.blocks {
                            got.push((
                                tier,
                                b.block_hash,
                                s.lora_name.clone(),
                                s.cache_salt.clone(),
                            ));
                        }
                    }
                }
            }
            assert_eq!(got, expect.ns, "seed={seed} step={step}: ns\n{}", tr());
        }
        self.state.apply(&normalized);
        let snap_after = snapshot_view(&self.state.snapshot());
        assert_eq!(
            filter_rank(&snap_after, Some(other as i32)),
            other_before,
            "seed={seed} step={step}: rank {rank} mutated {other}\n{}",
            tr()
        );
        assert_eq!(
            snap_after,
            self.model.expected_snap_view(self.engine, self.topos),
            "seed={seed} step={step}: LiveState vs RelayRef\n{}",
            tr()
        );
        self.assert_parity(seed, step);
    }

    fn assert_parity(&self, seed: u64, step: usize) {
        let tr = || self.trace.join("\n");
        let got = (
            self.normalizer.counts().hash_mismatch,
            self.state.entries(),
            self.state.blocks(),
            self.state.ranks(),
        );
        let (e, bl, rk) = self.model.summary();
        let want = (0, e, bl, rk);
        assert_eq!(got, want, "seed={seed} step={step}: summary\n{}", tr());
        for (rank, r) in self.model.ranks.iter().enumerate() {
            let dp = Some(rank as i32);
            for (&(tier_i, hash), b) in &r.main {
                let tier = KvCacheTier::try_from(tier_i).expect("tier");
                assert_eq!(
                    self.state.copies(dp, tier, hash),
                    b.copies,
                    "seed={seed} step={step}"
                );
            }
            for (&(tier_i, group, hash), b) in &r.groups {
                let tier = KvCacheTier::try_from(tier_i).expect("tier");
                assert_eq!(
                    self.state.group_copies(dp, tier, group, hash),
                    b.copies,
                    "seed={seed} step={step}"
                );
            }
        }
    }

    fn run_step(&mut self, seed: u64, step: usize, cov: &mut RelayCoverage) {
        let rank = self.rng.below(RANKS);
        let roll = self.rng.below(100);
        if roll < 6 {
            self.trace
                .push(format!("step {step}: gap_clear rank={rank}"));
            self.normalizer.clear_gap_blocks(Some(rank as i32));
            self.state.clear_rank(Some(rank as i32));
            self.model.clear_gap_rank(rank);
            cov.gap_clears += 1;
            self.assert_parity(seed, step);
            return;
        }
        if roll < 13 {
            self.trace.push(format!("step {step}: clear rank={rank}"));
            self.model.clear_rank(rank);
            cov.clears += 1;
            let mut evs = vec![WireEvent::AllBlocksCleared { ownership: None }];
            let mut expect = StepExpect::default();
            if self.rng.chance(40) {
                let tier = self.pick_tier();
                let (wire, created, checked) = self.gen_main_chain(rank, tier, cov);
                expect.checked = checked;
                self.stage_main(rank, tier as i32, created, &mut expect);
                evs.push(wire);
            }
            self.apply_batch_and_check(rank, evs, &expect, seed, step);
            return;
        }

        let mut events = Vec::new();
        let mut expect = StepExpect::default();
        if roll < 48 || self.model.ranks[rank].main.is_empty() {
            let tier = self.pick_tier();
            let (wire, created, checked) = self.gen_main_chain(rank, tier, cov);
            expect.checked = checked;
            self.trace.push(format!(
                "step {step}: store rank={rank} tier={tier:?} n={}",
                created.len()
            ));
            self.stage_main(rank, tier as i32, created, &mut expect);
            if self.topos[rank] == RankTopology::Hybrid && self.rng.chance(45) {
                let group = if self.rng.chance(55) { 1u32 } else { 2u32 };
                let (kind, win) = if group == 1 {
                    cov.window_group_stores += 1;
                    ("sliding_window", Some(16))
                } else {
                    cov.mamba_group_stores += 1;
                    ("mamba", None)
                };
                let gh = expect.ns[0].1;
                let gwire = simple_stored(
                    vec![gh],
                    None,
                    Vec::new(),
                    group_tail(self.engine, tier, group, Some(kind), win),
                );
                self.model
                    .record_group(rank, tier as i32, group, gh, kind, win);
                if self.rng.chance(50) {
                    events.push(gwire);
                    events.push(wire);
                } else {
                    events.push(wire);
                    events.push(gwire);
                }
            } else {
                events.push(wire);
            }
        } else if roll < 64 {
            if let Some((evs, dst_tier, b, checked)) = self.gen_dup_or_offload(rank, cov) {
                expect.checked = checked;
                self.trace.push(format!(
                    "step {step}: dup/offload rank={rank} tier={dst_tier} x{}",
                    evs.len()
                ));
                for _ in 0..evs.len() {
                    expect
                        .ns
                        .push((dst_tier, b.hash, b.lora_name.clone(), b.cache_salt.clone()));
                    self.model.record_main(rank, dst_tier, b.clone());
                }
                events.extend(evs);
            }
        } else if roll < 78 {
            self.push_main_removal(rank, step, cov, &mut events);
        } else if roll < 89 {
            if let Some(gs) = self.gen_group_store(rank, cov) {
                self.trace.push(format!(
                    "step {step}: group_store rank={rank} tier={} g={}",
                    gs.tier, gs.group
                ));
                for h in gs.hashes {
                    self.model
                        .record_group(rank, gs.tier, gs.group, h, &gs.kind, gs.win);
                }
                events.push(gs.wire);
            } else {
                self.push_main_removal(rank, step, cov, &mut events);
            }
        } else if roll < 96 {
            expect.suppressed_drops = self.push_group_removal(rank, step, cov, &mut events);
        } else {
            self.push_dropped_event(rank, step, cov, &mut events);
        }

        if !events.is_empty() {
            self.apply_batch_and_check(rank, events, &expect, seed, step);
        }
    }

    fn push_main_removal(
        &mut self,
        rank: usize,
        step: usize,
        cov: &mut RelayCoverage,
        events: &mut Vec<WireEvent>,
    ) {
        let keys: Vec<(i32, i64)> = self.model.ranks[rank].main.keys().copied().collect();
        if keys.is_empty() {
            return;
        }
        let (tier_i, hash) = keys[self.rng.below(keys.len())];
        let wrong = self.rng.chance(25);
        let rm_tier = flip_tier(tier_i, wrong);
        if wrong {
            cov.wrong_tier_removals += 1;
        } else if rm_tier == KvCacheTier::Host {
            cov.host_removals += 1;
        }
        self.trace.push(format!(
            "step {step}: rm_main rank={rank} tier={rm_tier:?} hash={hash}"
        ));
        self.model.remove_main(rank, rm_tier as i32, hash);
        let mut tail = main_tail(self.engine, self.topos[rank], rm_tier);
        tail.kv_cache_spec_kind = None;
        events.push(wire_removed(hash, tail));
    }

    fn push_group_removal(
        &mut self,
        rank: usize,
        step: usize,
        cov: &mut RelayCoverage,
        events: &mut Vec<WireEvent>,
    ) -> u64 {
        let suppressed: Vec<u32> = self.model.ranks[rank]
            .suppressed_groups
            .iter()
            .copied()
            .collect();
        let keys: Vec<(i32, u32, i64)> = self.model.ranks[rank].groups.keys().copied().collect();
        if !suppressed.is_empty() && (keys.is_empty() || self.rng.chance(40)) {
            let group = suppressed[self.rng.below(suppressed.len())];
            let tier = self.pick_tier();
            let hash = 999_000 + step as i64;
            cov.suppressed_group_drops += 1;
            self.trace.push(format!(
                "step {step}: rm_suppressed rank={rank} tier={tier:?} g={group}"
            ));
            self.model.remove_group(rank, tier as i32, group, hash);
            events.push(wire_removed(
                hash,
                group_tail(self.engine, tier, group, None, None),
            ));
            return 1;
        }
        if keys.is_empty() {
            return 0;
        }
        let (tier_i, group, hash) = keys[self.rng.below(keys.len())];
        let wrong = self.rng.chance(25);
        let rm_tier = flip_tier(tier_i, wrong);
        if wrong {
            cov.wrong_tier_removals += 1;
        }
        cov.group_removals += 1;
        self.trace.push(format!(
            "step {step}: rm_group rank={rank} tier={rm_tier:?} g={group}"
        ));
        self.model.remove_group(rank, rm_tier as i32, group, hash);
        events.push(wire_removed(
            hash,
            group_tail(self.engine, rm_tier, group, None, None),
        ));
        0
    }

    fn push_dropped_event(
        &mut self,
        rank: usize,
        step: usize,
        cov: &mut RelayCoverage,
        events: &mut Vec<WireEvent>,
    ) {
        cov.foreign_or_remote_drops += 1;
        let ev = if self.rng.chance(50) {
            WireEvent::AllBlocksCleared {
                ownership: Some("kvcr".to_owned()),
            }
        } else {
            let tail = EventTail {
                medium: Some("GPU".into()),
                locality: Some("REMOTE".into()),
                ..EventTail::default()
            };
            simple_stored(vec![777_777], None, vec![1, 2, 3, 4], tail)
        };
        self.trace.push(format!("step {step}: drop rank={rank}"));
        events.push(ev);
    }

    fn verify_snapshot_replay(&self, seed: u64, cov: &mut RelayCoverage) {
        let snap = self.state.snapshot();
        let live_view = snapshot_view(&snap);
        let expected_view = self.model.expected_snap_view(self.engine, self.topos);
        assert_eq!(live_view, expected_view, "seed={seed}: live vs RelayRef");
        let chunks: Vec<common::KvEventBatch> =
            SnapshotChunks::new(snap, &self.cuts, 1_700_001_000.0).collect();
        assert!(!chunks.is_empty(), "seed={seed}: empty snapshot");
        let first = chunks[0].events.first().and_then(|e| e.data.as_ref());
        assert!(
            matches!(first, Some(kv_cache_event::Data::Cleared(_))),
            "seed={seed}: clear"
        );
        let count = chunks.len() as u32;
        for (idx, chunk) in chunks.iter().enumerate() {
            let m = chunk.snapshot.as_ref().expect("snapshot meta");
            assert_eq!(
                (m.index, m.count, m.blocks),
                (idx as u32, count, self.state.blocks())
            );
        }

        // Verify live ancestors precede their children on every rank's main lane.
        let mut live_main: BTreeMap<Option<i32>, BTreeSet<i64>> = BTreeMap::new();
        for &(rank, _, lane, hash) in live_view.keys() {
            if lane == MAIN_LANE {
                live_main.entry(rank).or_default().insert(hash);
            }
        }
        let mut seen: BTreeMap<Option<i32>, BTreeSet<i64>> = BTreeMap::new();
        let mut emitted_parents: BTreeMap<(i32, i32, i64), Option<i64>> = BTreeMap::new();
        for chunk in &chunks {
            let live_set = live_main.get(&chunk.dp_rank);
            let seen_set = seen.entry(chunk.dp_rank).or_default();
            for ev in &chunk.events {
                let Some(kv_cache_event::Data::Stored(s)) = &ev.data else {
                    continue;
                };
                if s.blocks.is_empty() || s.blocks.iter().any(|b| b.token_ids.is_empty()) {
                    continue;
                }
                let tier = s.tier.unwrap_or(KvCacheTier::Device as i32);
                let mut parent = s.parent_block_hash;
                for b in &s.blocks {
                    if parent.is_some_and(|p| live_set.is_some_and(|ls| ls.contains(&p))) {
                        let p = parent.expect("parent");
                        assert!(
                            seen_set.contains(&p),
                            "seed={seed}: child before parent {p}"
                        );
                    }
                    if let Some(rank) = chunk.dp_rank {
                        let key = (rank, tier, b.block_hash);
                        if let Some(&prev) = emitted_parents.get(&key) {
                            assert_eq!(prev, parent, "seed={seed}: copy parent drift for {key:?}");
                        } else {
                            emitted_parents.insert(key, parent);
                        }
                    }
                    seen_set.insert(b.block_hash);
                    parent = Some(b.block_hash);
                }
            }
        }
        let expected_parents: BTreeMap<(i32, i32, i64), Option<i64>> = self
            .model
            .ranks
            .iter()
            .enumerate()
            .flat_map(|(rank, r)| {
                r.main
                    .iter()
                    .map(move |(&(tier, hash), b)| ((rank as i32, tier, hash), b.parent))
            })
            .collect();
        assert_eq!(
            emitted_parents,
            expected_parents,
            "seed={seed}: emitted main parents vs RelayRef\n{}",
            self.trace.join("\n")
        );

        let replayed = replay_chunks(&chunks);
        let replayed_snap = replayed.snapshot();
        assert_eq!(
            snapshot_view(&replayed_snap),
            expected_view,
            "seed={seed}: replay vs ref"
        );
        assert_eq!(
            (replayed.entries(), replayed.blocks(), replayed.ranks()),
            (
                self.state.entries(),
                self.state.blocks(),
                self.state.ranks()
            ),
            "seed={seed}: replayed counters"
        );
        let replayed_chunks: Vec<_> =
            SnapshotChunks::new(replayed_snap, &self.cuts, 1_700_001_000.0).collect();
        assert_eq!(
            emitted_chunk_view(&replayed_chunks),
            emitted_chunk_view(&chunks),
            "seed={seed}: emitted block details"
        );

        let mut checker = Normalizer::with_hash_check(self.engine);
        let mut eid = 0u64;
        for chunk in &chunks {
            let wire_evs: Vec<WireEvent> = chunk
                .events
                .iter()
                .filter_map(|ev| match &ev.data {
                    Some(kv_cache_event::Data::Stored(s))
                        if s.blocks.iter().all(|b| !b.token_ids.is_empty()) =>
                    {
                        let tier = s.tier.unwrap_or(KvCacheTier::Device as i32);
                        let bigram = self.engine == EngineHash::Sglang
                            && chunk.dp_rank.is_some_and(|r| {
                                s.blocks.iter().any(|b| {
                                    self.model.ranks[r as usize]
                                        .main
                                        .get(&(tier, b.block_hash))
                                        .is_some_and(|m| m.bigram_pairs.is_some())
                                })
                            });
                        (!bigram).then(|| proto_stored_to_wire(s))
                    }
                    _ => None,
                })
                .collect();
            if !wire_evs.is_empty() {
                let wb = WireBatch {
                    ts: chunk.timestamp,
                    events: wire_evs,
                    dp_rank: chunk.dp_rank,
                };
                checker.normalize_batch(wb, chunk.sequence_number, &mut eid);
            }
        }
        let want_checked = self.model.expected_snap_rehash_checked(self.engine);
        assert_eq!(
            (
                checker.counts().hash_mismatch,
                checker.counts().hash_checked
            ),
            (0, want_checked),
            "seed={seed}: snapshot rehash counts\n{}",
            self.trace.join("\n")
        );
        cov.snap_rehash_checked += checker.counts().hash_checked;
    }

    fn drain_and_verify(&mut self, seed: u64, by_eviction: bool, cov: &mut RelayCoverage) {
        let expect = StepExpect::default();
        let live_before = self.state.blocks();
        if by_eviction {
            if self.engine == EngineHash::VllmSha256Cbor {
                cov.vllm_eviction_drained_copies += live_before;
            } else {
                cov.sglang_eviction_drained_copies += live_before;
            }
            for rank in 0..RANKS {
                let main_rm: Vec<_> = self.model.ranks[rank]
                    .main
                    .iter()
                    .map(|(&(t, h), b)| (t, h, b.copies))
                    .collect();
                let group_rm: Vec<_> = self.model.ranks[rank]
                    .groups
                    .iter()
                    .map(|(&(t, g, h), b)| (t, g, h, b.copies))
                    .collect();
                let mut evs = Vec::new();
                for (t_i, h, copies) in main_rm {
                    let mut tail = main_tail(
                        self.engine,
                        self.topos[rank],
                        KvCacheTier::try_from(t_i).expect("tier"),
                    );
                    tail.kv_cache_spec_kind = None;
                    for _ in 0..copies {
                        self.model.remove_main(rank, t_i, h);
                        evs.push(wire_removed(h, tail.clone()));
                    }
                }
                for (t_i, g, h, copies) in group_rm {
                    let tail = group_tail(
                        self.engine,
                        KvCacheTier::try_from(t_i).expect("tier"),
                        g,
                        None,
                        None,
                    );
                    for _ in 0..copies {
                        self.model.remove_group(rank, t_i, g, h);
                        evs.push(wire_removed(h, tail.clone()));
                    }
                }
                if !evs.is_empty() {
                    self.apply_batch_and_check(rank, evs, &expect, seed, 999);
                }
            }
        } else {
            cov.clear_drained_copies += live_before;
            for rank in 0..RANKS {
                self.model.clear_rank(rank);
                let evs = vec![WireEvent::AllBlocksCleared { ownership: None }];
                self.apply_batch_and_check(rank, evs, &expect, seed, 999);
            }
        }
        assert_eq!(
            (
                self.state.entries(),
                self.state.blocks(),
                self.state.ranks()
            ),
            (0, 0, 0)
        );
        assert!(
            snapshot_view(&self.state.snapshot()).is_empty(),
            "seed={seed}: drain"
        );
    }
}

fn proto_key_to_extra(k: &common::KvBlockExtraKey) -> Option<ExtraKey> {
    match k.key.as_ref()? {
        kv_block_extra_key::Key::Text(t) => Some(ExtraKey::Text(t.clone())),
        kv_block_extra_key::Key::Number(n) => Some(ExtraKey::Number(*n)),
        kv_block_extra_key::Key::Blob(v) => Some(ExtraKey::Blob(v.clone())),
        kv_block_extra_key::Key::Multimodal(m) => Some(ExtraKey::Multimodal {
            identifier: m.identifier.clone(),
            offset: m.offset,
        }),
    }
}

fn proto_stored_to_wire(s: &common::KvBlocksStored) -> WireEvent {
    let first = &s.blocks[0];
    let has_keys = s.blocks.iter().any(|b| !b.extra_keys.is_empty());
    let extra_keys = has_keys.then(|| {
        s.blocks
            .iter()
            .map(|b| {
                (!b.extra_keys.is_empty())
                    .then(|| b.extra_keys.iter().filter_map(proto_key_to_extra).collect())
            })
            .collect()
    });
    let toks = s
        .blocks
        .iter()
        .flat_map(|b| b.token_ids.iter().copied())
        .collect();
    WireEvent::BlockStored(WireStored {
        block_hashes: s.blocks.iter().map(|b| BlockHash(b.block_hash)).collect(),
        parent_block_hash: s.parent_block_hash.map(BlockHash),
        token_ids: WireTokens::Ids(toks),
        block_size: i64::from(first.block_size),
        lora_id: first.lora_id,
        lora_name: s.lora_name.clone(),
        cache_salt: s.cache_salt.clone(),
        extra_keys,
        tail: EventTail {
            medium: s.medium.clone().map(Into::into),
            group_idx: s.group_idx,
            kv_cache_spec_kind: s.kv_cache_spec_kind.clone().map(Into::into),
            kv_cache_spec_sliding_window: s.kv_cache_spec_sliding_window,
            locality: None,
            ownership: s.ownership.clone(),
            session_id: s.session_id.clone(),
            group_mask: s.group_mask,
        },
    })
}

#[test]
fn relay_differential_fuzz_vllm_and_sglang() {
    let mut cov = RelayCoverage::default();
    for seed in 0..600u64 {
        let engine = engine_for(seed);
        let mut h = RelayHarness::new(0xD1FF_0000 + seed, engine);
        let steps = h.rng.range(8, 20);
        let (cut_at, abandon) = (steps / 2, seed % 7 == 0);
        let (mut cut_expected, mut stepped) = (None, None);

        for step in 0..steps {
            h.run_step(seed, step, &mut cov);
            if step == cut_at {
                cut_expected = Some(snapshot_view(&h.state.snapshot()));
                stepped = Some(h.state.begin_snapshot());
            } else if let Some(ref mut copy) = stepped {
                if abandon && step == cut_at + 2 {
                    let _retired = h.state.abandon_snapshot(copy);
                    stepped = None;
                    cov.abandoned_snapshots += 1;
                } else {
                    let budget = h.rng.range(1, 5);
                    if h.state.copy_snapshot(copy, budget).0 {
                        let fin = stepped.take().expect("copy").finish();
                        assert_eq!(snapshot_view(&fin), cut_expected.clone().expect("cut"));
                        cov.stepped_snapshots += 1;
                    }
                }
            }
        }
        if let Some(mut copy) = stepped {
            while !h.state.copy_snapshot(&mut copy, 3).0 {}
            assert_eq!(snapshot_view(&copy.finish()), cut_expected.expect("cut"));
            cov.stepped_snapshots += 1;
        }
        assert_eq!(h.state.copies_in_flight(), 0, "seed={seed}: leaked copy");

        if engine == EngineHash::VllmSha256Cbor {
            cov.vllm_checked += h.normalizer.counts().hash_checked;
        } else {
            cov.sglang_checked += h.normalizer.counts().hash_checked;
        }
        h.verify_snapshot_replay(seed, &mut cov);
        h.drain_and_verify(seed, (seed / 2).is_multiple_of(2), &mut cov);
    }

    assert!(cov.vllm_checked > 500 && cov.sglang_checked > 500 && cov.snap_rehash_checked > 500);
    assert!(cov.host_stores > 100 && cov.host_removals > 20 && cov.wrong_tier_removals > 50);
    assert!(cov.dup_stores > 100 && cov.capped_stores > 10 && cov.bigram_stores > 50);
    assert!(cov.lora_stores > 100 && cov.salt_stores > 100 && cov.extra_key_stores > 50);
    assert!(cov.window_group_stores > 100 && cov.mamba_group_stores > 100);
    assert!(cov.kindless_group_stores > 20 && cov.group_removals > 50);
    assert!(cov.suppressed_group_drops > 20 && cov.foreign_or_remote_drops > 50);
    assert!(cov.clears > 100 && cov.gap_clears > 50);
    assert!(cov.post_gap_extends > 30 && cov.post_gap_checked > 30);
    assert!(cov.stepped_snapshots > 400 && cov.abandoned_snapshots > 40);
    assert!(cov.vllm_eviction_drained_copies > 200 && cov.sglang_eviction_drained_copies > 200);
    assert!(cov.clear_drained_copies > 200);
}

fn next_tokens(next_tok: &mut u32) -> Vec<u32> {
    (0..BLOCK_SIZE)
        .map(|_| {
            *next_tok += 1;
            *next_tok
        })
        .collect()
}

fn pick_tier_digest(
    rng: &mut Rng,
    map: &BTreeMap<(i32, i64), Digest32>,
    tier_i: i32,
) -> Option<(i64, Digest32)> {
    let cands: Vec<(i64, Digest32)> = map
        .iter()
        .filter(|((t, _), _)| *t == tier_i)
        .map(|((_, h), d)| (*h, *d))
        .collect();
    (!cands.is_empty()).then(|| cands[rng.below(cands.len())])
}

#[test]
fn relay_rank_isolation_fuzz() {
    let (mut child_stores, mut gap_child_stores) = (0u64, 0u64);
    for seed in 0..120u64 {
        let engine = engine_for(seed);
        let mut rng = Rng::new(0x1501_A7E0 + seed);
        let (mut iso_norm, mut iso_state) = (Normalizer::with_hash_check(engine), LiveState::new());
        let (mut mix_norm, mut mix_state) = (Normalizer::with_hash_check(engine), LiveState::new());
        let (mut iso_eid, mut mix_eid, mut seq, mut next_tok) = (0u64, 0u64, 0u64, 1u32);
        let (mut r0_live, mut r0_gap) = (BTreeMap::new(), BTreeMap::new());

        for step in 0..rng.range(10, 20) {
            seq += 1;
            if rng.chance(55) {
                let tier = if rng.chance(30) {
                    KvCacheTier::Host
                } else {
                    KvCacheTier::Device
                };
                let tier_i = tier as i32;
                if rng.chance(10) && !r0_live.is_empty() {
                    iso_norm.clear_gap_blocks(Some(0));
                    mix_norm.clear_gap_blocks(Some(0));
                    iso_state.clear_rank(Some(0));
                    mix_state.clear_rank(Some(0));
                    r0_gap.extend(std::mem::take(&mut r0_live));
                } else {
                    let ev = if !r0_live.is_empty() && rng.chance(20) {
                        let keys: Vec<(i32, i64)> = r0_live.keys().copied().collect();
                        let (t_i, h) = keys[rng.below(keys.len())];
                        r0_live.remove(&(t_i, h));
                        let rm_t = KvCacheTier::try_from(t_i).expect("tier");
                        wire_removed(h, group_tail(engine, rm_t, 0, None, None))
                    } else if rng.chance(8) {
                        r0_live.clear();
                        r0_gap.clear();
                        WireEvent::AllBlocksCleared { ownership: None }
                    } else {
                        let toks = next_tokens(&mut next_tok);
                        let (parent, prior, wire_lora, wire_salt) = if let Some((ph, pd)) =
                            pick_tier_digest(&mut rng, &r0_gap, tier_i).filter(|_| rng.chance(55))
                        {
                            gap_child_stores += 1;
                            child_stores += 1;
                            (Some(ph), Some(pd), None, None)
                        } else if let Some((ph, pd)) =
                            pick_tier_digest(&mut rng, &r0_live, tier_i).filter(|_| rng.chance(60))
                        {
                            child_stores += 1;
                            (Some(ph), Some(pd), None, None)
                        } else {
                            let l = rng.chance(30).then(|| LORAS[rng.below(2)].to_owned());
                            let s = rng.chance(45).then(|| SALTS[rng.below(2)].to_owned());
                            let pr = (engine == EngineHash::Sglang)
                                .then(|| s.as_deref().map(engine_hash::sglang_salt_seed))
                                .flatten();
                            (None, pr, l, s)
                        };
                        let (digest, hash) = hash_block(engine, prior.as_ref(), &toks, None, None);
                        r0_gap.remove(&(tier_i, hash));
                        r0_live.insert((tier_i, hash), digest);
                        stored_with_ns(
                            vec![hash],
                            parent,
                            toks,
                            (None, wire_lora),
                            wire_salt,
                            main_tail(engine, RankTopology::Hybrid, tier),
                        )
                    };
                    let (i0, m0, mm0) = (
                        iso_norm.counts().hash_checked,
                        mix_norm.counts().hash_checked,
                        mix_norm.counts().hash_mismatch,
                    );
                    let b_iso = norm_one(&mut iso_norm, seq, 0, ev.clone(), &mut iso_eid);
                    let b_mix = norm_one(&mut mix_norm, seq, 0, ev, &mut mix_eid);
                    let strip = |b: &common::KvEventBatch| -> Vec<_> {
                        b.events.iter().map(|e| e.data.clone()).collect()
                    };
                    assert_eq!(
                        strip(&b_mix),
                        strip(&b_iso),
                        "seed={seed} step={step}: leak"
                    );
                    assert_eq!(
                        (
                            iso_norm.counts().hash_mismatch,
                            mix_norm.counts().hash_mismatch,
                            mix_norm.counts().hash_checked - m0,
                        ),
                        (0, mm0, iso_norm.counts().hash_checked - i0),
                        "seed={seed} step={step}: rank 1 affected rank 0 hash checks"
                    );
                    iso_state.apply(&b_iso);
                    mix_state.apply(&b_mix);
                }
            } else {
                let all_r0: Vec<(i32, i64)> =
                    r0_live.keys().chain(r0_gap.keys()).copied().collect();
                let (t_i, h) = all_r0
                    .get(rng.below(all_r0.len().max(1)))
                    .copied()
                    .unwrap_or((KvCacheTier::Device as i32, 555));
                let c_tier = KvCacheTier::try_from(t_i).expect("tier");
                match rng.below(5) {
                    0 => {
                        mix_norm.clear_gap_blocks(Some(1));
                        mix_state.clear_rank(Some(1));
                    }
                    roll => {
                        let ns = (Some("adapter-r1".to_owned()), Some("salt-r1".to_owned()));
                        let ev = match roll {
                            1 => WireEvent::AllBlocksCleared { ownership: None },
                            2 => wire_removed(h, group_tail(engine, c_tier, 0, None, None)),
                            _ => {
                                let (toks, lid, tail) = if roll == 3 {
                                    let t = group_tail(
                                        engine,
                                        c_tier,
                                        0,
                                        Some("sliding_window"),
                                        Some(16),
                                    );
                                    (vec![9, 9, 9, 9], Some(7), t)
                                } else {
                                    (
                                        vec![8, 8, 8, 8],
                                        None,
                                        main_tail(engine, RankTopology::Hybrid, c_tier),
                                    )
                                };
                                stored_with_ns(vec![h], None, toks, (lid, ns.0), ns.1, tail)
                            }
                        };
                        let b = norm_one(&mut mix_norm, seq, 1, ev, &mut mix_eid);
                        mix_state.apply(&b);
                    }
                }
            }
            let got = rank_snapshot_view(&mix_state.snapshot(), Some(0));
            let want = rank_snapshot_view(&iso_state.snapshot(), Some(0));
            assert_eq!(got, want, "seed={seed} step={step}: rank 0 diverged");
        }
        let chunks: Vec<_> = SnapshotChunks::at(mix_state.snapshot(), seq, 1.0, 0).collect();
        let rep = rank_snapshot_view(&replay_chunks(&chunks).snapshot(), Some(0));
        assert_eq!(
            rep,
            rank_snapshot_view(&iso_state.snapshot(), Some(0)),
            "seed={seed}"
        );
    }
    assert!(child_stores > 200 && gap_child_stores > 20);
}

#[test]
fn relay_window_only_snapshot_and_hash_mismatch_detection() {
    let (mut quad_win_only, mut quad_checked) = ([0u64; 4], [0u64; 4]);
    let mut quad_post_group = [0u64; 2];
    for seed in 0..60u64 {
        let engine = engine_for(seed);
        let transition_to_main = (seed / 2) % 2 == 1;
        let quad = (seed % 4) as usize;
        let mut rng = Rng::new(0x9190_0000 + seed);
        let (mut norm, mut state) = (Normalizer::with_hash_check(engine), LiveState::new());
        let (mut eid, mut seq, mut next_tok) = (0u64, 0u64, 1u32);
        let mut main_shown = false;
        let mut win_blocks: Vec<(i64, Digest32, Vec<u32>)> = Vec::new();
        let mut post_group_blocks: BTreeSet<i64> = BTreeSet::new();
        let mut main_block: Option<(i64, Vec<u32>)> = None;
        let (mut exp_win_only, mut exp_checked) = (0u64, 0u64);

        for step in 0..8usize {
            seq += 1;
            let ev = if transition_to_main && step == 4 {
                let toks = next_tokens(&mut next_tok);
                let (_, hash) = hash_block(engine, None, &toks, None, None);
                main_shown = true;
                main_block = Some((hash, toks.clone()));
                exp_checked += 1;
                simple_stored(
                    vec![hash],
                    None,
                    toks,
                    main_tail(engine, RankTopology::Hybrid, KvCacheTier::Device),
                )
            } else if (!win_blocks.is_empty() || !post_group_blocks.is_empty())
                && step > 0
                && !(transition_to_main && step == 3 && win_blocks.len() == 1)
                && rng.chance(30)
            {
                let h =
                    if !post_group_blocks.is_empty() && (win_blocks.is_empty() || rng.chance(50)) {
                        let h = *post_group_blocks.iter().next().expect("post group");
                        post_group_blocks.remove(&h);
                        h
                    } else {
                        win_blocks.swap_remove(rng.below(win_blocks.len())).0
                    };
                wire_removed(h, group_tail(engine, KvCacheTier::Device, 1, None, None))
            } else {
                let parent = (!main_shown && !win_blocks.is_empty() && rng.chance(50)).then(|| {
                    let b = &win_blocks[rng.below(win_blocks.len())];
                    (b.0, b.1)
                });
                let toks = next_tokens(&mut next_tok);
                let (digest, hash) =
                    hash_block(engine, parent.as_ref().map(|(_, d)| d), &toks, None, None);
                if main_shown {
                    post_group_blocks.insert(hash);
                } else {
                    win_blocks.push((hash, digest, toks.clone()));
                    exp_win_only += 1;
                    exp_checked += 1;
                }
                simple_stored(
                    vec![hash],
                    parent.map(|(h, _)| h),
                    toks,
                    group_tail(
                        engine,
                        KvCacheTier::Device,
                        1,
                        Some("sliding_window"),
                        Some(16),
                    ),
                )
            };
            let batch = norm_one(&mut norm, seq, 0, ev, &mut eid);
            state.apply(&batch);
        }
        assert_eq!(
            (
                norm.counts().hash_mismatch,
                norm.counts().window_only_stores,
                norm.counts().hash_checked,
            ),
            (0, exp_win_only, exp_checked),
            "seed={seed}: window-only counts"
        );
        assert!(exp_win_only > 0 && exp_checked > 0);
        quad_win_only[quad] += exp_win_only;
        quad_checked[quad] += exp_checked;
        if transition_to_main {
            quad_post_group[quad - 2] += post_group_blocks.len() as u64;
        }

        let dev = KvCacheTier::Device as i32;
        let win_grp = (Some(1), Some("sliding_window".to_owned()), Some(16));
        let mut expected = StateSnapView::new();
        for (h, _, toks) in &win_blocks {
            expected.insert(
                (Some(0), dev, 2, *h),
                snap_block(1, toks.clone(), (None, None), win_grp.clone()),
            );
        }
        for &h in &post_group_blocks {
            expected.insert(
                (Some(0), dev, 2, h),
                snap_block(1, vec![], (None, None), win_grp.clone()),
            );
        }
        if let Some((h, toks)) = main_block {
            let grp = (Some(0), Some("full_attention".to_owned()), None);
            expected.insert(
                (Some(0), dev, MAIN_LANE, h),
                snap_block(1, toks, (None, None), grp),
            );
        }
        assert_eq!(
            snapshot_view(&state.snapshot()),
            expected,
            "seed={seed}: live"
        );
        let chunks: Vec<_> = SnapshotChunks::at(state.snapshot(), seq, 1.0, 0).collect();
        assert_eq!(
            snapshot_view(&replay_chunks(&chunks).snapshot()),
            expected,
            "seed={seed}: replay"
        );
    }
    assert!(quad_win_only.iter().all(|&n| n > 20));
    assert!(quad_checked.iter().all(|&n| n > 20));
    assert!(quad_post_group.iter().all(|&n| n > 10));

    for engine in [EngineHash::VllmSha256Cbor, EngineHash::Sglang] {
        let toks = vec![10, 20, 30, 40];
        let (_, good) = hash_block(engine, None, &toks, None, None);
        let (mut norm, mut eid) = (Normalizer::with_hash_check(engine), 0u64);
        let tail = main_tail(engine, RankTopology::SingleGroup, KvCacheTier::Device);
        norm_one(
            &mut norm,
            1,
            0,
            simple_stored(vec![good ^ 1], None, toks, tail),
            &mut eid,
        );
        assert_eq!(
            (norm.counts().hash_checked, norm.counts().hash_mismatch),
            (1, 1)
        );
    }
}
