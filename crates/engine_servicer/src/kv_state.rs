//! The relay's record of the engine's live blocks, and the state snapshot it serves a subscriber
//! from that record. The snapshot is cut under the relay's lock with the sequence it is current
//! through, and copied in short steps.

use std::{
    collections::{hash_map, BTreeMap},
    ops::Deref,
    sync::Arc,
};

use prost::Message;
use rustc_hash::FxHashMap;
use smg_grpc_client::common_proto::{self as common, kv_cache_event, KvCacheTier};

use crate::kv_wire::{names_main, prefer_positive_window, MAIN_ATTENTION_KINDS};

/// The gateway's `COPIES_CAP` in `crates/worker/src/kv_events/apply.rs`, mirrored so a snapshot
/// rebuilds the counts the gateway would hold.
pub const COPIES_CAP: u32 = 8;
const _: () = assert!(COPIES_CAP <= u8::MAX as u32);

/// The most blocks a snapshot chunk holds, doubled while a rank would get more chunks than it has
/// sequences to number them.
pub const CHUNK_BLOCKS: usize = 2_048;

/// Keeps a chunk under the 4 MiB a tonic client decodes by default, with room for framing at any
/// block size.
pub const CHUNK_BYTES: usize = 1024 * 1024;
const MAX_CHUNK_BYTES: usize = smg_grpc_client::KV_EVENT_MAX_DECODING_MESSAGE_SIZE;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct StoredTail {
    pub tier: Option<i32>,
    pub medium: Option<String>,
    pub group_idx: Option<u32>,
    pub kv_cache_spec_kind: Option<String>,
    pub kv_cache_spec_sliding_window: Option<u32>,
    pub locality: Option<i32>,
    pub ownership: Option<String>,
    pub session_id: Option<String>,
    pub lora_name: Option<String>,
    pub cache_salt: Option<String>,
    pub group_mask: Option<u64>,
}

impl StoredTail {
    fn of(stored: &common::KvBlocksStored) -> Self {
        Self {
            tier: stored.tier,
            medium: stored.medium.clone(),
            group_idx: stored.group_idx,
            group_mask: stored.group_mask,
            kv_cache_spec_kind: stored.kv_cache_spec_kind.clone(),
            kv_cache_spec_sliding_window: stored.kv_cache_spec_sliding_window,
            locality: stored.locality,
            ownership: stored.ownership.clone(),
            session_id: stored.session_id.clone(),
            lora_name: stored.lora_name.clone(),
            cache_salt: stored.cache_salt.clone(),
        }
    }

    fn matches(&self, stored: &common::KvBlocksStored) -> bool {
        self.tier == stored.tier
            && self.medium == stored.medium
            && self.group_idx == stored.group_idx
            && self.kv_cache_spec_kind == stored.kv_cache_spec_kind
            && self.kv_cache_spec_sliding_window == stored.kv_cache_spec_sliding_window
            && self.locality == stored.locality
            && self.ownership == stored.ownership
            && self.session_id == stored.session_id
            && self.lora_name == stored.lora_name
            && self.cache_salt == stored.cache_salt
            && self.group_mask == stored.group_mask
    }

    fn encoded_len(&self) -> usize {
        let l = |n: usize| 1 + varint_len(n as u64) + n;
        let s = |v: &Option<String>| v.as_deref().map_or(0, |x| l(x.len()));
        let u = |v: Option<u32>| v.map_or(0, |x| 1 + varint_len(u64::from(x)));
        let i = |v: Option<i32>| v.map_or(0, |x| 1 + varint_len(i64::from(x).cast_unsigned()));
        let m = s(&self.medium) + s(&self.kv_cache_spec_kind) + s(&self.ownership);
        let n = s(&self.session_id) + s(&self.lora_name) + s(&self.cache_salt);
        let g = u(self.group_idx) + u(self.kv_cache_spec_sliding_window) + i(self.tier);
        m + n + g + i(self.locality) + self.group_mask.map_or(0, |v| 1 + varint_len(v))
    }
}

#[derive(Debug)]
struct LiveBlockExtras {
    lora_id: Option<i64>,
    extra_keys: Box<[common::KvBlockExtraKey]>,
}

const FLAG_HAS_PARENT: u8 = 1 << 0;
const FLAG_HAS_CACHE_LEVEL: u8 = 1 << 1;
const TOKEN_CHUNK_MAX_U32S: usize = 64 * 1024;
const TOKEN_CHUNK_MAX_BLOCKS: usize = 1_024;
const MAX_SLAB_STRIDE: usize = 4_096;
const MAX_STRIDE_POOLS: usize = 8;
const TOKEN_POOL_EMPTY: u8 = u8::MAX;
const TOKEN_POOL_OVERFLOW: u8 = u8::MAX - 1;

#[derive(Clone, Debug)]
pub(crate) struct SlotBlock {
    pub hash: i64,
    parent: i64,
    pub order: u64,
    pub tail: Arc<StoredTail>,
    extras: Option<Arc<LiveBlockExtras>>,
    /// The tier it is live on (a `KvCacheTier` value).
    pub tier: i32,
    /// 0 for the main-attention group and for a publisher without groups, `group_idx + 1` for a
    /// group of another kind.
    pub lane: u32,
    pub block_size: i32,
    cache_level: i32,
    token_slot: u32,
    token_pool: u8,
    flags: u8,
    copies: u8,
}

const _: () = assert!(size_of::<Option<SlotBlock>>() <= 64);

impl SlotBlock {
    #[inline]
    fn parent(&self) -> Option<i64> {
        (self.flags & FLAG_HAS_PARENT != 0).then_some(self.parent)
    }

    #[inline]
    fn cache_level(&self) -> Option<i32> {
        (self.flags & FLAG_HAS_CACHE_LEVEL != 0).then_some(self.cache_level)
    }
}

#[derive(Clone, Debug, Default)]
pub(crate) struct TokenSlice(Option<Arc<Vec<u32>>>, u32, u32);

impl Deref for TokenSlice {
    type Target = [u32];

    fn deref(&self) -> &[u32] {
        let s = self.1 as usize;
        self.0
            .as_deref()
            .map_or(&[], |c| &c[s..s + self.2 as usize])
    }
}

#[derive(Debug)]
pub(crate) struct LiveBlock {
    slot: SlotBlock,
    pub tokens: TokenSlice,
}

const _: () = assert!(size_of::<LiveBlock>() <= 80);

impl Deref for LiveBlock {
    type Target = SlotBlock;

    fn deref(&self) -> &SlotBlock {
        &self.slot
    }
}

impl LiveBlock {
    fn entry_len(&self) -> usize {
        let itag = |n: i64| 1 + varint_len(n.cast_unsigned());
        let ltag = |n: usize| 1 + varint_len(n as u64) + n;
        let mut len = usize::from(self.hash != 0) * itag(self.hash)
            + usize::from(self.block_size != 0) * itag(i64::from(self.block_size))
            + self.cache_level().map_or(0, |l| itag(i64::from(l)));
        if !self.tokens.is_empty() {
            len += ltag(self.tokens.iter().map(|&t| varint_len(u64::from(t))).sum());
        }
        if let Some(ex) = &self.extras {
            len += ex.lora_id.map_or(0, itag);
            for k in &ex.extra_keys {
                len += ltag(k.encoded_len());
            }
        }
        ltag(len)
    }
}

fn varint_len(value: u64) -> usize {
    ((70 - u64::leading_zeros(value | 1)) / 7) as usize
}

fn chunk_mut(slot: &mut Arc<Vec<u32>>, cap: usize) -> &mut Vec<u32> {
    if Arc::strong_count(slot) > 1 {
        let mut copy = Vec::with_capacity(cap.max(slot.len()));
        copy.extend_from_slice(slot);
        *slot = Arc::new(copy);
    }
    Arc::make_mut(slot)
}

#[derive(Default)]
struct StridePool {
    stride: usize,
    shift: u32,
    chunks: Vec<Arc<Vec<u32>>>,
    free: Vec<u32>,
    live: usize,
}

#[derive(Default)]
struct TokenSlab {
    pools: Vec<StridePool>,
    overflow: Vec<Option<Arc<Vec<u32>>>>,
    overflow_free: Vec<u32>,
}

impl TokenSlab {
    fn insert(&mut self, tokens: &[u32]) -> (u8, u32) {
        let len = tokens.len();
        if len == 0 {
            return (TOKEN_POOL_EMPTY, 0);
        }
        if len <= MAX_SLAB_STRIDE {
            let idx = self.pools.iter().position(|p| p.stride == len).or_else(|| {
                let i = if self.pools.len() < MAX_STRIDE_POOLS {
                    self.pools.push(StridePool::default());
                    self.pools.len() - 1
                } else {
                    self.pools.iter().position(|p| p.live == 0)?
                };
                let cap = (TOKEN_CHUNK_MAX_U32S / len).min(TOKEN_CHUNK_MAX_BLOCKS);
                (self.pools[i].stride, self.pools[i].shift) = (len, cap.ilog2());
                Some(i)
            });
            if let Some(i) = idx {
                let p = &mut self.pools[i];
                let cap = (1usize << p.shift) * p.stride;
                let slot = if let Some(slot) = p.free.pop() {
                    let s = slot as usize;
                    let start = (s & ((1usize << p.shift) - 1)) * p.stride;
                    chunk_mut(&mut p.chunks[s >> p.shift], cap)[start..start + p.stride]
                        .copy_from_slice(tokens);
                    slot
                } else {
                    if p.chunks.last().is_none_or(|chunk| chunk.len() == cap) {
                        p.chunks.push(Arc::new(Vec::with_capacity(cap)));
                    }
                    let c = p.chunks.len() - 1;
                    let chunk = chunk_mut(&mut p.chunks[c], cap);
                    let slot = (c << p.shift) + (chunk.len() / p.stride);
                    chunk.extend_from_slice(tokens);
                    u32::try_from(slot).unwrap_or(u32::MAX)
                };
                p.live += 1;
                return (i as u8, slot);
            }
        }
        let slot = self.overflow_free.pop().unwrap_or_else(|| {
            self.overflow.push(None);
            u32::try_from(self.overflow.len() - 1).unwrap_or(u32::MAX)
        });
        self.overflow[slot as usize] = Some(Arc::new(tokens.to_vec()));
        (TOKEN_POOL_OVERFLOW, slot)
    }

    fn snap(&self, block: &SlotBlock, cache: Option<&mut ChunkCache>) -> SnapshotEntry {
        let (pool, slot) = (block.token_pool, block.token_slot);
        let tokens = if pool == TOKEN_POOL_OVERFLOW {
            let c = self.overflow.get(slot as usize).and_then(Option::as_ref);
            let len = c.map_or(0, |c| u32::try_from(c.len()).unwrap_or(u32::MAX));
            TokenSlice(c.map(Arc::clone), 0, len)
        } else if let Some(p) = self.pools.get(pool as usize) {
            let ci = slot >> p.shift;
            let start = ((slot as usize) & ((1usize << p.shift) - 1)) * p.stride;
            let chunk = &p.chunks[ci as usize];
            let c = cache.map_or(chunk, |m| {
                m.entry((pool, ci)).or_insert_with(|| Arc::clone(chunk))
            });
            TokenSlice(Some(Arc::clone(c)), start as u32, p.stride as u32)
        } else {
            TokenSlice::default()
        };
        SnapshotEntry {
            block: Arc::new(LiveBlock {
                slot: block.clone(),
                tokens,
            }),
            copies: u32::from(block.copies),
        }
    }

    fn remove(&mut self, pool: u8, slot: u32) {
        if pool == TOKEN_POOL_OVERFLOW {
            self.overflow[slot as usize] = None;
            self.overflow_free.push(slot);
        } else if let Some(p) = self.pools.get_mut(pool as usize) {
            p.live -= 1;
            if p.live == 0 {
                p.chunks = Vec::new();
                p.free = Vec::new();
            } else {
                p.free.push(slot);
            }
        }
    }
}

type BlockKey = (i32, u32, i64);

const MAIN_LANE: u32 = 0;

#[derive(Default)]
struct RankBlocks {
    slots: Vec<Option<SlotBlock>>,
    index: FxHashMap<BlockKey, u32>,
    free: Vec<u32>,
    tokens: TokenSlab,
    live: usize,
    block_of_record: i32,
    copying: Vec<CopyLog>,
}

type ChunkCache = FxHashMap<(u8, u32), Arc<Vec<u32>>>;

struct CopyLog {
    id: u64,
    next: usize,
    len: usize,
    saved: FxHashMap<u32, Option<SnapshotEntry>>,
    /// The first version of each `(pool, chunk)` this copy took, reused by its later captures so a
    /// chunk is copied on write at most once per copy. Sound because only values at the cut are
    /// captured: their tokens are in every version taken since, and their pools are not reclaimed.
    chunks: ChunkCache,
}

/// Call before any change to `slot`, and before the token slot its block names is freed, so a
/// stepped copy that has not reached it reads its value at the cut.
fn keep_slot(copying: &mut [CopyLog], slots: &[Option<SlotBlock>], tokens: &TokenSlab, slot: u32) {
    let at = slot as usize;
    for log in copying {
        if (log.next..log.len).contains(&at) && !log.saved.contains_key(&slot) {
            let b = slots[at].as_ref();
            log.saved
                .insert(slot, b.map(|b| tokens.snap(b, Some(&mut log.chunks))));
        }
    }
}

impl RankBlocks {
    fn len(&self) -> usize {
        self.live
    }

    fn is_empty(&self) -> bool {
        self.live == 0
    }

    fn get(&self, key: BlockKey) -> Option<&SlotBlock> {
        let slot = *self.index.get(&key)?;
        self.slots[slot as usize].as_ref()
    }

    fn has_copy(&self, id: u64) -> bool {
        self.copying.iter().any(|log| log.id == id)
    }

    fn store(&mut self, k: BlockKey, toks: &[u32], f: impl FnOnce() -> SlotBlock) -> Option<bool> {
        match self.index.entry(k) {
            hash_map::Entry::Occupied(occupied) => {
                let slot = *occupied.get();
                if u32::from(self.slots[slot as usize].as_ref()?.copies) >= COPIES_CAP {
                    return None;
                }
                keep_slot(&mut self.copying, &self.slots, &self.tokens, slot);
                self.slots[slot as usize].as_mut()?.copies += 1;
                Some(false)
            }
            hash_map::Entry::Vacant(vacant) => {
                let slot = if let Some(s) = self.free.pop() {
                    keep_slot(&mut self.copying, &self.slots, &self.tokens, s);
                    s
                } else {
                    self.slots.push(None);
                    u32::try_from(self.slots.len() - 1).unwrap_or(u32::MAX)
                };
                let mut block = f();
                (block.token_pool, block.token_slot) = self.tokens.insert(toks);
                let overflow = block.token_pool == TOKEN_POOL_OVERFLOW;
                self.slots[slot as usize] = Some(block);
                vacant.insert(slot);
                self.live += 1;
                Some(overflow)
            }
        }
    }

    fn remove_copy(&mut self, key: BlockKey) -> bool {
        let hash_map::Entry::Occupied(occupied) = self.index.entry(key) else {
            return false;
        };
        let slot = *occupied.get();
        keep_slot(&mut self.copying, &self.slots, &self.tokens, slot);
        let Some(block) = self.slots[slot as usize].as_mut() else {
            return false;
        };
        if block.copies > 1 {
            block.copies -= 1;
        } else {
            let (pool, tok) = (block.token_pool, block.token_slot);
            occupied.remove();
            self.slots[slot as usize] = None;
            self.tokens.remove(pool, tok);
            self.free.push(slot);
            self.live -= 1;
        }
        true
    }

    fn remove_entry(&mut self, key: BlockKey) -> Option<SlotBlock> {
        let slot = self.index.remove(&key)?;
        keep_slot(&mut self.copying, &self.slots, &self.tokens, slot);
        let block = self.slots[slot as usize].take()?;
        self.tokens.remove(block.token_pool, block.token_slot);
        self.free.push(slot);
        self.live -= 1;
        Some(block)
    }

    fn merge_empty(&mut self, key: BlockKey, copies: u8, f: impl FnOnce() -> SlotBlock) -> u8 {
        match self.index.entry(key) {
            hash_map::Entry::Occupied(occupied) => {
                let slot = *occupied.get();
                let Some(existing) = self.slots[slot as usize].as_ref() else {
                    return 0;
                };
                let added = (COPIES_CAP as u8)
                    .saturating_sub(existing.copies)
                    .min(copies);
                if added > 0 {
                    keep_slot(&mut self.copying, &self.slots, &self.tokens, slot);
                    if let Some(existing) = self.slots[slot as usize].as_mut() {
                        existing.copies += added;
                    }
                }
                added
            }
            hash_map::Entry::Vacant(vacant) => {
                let slot = if let Some(s) = self.free.pop() {
                    keep_slot(&mut self.copying, &self.slots, &self.tokens, s);
                    s
                } else {
                    self.slots.push(None);
                    u32::try_from(self.slots.len() - 1).unwrap_or(u32::MAX)
                };
                self.slots[slot as usize] = Some(f());
                vacant.insert(slot);
                self.live += 1;
                copies
            }
        }
    }

    fn iter(&self) -> impl Iterator<Item = &SlotBlock> {
        self.slots.iter().flatten()
    }

    fn reset_width(&mut self) {
        self.block_of_record = 0;
    }

    fn admit_width(&mut self, w: i32, filter: bool, raises: bool) -> bool {
        if w < self.block_of_record && filter {
            return false;
        }
        self.block_of_record = self.block_of_record.max(if raises { w } else { 0 });
        true
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct StateCounts {
    pub stored: u64,
    pub removed: u64,
    pub removed_unknown: u64,
    pub capped: u64,
    pub cleared: u64,
    pub token_overflow: u64,
}

type SignalGroup = (u32, String, Option<u32>);

/// The engine's live blocks per rank, as the relayed stream describes them.
#[derive(Default)]
pub struct LiveState {
    ranks: BTreeMap<Option<i32>, RankBlocks>,
    /// Learned from the stores (which name the kind) for the removals (which do not); kept when a
    /// rank is cleared because the groups describe the model.
    groups: FxHashMap<(Option<i32>, u32), bool>,
    /// `(main_shown, main_signal_groups)` per rank, mirroring the gateway's `GroupsShown`.
    rank_signals: FxHashMap<Option<i32>, (bool, Vec<SignalGroup>)>,
    last_tail: Option<Arc<StoredTail>>,
    order: u64,
    blocks: u64,
    counts: StateCounts,
    detached: Vec<(Option<i32>, RankBlocks)>,
    copy_id: u64,
}

/// The tier a store or removal names, as the gateway reads it: `tier` when
/// set, else the blocks' `cache_level` (absent means the device).
fn tier_key(tier: Option<i32>, cache_level: Option<i32>) -> i32 {
    match tier {
        Some(tier) if tier != KvCacheTier::Unspecified as i32 => tier,
        _ => match cache_level.unwrap_or(0) {
            0 => KvCacheTier::Device as i32,
            1 => KvCacheTier::Host as i32,
            2 => KvCacheTier::Disk as i32,
            _ => KvCacheTier::External as i32,
        },
    }
}

impl LiveState {
    pub fn new() -> Self {
        Self::default()
    }

    /// Fold one normalized batch into the state.
    pub fn apply(&mut self, batch: &common::KvEventBatch) {
        let has_main = batch.events.iter().any(|event| {
            let Some(kv_cache_event::Data::Stored(stored)) = &event.data else {
                return false;
            };
            !stored.blocks.is_empty()
                && stored.blocks.iter().all(|b| !b.token_ids.is_empty())
                && names_main(stored.kv_cache_spec_kind.as_deref(), stored.group_idx)
        });
        if has_main {
            let (main_shown, signals) = self.rank_signals.entry(batch.dp_rank).or_default();
            if !*main_shown {
                *main_shown = true;
                if !signals.is_empty() {
                    let signals = std::mem::take(signals);
                    self.restart_window_signal(batch.dp_rank, &signals);
                }
            }
        }
        for event in &batch.events {
            match &event.data {
                Some(kv_cache_event::Data::Stored(stored)) => self.store(batch.dp_rank, stored),
                Some(kv_cache_event::Data::Removed(removed)) => {
                    self.remove(batch.dp_rank, removed);
                }
                Some(kv_cache_event::Data::Cleared(_)) => self.clear_rank(batch.dp_rank),
                None => {}
            }
        }
    }

    fn restart_window_signal(&mut self, rank: Option<i32>, signals: &[SignalGroup]) {
        for (group, _, _) in signals {
            self.groups.insert((rank, *group), false);
        }
        let Some(blocks) = self.ranks.get_mut(&rank) else {
            return;
        };
        blocks.reset_width();
        let target = (signals.len() == 1).then_some(&signals[0]);
        let main_keys: Vec<BlockKey> = blocks
            .index
            .keys()
            .copied()
            .filter(|&(_, lane, _)| lane == MAIN_LANE)
            .collect();
        for key in main_keys {
            let Some(entry) = blocks.remove_entry(key) else {
                continue;
            };
            self.blocks -= u64::from(entry.copies);
            let Some((group, kind, window)) = target else {
                continue;
            };
            let dst = (key.0, *group + 1, key.2);
            let added = blocks.merge_empty(dst, entry.copies, || {
                let mut tail = (*entry.tail).clone();
                tail.group_idx = Some(*group);
                if tail.kv_cache_spec_kind.is_none() {
                    tail.kv_cache_spec_kind = Some(kind.clone());
                    tail.kv_cache_spec_sliding_window =
                        prefer_positive_window(*window, tail.kv_cache_spec_sliding_window);
                }
                self.order += 1;
                SlotBlock {
                    hash: entry.hash,
                    parent: entry.parent,
                    order: self.order,
                    tail: Arc::new(tail),
                    extras: None,
                    tier: entry.tier,
                    lane: *group + 1,
                    block_size: entry.block_size,
                    cache_level: entry.cache_level,
                    token_slot: 0,
                    token_pool: TOKEN_POOL_EMPTY,
                    flags: entry.flags,
                    copies: entry.copies,
                }
            });
            self.blocks += u64::from(added);
        }
    }

    fn tail_for(&mut self, stored: &common::KvBlocksStored) -> Arc<StoredTail> {
        if let Some(tail) = &self.last_tail {
            if tail.matches(stored) {
                return Arc::clone(tail);
            }
        }
        let tail = Arc::new(StoredTail::of(stored));
        self.last_tail = Some(Arc::clone(&tail));
        tail
    }

    /// A store names its kind and teaches the group; a removal, or a store without a kind, follows
    /// what the group taught; a group never seen, or no group, is the main lane.
    fn lane_of(&mut self, rank: Option<i32>, group_idx: Option<u32>, kind: Option<&str>) -> u32 {
        let Some(group) = group_idx else {
            return MAIN_LANE;
        };
        let main = match kind {
            Some(kind) => {
                let main = MAIN_ATTENTION_KINDS.contains(&kind);
                self.groups.insert((rank, group), main);
                main
            }
            None => self.groups.get(&(rank, group)).copied().unwrap_or(true),
        };
        if main {
            MAIN_LANE
        } else {
            group + 1
        }
    }

    fn store(&mut self, rank: Option<i32>, stored: &common::KvBlocksStored) {
        // Match worker Admission::GroupNameless (apply.rs): skip nameless non-main stores.
        if stored.blocks.is_empty()
            || (stored.group_idx.is_none()
                && !names_main(stored.kv_cache_spec_kind.as_deref(), stored.group_idx))
        {
            return;
        }
        let tier = tier_key(
            stored.tier,
            stored.blocks.first().and_then(|block| block.cache_level),
        );
        let lane = self.lane_of(rank, stored.group_idx, stored.kv_cache_spec_kind.as_deref());
        let w = stored.blocks.first().map_or(0, |b| b.block_size.max(0));
        if (tier == KvCacheTier::Device as i32 || tier == KvCacheTier::Host as i32) && w != 0 {
            let tok = stored.blocks.iter().all(|b| !b.token_ids.is_empty());
            let main = self.rank_signals.get(&rank).is_some_and(|(m, _)| *m);
            let flt = lane != MAIN_LANE || tok;
            let up = tok && (lane == MAIN_LANE || !main);
            if !self.ranks.entry(rank).or_default().admit_width(w, flt, up) {
                return;
            }
        }
        if let Some(kind) = (lane != MAIN_LANE)
            .then_some(stored.kv_cache_spec_kind.as_deref())
            .flatten()
        {
            if stored
                .blocks
                .iter()
                .any(|block| !block.token_ids.is_empty())
            {
                let (main_shown, signals) = self.rank_signals.entry(rank).or_default();
                if !*main_shown {
                    let group = lane - 1;
                    match signals.iter_mut().find(|(g, _, _)| *g == group) {
                        Some((_, prev_kind, prev_window)) if prev_kind == kind => {
                            if prev_window.is_none_or(|size| size == 0) {
                                *prev_window = prefer_positive_window(
                                    stored.kv_cache_spec_sliding_window,
                                    *prev_window,
                                );
                            }
                        }
                        Some(_) => {}
                        None => signals.push((
                            group,
                            kind.to_owned(),
                            stored.kv_cache_spec_sliding_window,
                        )),
                    }
                }
            }
        }
        let tail = self.tail_for(stored);
        let blocks = self.ranks.entry(rank).or_default();
        let mut parent = stored.parent_block_hash;
        for block in &stored.blocks {
            let key = (tier, lane, block.block_hash);
            if let Some(overflow) = blocks.store(key, &block.token_ids, || {
                self.order += 1;
                let mut flags = 0u8;
                if parent.is_some() {
                    flags |= FLAG_HAS_PARENT;
                }
                if block.cache_level.is_some() {
                    flags |= FLAG_HAS_CACHE_LEVEL;
                }
                let extras = if block.lora_id.is_some() || !block.extra_keys.is_empty() {
                    Some(Arc::new(LiveBlockExtras {
                        lora_id: block.lora_id,
                        extra_keys: block.extra_keys.clone().into_boxed_slice(),
                    }))
                } else {
                    None
                };
                SlotBlock {
                    hash: block.block_hash,
                    parent: parent.unwrap_or(0),
                    order: self.order,
                    tail: Arc::clone(&tail),
                    extras,
                    tier,
                    lane,
                    block_size: block.block_size,
                    cache_level: block.cache_level.unwrap_or(0),
                    token_slot: 0,
                    token_pool: TOKEN_POOL_EMPTY,
                    flags,
                    copies: 1,
                }
            }) {
                self.blocks += 1;
                self.counts.token_overflow += u64::from(overflow);
            } else {
                self.counts.capped += 1;
            }
            self.counts.stored += 1;
            parent = Some(block.block_hash);
        }
    }

    fn remove(&mut self, rank: Option<i32>, removed: &common::KvBlocksRemoved) {
        let tier = tier_key(removed.tier, removed.cache_level);
        let lane = self.lane_of(rank, removed.group_idx, None);
        let Some(blocks) = self.ranks.get_mut(&rank) else {
            self.counts.removed_unknown += removed.block_hashes.len() as u64;
            return;
        };
        for &hash in &removed.block_hashes {
            if blocks.remove_copy((tier, lane, hash)) {
                self.blocks -= 1;
                self.counts.removed += 1;
            } else {
                self.counts.removed_unknown += 1;
            }
        }
    }

    pub(crate) fn clear_rank(&mut self, rank: Option<i32>) {
        if let Some(blocks) = self.ranks.remove(&rank) {
            let copies: u64 = blocks.iter().map(|entry| u64::from(entry.copies)).sum();
            self.blocks -= copies;
            self.detach(rank, blocks);
        }
        self.counts.cleared += 1;
    }

    fn detach(&mut self, rank: Option<i32>, blocks: RankBlocks) {
        if !blocks.copying.is_empty() {
            self.detached.push((rank, blocks));
        }
    }

    /// Drops every live block and every learned group, as after a publisher restart.
    pub fn clear(&mut self) {
        for (rank, blocks) in std::mem::take(&mut self.ranks) {
            self.detach(rank, blocks);
        }
        self.groups.clear();
        self.rank_signals.clear();
        self.last_tail = None;
        self.blocks = 0;
    }

    /// Live `(rank, tier, lane, hash)` entries.
    pub fn entries(&self) -> usize {
        self.ranks.values().map(RankBlocks::len).sum()
    }

    /// Live physical copies.
    pub fn blocks(&self) -> u64 {
        self.blocks
    }

    /// Ranks holding at least one block.
    pub fn ranks(&self) -> usize {
        self.ranks.values().filter(|rank| !rank.is_empty()).count()
    }

    pub(crate) fn counts(&self) -> &StateCounts {
        &self.counts
    }

    /// Live copies of `hash` on `tier` for `rank`, on the main lane.
    pub fn copies(&self, rank: Option<i32>, tier: KvCacheTier, hash: i64) -> u32 {
        self.ranks
            .get(&rank)
            .and_then(|blocks| blocks.get((tier as i32, MAIN_LANE, hash)))
            .map_or(0, |entry| u32::from(entry.copies))
    }

    /// 0 for a main-attention group, whose blocks are on the main lane.
    pub fn group_copies(&self, rank: Option<i32>, tier: KvCacheTier, group: u32, hash: i64) -> u32 {
        if self.groups.get(&(rank, group)).copied().unwrap_or(true) {
            return 0;
        }
        self.ranks
            .get(&rank)
            .and_then(|blocks| blocks.get((tier as i32, group + 1, hash)))
            .map_or(0, |entry| u32::from(entry.copies))
    }

    fn hybrid_non_main(&self) -> Vec<(Option<i32>, Vec<u32>)> {
        let mut out: Vec<(Option<i32>, Vec<u32>)> = Vec::new();
        for (&(rank, group), &main) in &self.groups {
            if main {
                continue;
            }
            let (rank_main, has_signals) = match self.rank_signals.get(&rank) {
                Some((main_shown, signals)) => (*main_shown, !*main_shown && !signals.is_empty()),
                None => (false, false),
            };
            if has_signals {
                continue;
            }
            let rank_main = rank_main || self.groups.iter().any(|(&(r, _), &m)| r == rank && m);
            let hybrid = rank_main
                || self.ranks.get(&rank).is_some_and(|blocks| {
                    blocks.iter().any(|entry| {
                        entry.lane == group + 1 && entry.token_pool == TOKEN_POOL_EMPTY
                    })
                });
            if hybrid {
                match out.iter_mut().find(|(r, _)| *r == rank) {
                    Some((_, groups)) => {
                        if !groups.contains(&group) {
                            groups.push(group);
                        }
                    }
                    None => out.push((rank, vec![group])),
                }
            }
        }
        out
    }

    fn window_signals(&self) -> Vec<(Option<i32>, Vec<SignalGroup>)> {
        self.rank_signals
            .iter()
            .filter(|(_, (main_shown, signals))| !*main_shown && !signals.is_empty())
            .map(|(&rank, (_, signals))| (rank, signals.clone()))
            .collect()
    }

    /// The live set as it stands, with token chunks shared copy-on-write.
    pub fn snapshot(&self) -> Snapshot {
        let ranks = self
            .ranks
            .iter()
            .filter(|(_, blocks)| !blocks.is_empty())
            .map(|(rank, blocks)| {
                let mut entries = Vec::with_capacity(blocks.len());
                entries.extend(blocks.iter().map(|entry| blocks.tokens.snap(entry, None)));
                (*rank, entries)
            })
            .collect();
        Snapshot {
            ranks,
            blocks: self.blocks,
            hybrid_non_main: self.hybrid_non_main(),
            window_signals: self.window_signals(),
        }
    }

    pub(crate) fn begin_snapshot(&mut self) -> SnapshotCopy {
        self.copy_id += 1;
        let id = self.copy_id;
        let hybrid_non_main = self.hybrid_non_main();
        let window_signals = self.window_signals();
        let mut ranks = Vec::new();
        for (rank, blocks) in &mut self.ranks {
            if blocks.is_empty() {
                continue;
            }
            blocks.copying.push(CopyLog {
                id,
                next: 0,
                len: blocks.slots.len(),
                saved: FxHashMap::default(),
                chunks: ChunkCache::default(),
            });
            ranks.push((*rank, Vec::with_capacity(blocks.len())));
        }
        SnapshotCopy {
            id,
            ranks,
            at: 0,
            blocks: self.blocks,
            hybrid_non_main,
            window_signals,
        }
    }

    /// Copies at least one slot; returns whether the copy is complete, and what the state no longer
    /// needs, for the caller to drop outside its lock.
    pub(crate) fn copy_snapshot(
        &mut self,
        copy: &mut SnapshotCopy,
        slots: usize,
    ) -> (bool, Retired) {
        let mut retired = Retired::default();
        let mut budget = slots.max(1);
        while budget > 0 {
            let Some((rank, out)) = copy.ranks.get_mut(copy.at) else {
                break;
            };
            let rank = *rank;
            let live = self
                .ranks
                .get(&rank)
                .is_some_and(|blocks| blocks.has_copy(copy.id));
            // A rank cleared since the cut is copied from where it was kept.
            let blocks = if live {
                self.ranks.get_mut(&rank)
            } else {
                self.detached
                    .iter_mut()
                    .find(|(detached, blocks)| *detached == rank && blocks.has_copy(copy.id))
                    .map(|(_, blocks)| blocks)
            };
            let Some(blocks) = blocks else {
                copy.at += 1;
                continue;
            };
            let (slots, copying, tokens) = (&blocks.slots, &mut blocks.copying, &blocks.tokens);
            let Some(index) = copying.iter().position(|log| log.id == copy.id) else {
                copy.at += 1;
                continue;
            };
            let log = &mut copying[index];
            let end = log.len.min(log.next.saturating_add(budget));
            for (at, slot) in slots.iter().enumerate().take(end).skip(log.next) {
                let saved = if log.saved.is_empty() {
                    None
                } else {
                    u32::try_from(at).ok().and_then(|at| log.saved.remove(&at))
                };
                let entry = match saved {
                    Some(at_cut) => at_cut,
                    None => slot.as_ref().map(|b| tokens.snap(b, Some(&mut log.chunks))),
                };
                if let Some(entry) = entry {
                    out.push(entry);
                }
            }
            budget -= end - log.next;
            log.next = end;
            if end == log.len {
                retired.logs.push(copying.swap_remove(index));
                self.retire_detached(&mut retired);
                copy.at += 1;
            }
        }
        (copy.at >= copy.ranks.len(), retired)
    }

    fn retire_detached(&mut self, retired: &mut Retired) {
        let mut at = 0;
        while at < self.detached.len() {
            if self.detached[at].1.copying.is_empty() {
                retired.ranks.push(self.detached.swap_remove(at).1);
            } else {
                at += 1;
            }
        }
    }

    /// What it releases for `copy` is returned for the caller to drop outside its lock.
    pub(crate) fn abandon_snapshot(&mut self, copy: &SnapshotCopy) -> Retired {
        let mut retired = Retired::default();
        for blocks in self
            .ranks
            .values_mut()
            .chain(self.detached.iter_mut().map(|(_, blocks)| blocks))
        {
            if let Some(index) = blocks.copying.iter().position(|log| log.id == copy.id) {
                retired.logs.push(blocks.copying.swap_remove(index));
            }
        }
        self.retire_detached(&mut retired);
        retired
    }

    #[cfg(test)]
    pub(crate) fn copies_in_flight(&self) -> usize {
        self.ranks
            .values()
            .chain(self.detached.iter().map(|(_, blocks)| blocks))
            .map(|blocks| blocks.copying.len())
            .sum()
    }
}

#[derive(Default)]
#[must_use = "drop it after releasing the lock the state is under"]
pub(crate) struct Retired {
    logs: Vec<CopyLog>,
    ranks: Vec<RankBlocks>,
}

/// Must end with [`LiveState::copy_snapshot`] saying it is complete or with
/// [`LiveState::abandon_snapshot`]; one simply dropped leaves its copy logs in the state for good.
#[must_use = "finish it through `LiveState::copy_snapshot` or release it with `LiveState::abandon_snapshot`"]
pub(crate) struct SnapshotCopy {
    id: u64,
    ranks: Vec<(Option<i32>, Vec<SnapshotEntry>)>,
    at: usize,
    blocks: u64,
    hybrid_non_main: Vec<(Option<i32>, Vec<u32>)>,
    window_signals: Vec<(Option<i32>, Vec<SignalGroup>)>,
}

impl SnapshotCopy {
    pub(crate) fn finish(self) -> Snapshot {
        Snapshot {
            ranks: self
                .ranks
                .into_iter()
                .filter(|(_, entries)| !entries.is_empty())
                .collect(),
            blocks: self.blocks,
            hybrid_non_main: self.hybrid_non_main,
            window_signals: self.window_signals,
        }
    }
}

pub(crate) struct SnapshotEntry {
    pub(crate) block: Arc<LiveBlock>,
    pub(crate) copies: u32,
}

/// The live set at one point of the stream, unordered.
pub struct Snapshot {
    pub(crate) ranks: Vec<(Option<i32>, Vec<SnapshotEntry>)>,
    pub(crate) blocks: u64,
    pub(crate) hybrid_non_main: Vec<(Option<i32>, Vec<u32>)>,
    pub(crate) window_signals: Vec<(Option<i32>, Vec<SignalGroup>)>,
}

impl Snapshot {
    pub fn entries(&self) -> usize {
        self.ranks.iter().map(|(_, entries)| entries.len()).sum()
    }
}

/// `through` is the sequence the rank's last chunk is stamped with; `unknown_before` is how many of
/// the rank's sequences before the record the snapshot cannot cover.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RankCut {
    pub through: u64,
    pub unknown_before: u64,
}

/// A snapshot ordered and cut into the batches a subscriber receives, built lazily chunk by chunk.
pub struct SnapshotChunks {
    ranks: Vec<(Option<i32>, Vec<Arc<LiveBlock>>)>,
    cuts: Vec<(usize, usize, usize)>,
    stamps: Vec<(Option<i32>, u64, u64)>,
    hybrid_non_main: Vec<(Option<i32>, Vec<u32>)>,
    window_signals: Vec<(Option<i32>, Vec<SignalGroup>)>,
    count: u32,
    next: u32,
    timestamp: f64,
    blocks: u64,
}

impl SnapshotChunks {
    /// `timestamp` is read by the gateway as the publish time; chunk 0 carries the clear, blockless
    /// ranks in `cuts` get chunks, or one rankless clear at 0 if both are empty.
    pub fn new(snapshot: Snapshot, cuts: &BTreeMap<Option<i32>, RankCut>, timestamp: f64) -> Self {
        let blocks = snapshot.blocks;
        let hybrid_non_main = snapshot.hybrid_non_main;
        let window_signals = snapshot.window_signals;
        let mut ranks: Vec<(Option<i32>, Vec<Arc<LiveBlock>>)> = snapshot
            .ranks
            .into_iter()
            .map(|(rank, entries)| (rank, order_rank(entries)))
            .collect();
        // A rank with a group-lane entry goes first: the ranks of one engine share one view at the
        // gateway, and the view must exist before any rank's main lane is applied.
        if let Some(first) = ranks
            .iter()
            .position(|(_, units)| units.first().is_some_and(|unit| unit.lane != MAIN_LANE))
        {
            ranks.swap(0, first);
        }
        let cut_of = |rank: &Option<i32>| cuts.get(rank).copied().unwrap_or_default();
        let largest_units = ranks
            .iter()
            .map(|(_, units)| units.len())
            .max()
            .unwrap_or(0);
        let mut lens = Vec::with_capacity(ranks.len());
        for (_, units) in &ranks {
            let (mut row, mut last, mut tail) = (Vec::with_capacity(units.len()), 0u32, 0u32);
            for (i, u) in units.iter().enumerate() {
                if i == 0 || !Arc::ptr_eq(&units[i - 1], u) {
                    let min_flat = if u.tokens.is_empty() { 8 } else { 16 };
                    last = u32::try_from(u.entry_len().max(min_flat)).unwrap_or(u32::MAX);
                }
                if i == 0 || !Arc::ptr_eq(&units[i - 1].tail, &u.tail) {
                    tail = u32::try_from(u.tail.encoded_len()).unwrap_or(u32::MAX);
                }
                let par = u.parent().map_or(0, |p| 1 + varint_len(p.cast_unsigned()));
                let cont = i > 0 && !is_copy(units, i - 1) && !is_copy(units, i) && {
                    let a = &units[i - 1];
                    (u.parent(), u.tier, u.lane, u.block_size)
                        == (Some(a.hash), a.tier, a.lane, a.block_size)
                        && u.tokens.is_empty() == a.tokens.is_empty()
                        && Arc::ptr_eq(&u.tail, &a.tail)
                };
                row.push((last, tail.saturating_add(par as u32 + 29), cont));
            }
            lens.push(row);
        }
        let sum = |u: &[(u32, u32, bool)]| u.iter().map(|&(b, t, _)| b as usize + t as usize).sum();
        let largest_bytes = lens.iter().map(|u| sum(u)).max().unwrap_or(0);
        // Every rank came from at least one relayed batch, so one chunk per rank always fits under
        // its `through + 1`.
        let (mut chunk_blocks, mut chunk_bytes) = (CHUNK_BLOCKS, CHUNK_BYTES);
        let mut chunks = cut_chunks(&lens, chunk_blocks, chunk_bytes);
        let too_many = |chunks: &[(usize, usize, usize)]| {
            chunks_per_rank(ranks.len(), chunks)
                .iter()
                .enumerate()
                .any(|(index, &count)| {
                    count as u64 > cut_of(&ranks[index].0).through.saturating_add(1)
                })
        };
        while too_many(&chunks)
            && chunk_bytes < MAX_CHUNK_BYTES / 2
            && (chunk_blocks < largest_units || chunk_bytes < largest_bytes)
        {
            chunk_blocks = chunk_blocks.saturating_mul(2);
            chunk_bytes = chunk_bytes.saturating_mul(2);
            chunks = cut_chunks(&lens, chunk_blocks, chunk_bytes);
        }
        if too_many(&chunks) {
            chunks = (0..ranks.len())
                .flat_map(|i| {
                    let max = cut_of(&ranks[i].0).through.saturating_add(1);
                    let (row, mut lo, mut hi) = (&lens[i..=i], 1usize, sum(&lens[i]));
                    let mut rc = cut_chunks(row, chunk_blocks, chunk_bytes);
                    if rc.len() as u64 > max {
                        while lo < hi {
                            let mid = lo + (hi - lo) / 2;
                            let ok = cut_chunks(row, usize::MAX, mid).len() as u64 <= max;
                            (lo, hi) = if ok { (lo, mid) } else { (mid + 1, hi) };
                        }
                        rc = cut_chunks(row, usize::MAX, hi);
                    }
                    rc.into_iter().map(move |(_, s, e)| (i, s, e))
                })
                .collect();
        }
        let per_rank = chunks_per_rank(ranks.len(), &chunks);
        let mut seen = vec![0u64; ranks.len()];
        let mut stamps: Vec<(Option<i32>, u64, u64)> = chunks
            .iter()
            .map(|&(rank_index, _, _)| {
                let rank = ranks[rank_index].0;
                let cut = cut_of(&rank);
                let stamp = cut
                    .through
                    .saturating_sub(per_rank[rank_index] as u64 - 1)
                    .saturating_add(seen[rank_index]);
                seen[rank_index] += 1;
                (rank, stamp, cut.unknown_before)
            })
            .collect();
        for (&rank, &cut) in cuts {
            if !ranks
                .iter()
                .enumerate()
                .any(|(index, (present, _))| *present == rank && per_rank[index] > 0)
            {
                stamps.push((rank, cut.through, cut.unknown_before));
            }
        }
        if stamps.is_empty() {
            stamps.push((None, 0, 0));
        }
        let count = u32::try_from(stamps.len()).unwrap_or(u32::MAX);
        Self {
            ranks,
            cuts: chunks,
            stamps,
            hybrid_non_main,
            window_signals,
            count,
            next: 0,
            timestamp,
            blocks,
        }
    }

    /// [`Self::new`] with one cut for every rank: a state whose ranks all stand at `through` with
    /// `unknown_before` sequences before the record.
    pub fn at(snapshot: Snapshot, through: u64, timestamp: f64, unknown_before: u64) -> Self {
        let cut = RankCut {
            through,
            unknown_before,
        };
        let mut cuts: BTreeMap<Option<i32>, RankCut> = snapshot
            .ranks
            .iter()
            .map(|(rank, _)| (*rank, cut))
            .collect();
        if cuts.is_empty() {
            cuts.insert(None, cut);
        }
        Self::new(snapshot, &cuts, timestamp)
    }

    /// Chunks in the snapshot (at least one: the clear).
    pub fn chunk_count(&self) -> u32 {
        self.count
    }

    /// Physical copies in the snapshot.
    pub fn blocks(&self) -> u64 {
        self.blocks
    }

    pub(crate) fn next_chunk(&mut self) -> Option<common::KvEventBatch> {
        let chunk = self.chunk(self.next)?;
        self.next += 1;
        Some(chunk)
    }

    pub(crate) fn chunk(&self, index: u32) -> Option<common::KvEventBatch> {
        if index >= self.count {
            return None;
        }
        let (dp_rank, sequence_number, unknown_before) = self.stamps[index as usize];
        let mut events = Vec::new();
        if index == 0 {
            events.push(common::KvCacheEvent {
                event_id: 0,
                data: Some(kv_cache_event::Data::Cleared(
                    common::KvCacheCleared::default(),
                )),
            });
        }
        if let Some(&(rank_index, start, end)) = self.cuts.get(index as usize) {
            let rank = self.ranks[rank_index].0;
            let hybrid_non_main = self
                .hybrid_non_main
                .iter()
                .find(|(r, _)| *r == rank)
                .map_or(&[][..], |(_, groups)| groups.as_slice());
            let signals = self
                .window_signals
                .iter()
                .find(|(r, _)| *r == rank)
                .map_or(&[][..], |(_, signals)| signals.as_slice());
            stored_events(
                &self.ranks[rank_index].1[start..end],
                hybrid_non_main,
                signals,
                &mut events,
            );
        }
        Some(common::KvEventBatch {
            sequence_number,
            timestamp: self.timestamp,
            events,
            dp_rank,
            snapshot: Some(common::KvSnapshotChunk {
                index,
                count: self.count,
                blocks: self.blocks,
                unknown_before,
            }),
            load: None,
        })
    }
}

fn chunks_per_rank(ranks: usize, chunks: &[(usize, usize, usize)]) -> Vec<usize> {
    let mut counts = vec![0usize; ranks];
    for &(rank_index, _, _) in chunks {
        counts[rank_index] += 1;
    }
    counts
}

impl Iterator for SnapshotChunks {
    type Item = common::KvEventBatch;

    fn next(&mut self) -> Option<Self::Item> {
        self.next_chunk()
    }
}

fn cut_chunks(
    ranks: &[Vec<(u32, u32, bool)>],
    chunk_blocks: usize,
    chunk_bytes: usize,
) -> Vec<(usize, usize, usize)> {
    let mut cuts = Vec::new();
    for (rank_index, units) in ranks.iter().enumerate() {
        let (mut start, mut bytes) = (0, 0usize);
        for (at, &(blk, run, cont)) in units.iter().enumerate() {
            let (blk, run) = (blk as usize, run as usize);
            let mut entry = if cont { blk } else { blk + run };
            if at > start && (at - start >= chunk_blocks || bytes + entry > chunk_bytes) {
                cuts.push((rank_index, start, at));
                start = at;
                bytes = 0;
                entry = blk + run;
            }
            bytes += entry;
        }
        if start < units.len() {
            cuts.push((rank_index, start, units.len()));
        }
    }
    cuts
}

/// A group-lane entry goes first so the gateway has the group view; then the main lane with live
/// ancestors hoisted ahead of later-stored children; then the remaining group lanes.
fn order_rank(entries: Vec<SnapshotEntry>) -> Vec<Arc<LiveBlock>> {
    const NO_NEXT: u32 = u32::MAX;
    let (mut entries, mut grouped): (Vec<SnapshotEntry>, Vec<SnapshotEntry>) = entries
        .into_iter()
        .partition(|entry| entry.block.lane == MAIN_LANE);
    entries.sort_unstable_by_key(|entry| entry.block.order);
    grouped.sort_unstable_by_key(|entry| entry.block.order);
    // Prepending in reverse preserves ascending `entries` order.
    assert!(entries.len() < NO_NEXT as usize);
    let mut head = FxHashMap::with_capacity_and_hasher(entries.len(), Default::default());
    let mut next: Vec<u32> = vec![NO_NEXT; entries.len()];
    for index in (0..entries.len()).rev() {
        let idx = index as u32;
        if let Some(prev) = head.insert(entries[index].block.hash, idx) {
            next[index] = prev;
        }
    }
    let units: usize = entries
        .iter()
        .chain(&grouped)
        .map(|entry| entry.copies as usize)
        .sum();
    let mut out = Vec::with_capacity(units);
    let mut grouped = grouped.into_iter();
    let leading = grouped.next();
    if let Some(entry) = &leading {
        out.push(Arc::clone(&entry.block));
    }
    let mut done = vec![false; entries.len()];
    let mut path: Vec<u32> = Vec::new();
    let push_units = |index: usize, out: &mut Vec<Arc<LiveBlock>>| {
        let entry = &entries[index];
        for _ in 0..entry.copies {
            out.push(Arc::clone(&entry.block));
        }
    };
    for index in 0..entries.len() {
        if done[index] {
            continue;
        }
        path.clear();
        let mut cursor = entries[index].block.parent();
        while let Some(hash) = cursor {
            let Some(&first) = head.get(&hash) else {
                // Not live: the gateway starts a chain there, as it did
                // when the parent left the engine before its child.
                break;
            };
            if done[first as usize] {
                break;
            }
            let mut sibling = first;
            while sibling != NO_NEXT {
                done[sibling as usize] = true;
                sibling = next[sibling as usize];
            }
            path.push(first);
            cursor = entries[first as usize].block.parent();
        }
        for &first in path.iter().rev() {
            let mut ancestor = first;
            while ancestor != NO_NEXT {
                push_units(ancestor as usize, &mut out);
                ancestor = next[ancestor as usize];
            }
        }
        let mut sibling = head[&entries[index].block.hash];
        while sibling != NO_NEXT {
            let s = sibling as usize;
            if !done[s] {
                done[s] = true;
                push_units(s, &mut out);
            }
            sibling = next[s];
        }
    }
    if let Some(entry) = &leading {
        for _ in 1..entry.copies {
            out.push(Arc::clone(&entry.block));
        }
    }
    for entry in grouped {
        for _ in 0..entry.copies {
            out.push(Arc::clone(&entry.block));
        }
    }
    out
}

/// Whether unit `at` is one of several copies of the same block (copies are
/// adjacent in the emission order).
fn is_copy(units: &[Arc<LiveBlock>], at: usize) -> bool {
    (at > 0 && Arc::ptr_eq(&units[at - 1], &units[at]))
        || (at + 1 < units.len() && Arc::ptr_eq(&units[at], &units[at + 1]))
}

/// Each extra copy of a block is its own single-block event so the gateway counts it.
fn stored_events(
    units: &[Arc<LiveBlock>],
    hybrid_non_main: &[u32],
    window_signals: &[SignalGroup],
    events: &mut Vec<common::KvCacheEvent>,
) {
    let mut start = 0;
    while start < units.len() {
        let mut end = start + 1;
        if !is_copy(units, start) {
            while end < units.len()
                && !is_copy(units, end)
                && units[end].parent() == Some(units[end - 1].hash)
                && units[end].tier == units[end - 1].tier
                && units[end].lane == units[end - 1].lane
                && units[end].block_size == units[end - 1].block_size
                && units[end].tokens.is_empty() == units[end - 1].tokens.is_empty()
                && Arc::ptr_eq(&units[end].tail, &units[end - 1].tail)
            {
                end += 1;
            }
        }
        events.push(stored_event(
            &units[start..end],
            hybrid_non_main,
            window_signals,
        ));
        start = end;
    }
}

fn stored_event(
    run: &[Arc<LiveBlock>],
    hybrid_non_main: &[u32],
    window_signals: &[SignalGroup],
) -> common::KvCacheEvent {
    let tail = &run[0].tail;
    let strip_tokens = run[0].lane != MAIN_LANE && hybrid_non_main.contains(&(run[0].lane - 1));
    let strip_group = run[0].lane == MAIN_LANE
        && tail.kv_cache_spec_kind.is_none()
        && tail
            .group_idx
            .is_some_and(|group| hybrid_non_main.contains(&group));
    let signal = (!strip_group
        && run[0].lane == MAIN_LANE
        && tail.kv_cache_spec_kind.is_none()
        && run.iter().all(|block| !block.tokens.is_empty()))
    .then(|| {
        tail.group_idx
            .and_then(|group| window_signals.iter().find(|(g, _, _)| *g == group))
            .or(match window_signals {
                [sole] => Some(sole),
                _ => None,
            })
    })
    .flatten();
    let group_idx = if strip_group {
        None
    } else if let Some((group, _, _)) = signal {
        Some(*group)
    } else {
        tail.group_idx
    };
    let kv_cache_spec_kind = signal
        .map(|(_, kind, _)| kind.clone())
        .or_else(|| tail.kv_cache_spec_kind.clone());
    let kv_cache_spec_sliding_window = match signal {
        Some((_, _, window)) => prefer_positive_window(*window, tail.kv_cache_spec_sliding_window),
        None => tail.kv_cache_spec_sliding_window,
    };
    common::KvCacheEvent {
        event_id: 0,
        data: Some(kv_cache_event::Data::Stored(common::KvBlocksStored {
            blocks: run
                .iter()
                .map(|block| common::KvBlock {
                    block_hash: block.hash,
                    token_ids: strip_tokens
                        .then(Vec::new)
                        .unwrap_or_else(|| block.tokens.to_vec()),
                    block_size: block.block_size,
                    lora_id: block.extras.as_ref().and_then(|e| e.lora_id),
                    cache_level: block.cache_level(),
                    extra_keys: block
                        .extras
                        .as_ref()
                        .map(|e| e.extra_keys.to_vec())
                        .unwrap_or_default(),
                })
                .collect(),
            parent_block_hash: run[0].parent(),
            tier: tail.tier,
            medium: tail.medium.clone(),
            group_idx,
            kv_cache_spec_kind,
            kv_cache_spec_sliding_window,
            locality: tail.locality,
            ownership: tail.ownership.clone(),
            session_id: tail.session_id.clone(),
            lora_name: tail.lora_name.clone(),
            cache_salt: tail.cache_salt.clone(),
            group_mask: tail.group_mask,
            block_hashes: Vec::new(),
            content_hashes: Vec::new(),
            block_size: 0,
        })),
    }
}

#[cfg(test)]
#[path = "../tests/unit/kv_state/tests.rs"]
mod tests;
