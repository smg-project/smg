//! Independent plain-map reference model for `WorkerGroups` and `apply_events`.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use kv_index::{
    chain_prefix_hash,
    salt::{content_hash_with_seed, namespace_seed},
    Cap, ContentHash, GroupKind, SequenceHash, StoredBlock,
};

use super::*;
use crate::common_proto::{
    kv_cache_event, KvBlocksRemoved, KvBlocksStored, KvCacheEvent, KvCacheLocality, KvCacheTier,
    KvEventBatch,
};

pub(super) const SEED_MULTI: u64 = 0x5EED_0001_A11C_E001;
pub(super) const SEED_CAP: u64 = 0x5EED_0002_A11C_E002;
pub(super) const SEED_CHAIN: u64 = 0x5EED_0003_A11C_E003;
pub(super) const SEED_GROUPS: u64 = 0x5EED_0004_A11C_E004;

pub(super) const MODEL_COPIES_CAP: u8 = 8;
pub(super) const MODEL_PENDING_CAP: usize = 1 << 20;
pub(super) const MODEL_MAX_GROUPS: u32 = 16;

pub(super) const EMPTY_CAP_HASH: i64 = 99;
pub(super) const PARTIAL_CAP_HASH: i64 = 97;
pub(super) const WIPE_ON_REM_HASH: i64 = 98;

pub(super) const MODEL_MAIN_KINDS: [&str; 3] =
    ["full_attention", "mla_attention", "sink_full_attention"];
pub(super) const MODEL_WINDOW_KINDS: [&str; 2] = ["sliding_window", "sliding_window_mla"];
pub(super) const ALL_PROBED_GROUPS: &[u32] = &[0, 1, 2, 3, 15, 16, 20, 63, 64, 100];
pub(super) const TRACKED_PROBED_GROUPS: &[u32] = &[0, 1, 2, 3, 15];
pub(super) const PROBED_HASHES: &[i64] = &[1, 2, 3, 4, 5, 6];

pub(super) struct Xoshiro {
    state: [u64; 4],
}

impl Xoshiro {
    pub(super) fn new(mut seed: u64) -> Self {
        let mut next = || {
            seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut word = seed;
            word = (word ^ (word >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            word = (word ^ (word >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            word ^ (word >> 31)
        };
        Self {
            state: [next(), next(), next(), next()],
        }
    }

    fn next_u64(&mut self) -> u64 {
        let result = self.state[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let shifted = self.state[1] << 17;
        self.state[2] ^= self.state[0];
        self.state[3] ^= self.state[1];
        self.state[1] ^= self.state[2];
        self.state[0] ^= self.state[3];
        self.state[2] ^= shifted;
        self.state[3] = self.state[3].rotate_left(45);
        result
    }

    pub(super) fn range(&mut self, upper: usize) -> usize {
        (self.next_u64() as usize) % upper
    }

    pub(super) fn pick<T: Copy>(&mut self, items: &[T]) -> T {
        items[self.range(items.len())]
    }

    pub(super) fn chance(&mut self, num: usize, den: usize) -> bool {
        self.range(den) < num
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct ModelGroup {
    pub(super) index: u32,
    pub(super) kind: GroupKind,
    pub(super) width: u32,
    pub(super) placed: u64,
    pub(super) unplaced: u64,
}

#[derive(Clone, Debug)]
pub(super) struct ModelNamed {
    prefix: SequenceHash,
    lingering: bool,
    copies: BTreeMap<u32, u8>,
}

#[derive(Clone, Debug, Default)]
pub(super) struct ModelGroups {
    pub(super) groups: Vec<ModelGroup>,
    pub(super) named: HashMap<SequenceHash, ModelNamed>,
    pub(super) pending: HashMap<SequenceHash, BTreeMap<u32, u8>>,
    pub(super) dropped: u64,
    pub(super) unnamed: u64,
    pub(super) incomplete: bool,
}

impl ModelGroups {
    fn group_at(&mut self, index: u32) -> usize {
        if let Some(pos) = self.groups.iter().position(|group| group.index == index) {
            return pos;
        }
        self.groups.push(ModelGroup {
            index,
            kind: GroupKind::Unknown,
            width: 0,
            placed: 0,
            unplaced: 0,
        });
        self.groups.len() - 1
    }

    fn knows(&self, index: u32) -> bool {
        self.groups.iter().any(|group| group.index == index)
    }

    pub(super) fn learn(&mut self, index: u32, kind: Option<GroupKind>, width: u32) {
        let at = self.group_at(index);
        let group = &mut self.groups[at];
        if let Some(new_kind) = kind {
            if group.kind == GroupKind::Unknown || new_kind != GroupKind::Unknown {
                group.kind = new_kind;
            }
        }
        group.width = group.width.max(width);
    }

    pub(super) fn main_stored(
        &mut self,
        parent: Option<SequenceHash>,
        blocks: &[(SequenceHash, ContentHash)],
    ) -> usize {
        let mut prev = match parent {
            Some(parent_hash) => match self.named.get(&parent_hash) {
                Some(entry) if !entry.lingering => Some(entry.prefix),
                _ => {
                    self.unnamed += blocks.len() as u64;
                    self.incomplete = true;
                    return 0;
                }
            },
            None => None,
        };
        let mut placed = 0;
        for &(hash, content) in blocks {
            let prefix = match prev {
                Some(parent_prefix) => chain_prefix_hash(parent_prefix, content),
                None => SequenceHash(content.0),
            };
            let entry = self.named.entry(hash).or_insert_with(|| ModelNamed {
                prefix,
                lingering: false,
                copies: BTreeMap::new(),
            });
            entry.prefix = prefix;
            entry.lingering = false;
            if let Some(pending_copies) = self.pending.remove(&hash) {
                let mut promoted = Vec::new();
                for (group, count) in pending_copies {
                    let cur = entry.copies.entry(group).or_insert(0);
                    *cur = cur.saturating_add(count).min(MODEL_COPIES_CAP);
                    promoted.push(group);
                }
                for group in promoted {
                    let at = self.group_at(group);
                    self.groups[at].placed += 1;
                }
                placed += 1;
            }
            prev = Some(prefix);
        }
        placed
    }

    pub(super) fn main_removed(&mut self, hashes: &[SequenceHash]) {
        for &hash in hashes {
            let remove_now = match self.named.get_mut(&hash) {
                Some(entry) if !entry.lingering => {
                    if entry.copies.is_empty() {
                        true
                    } else {
                        entry.lingering = true;
                        false
                    }
                }
                _ => false,
            };
            if remove_now {
                self.named.remove(&hash);
            }
        }
    }

    pub(super) fn stored(
        &mut self,
        groups_list: &[u32],
        hashes: &[SequenceHash],
    ) -> (usize, usize) {
        let tracked: Vec<u32> = groups_list
            .iter()
            .copied()
            .filter(|&group| group < MODEL_MAX_GROUPS)
            .collect();
        let (mut placed, mut unplaced) = (0usize, 0usize);
        for &hash in hashes {
            if tracked.is_empty() {
                unplaced += 1;
                continue;
            }
            if let Some(entry) = self.named.get_mut(&hash) {
                for &group in &tracked {
                    let cur = entry.copies.entry(group).or_insert(0);
                    *cur = cur.saturating_add(1).min(MODEL_COPIES_CAP);
                }
                placed += 1;
            } else {
                unplaced += 1;
                if self.pending.len() < MODEL_PENDING_CAP || self.pending.contains_key(&hash) {
                    let slot = self.pending.entry(hash).or_default();
                    for &group in &tracked {
                        let cur = slot.entry(group).or_insert(0);
                        *cur = cur.saturating_add(1).min(MODEL_COPIES_CAP);
                    }
                } else {
                    self.dropped += 1;
                }
            }
        }
        for &group in &tracked {
            let at = self.group_at(group);
            self.groups[at].placed += placed as u64;
            self.groups[at].unplaced += unplaced as u64;
        }
        (placed, unplaced)
    }

    pub(super) fn removed(&mut self, groups_list: &[u32], hashes: &[SequenceHash]) {
        let tracked: Vec<u32> = groups_list
            .iter()
            .copied()
            .filter(|&group| group < MODEL_MAX_GROUPS)
            .collect();
        if tracked.is_empty() {
            return;
        }
        for &hash in hashes {
            if let Some(entry) = self.named.get_mut(&hash) {
                for &group in &tracked {
                    if let Some(count) = entry.copies.get_mut(&group) {
                        *count -= 1;
                        if *count == 0 {
                            entry.copies.remove(&group);
                        }
                    }
                }
                if entry.lingering && entry.copies.is_empty() {
                    self.named.remove(&hash);
                }
            } else if let Some(slot) = self.pending.get_mut(&hash) {
                for &group in &tracked {
                    if let Some(count) = slot.get_mut(&group) {
                        *count -= 1;
                        if *count == 0 {
                            slot.remove(&group);
                        }
                    }
                }
                if slot.is_empty() {
                    self.pending.remove(&hash);
                }
            }
        }
    }

    pub(super) fn clear(&mut self) {
        self.named.clear();
        self.pending.clear();
        self.incomplete = false;
    }

    pub(super) fn restarted(&mut self) {
        let mut moving: Vec<(SequenceHash, BTreeMap<u32, u8>)> = self
            .named
            .drain()
            .filter(|(_, entry)| !entry.copies.is_empty())
            .map(|(hash, entry)| (hash, entry.copies))
            .collect();
        moving.sort_unstable_by_key(|(hash, _)| *hash);
        for (hash, copies) in moving {
            if self.pending.len() < MODEL_PENDING_CAP || self.pending.contains_key(&hash) {
                let slot = self.pending.entry(hash).or_default();
                for (group, count) in copies {
                    let cur = slot.entry(group).or_insert(0);
                    *cur = cur.saturating_add(count).min(MODEL_COPIES_CAP);
                }
            } else {
                self.dropped += 1;
            }
        }
        self.incomplete = false;
    }

    fn waiting(&mut self, groups_list: &[u32], hashes: &[SequenceHash]) -> usize {
        let tracked: Vec<u32> = groups_list
            .iter()
            .copied()
            .filter(|&group| group < MODEL_MAX_GROUPS)
            .collect();
        if tracked.is_empty() {
            return 0;
        }
        let mut queued = 0;
        for &hash in hashes {
            if self.pending.len() < MODEL_PENDING_CAP || self.pending.contains_key(&hash) {
                let slot = self.pending.entry(hash).or_default();
                for &group in &tracked {
                    slot.entry(group).or_insert(1);
                }
                queued += 1;
            } else {
                self.dropped += 1;
            }
        }
        queued
    }

    pub(super) fn retained_blocks(&self) -> usize {
        self.named
            .values()
            .filter(|entry| !entry.copies.is_empty())
            .map(|entry| entry.prefix)
            .collect::<BTreeSet<_>>()
            .len()
    }

    pub(super) fn cap(&self, prefixes: &[SequenceHash], depth: u32, block_size: usize) -> Cap {
        let block_size = block_size.max(1);
        if self.incomplete {
            return Cap { depth, by: None };
        }
        let mut cur = (depth as usize).min(prefixes.len());
        let mut by = None;
        if cur == 0 {
            return Cap { depth: 0, by };
        }
        let mut retained: HashMap<SequenceHash, BTreeSet<u32>> = HashMap::new();
        for entry in self.named.values() {
            if !entry.copies.is_empty() {
                retained
                    .entry(entry.prefix)
                    .or_default()
                    .extend(entry.copies.keys().copied());
            }
        }
        loop {
            let start = cur;
            for group in &self.groups {
                if group.index >= MODEL_MAX_GROUPS || group.placed == 0 {
                    continue;
                }
                match group.kind {
                    GroupKind::SlidingWindow { window } if window > 0 => {}
                    GroupKind::State => {}
                    _ => continue,
                }
                let span = if group.width == 0 {
                    1usize
                } else {
                    let width = group.width as usize;
                    if width >= block_size && width.is_multiple_of(block_size) {
                        width / block_size
                    } else {
                        continue;
                    }
                };
                let whole = cur / span;
                let has = |idx: usize| {
                    retained
                        .get(&prefixes[(idx + 1) * span - 1])
                        .is_some_and(|set| set.contains(&group.index))
                };
                let hit = match group.kind {
                    GroupKind::SlidingWindow { window } => {
                        let need = (window as usize - 1).div_ceil(span * block_size).max(1);
                        let mut run = 0usize;
                        let mut found = None;
                        for idx in (0..whole).rev() {
                            if has(idx) {
                                run += 1;
                                if run >= need {
                                    found = Some((idx + run) * span);
                                    break;
                                }
                            } else {
                                run = 0;
                            }
                        }
                        found.unwrap_or(run * span)
                    }
                    GroupKind::State => (0..whole)
                        .rev()
                        .find(|&idx| has(idx))
                        .map_or(0, |idx| (idx + 1) * span),
                    _ => cur,
                };
                if hit < cur {
                    cur = hit;
                    by = Some(group.index);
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

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct ModelShown {
    pub(super) non_main: BTreeSet<u32>,
    pub(super) main_signal: BTreeSet<u32>,
    pub(super) main_shown: bool,
    main_signal_first: u32,
}

fn model_foreign_owner(owner: Option<&str>) -> bool {
    owner.is_some_and(|name| name.eq_ignore_ascii_case("kvcr"))
}

fn model_remote(locality: Option<i32>) -> bool {
    locality == Some(KvCacheLocality::Remote as i32)
}

fn model_foreign_store(stored: &KvBlocksStored) -> bool {
    model_foreign_owner(stored.ownership.as_deref()) || model_remote(stored.locality)
}

fn model_tokenful(stored: &KvBlocksStored) -> bool {
    !stored.blocks.is_empty()
        && stored
            .blocks
            .iter()
            .all(|block| !block.token_ids.is_empty())
}

fn model_tier(tier: Option<i32>, cache_level: Option<i32>) -> Option<IndexedTier> {
    let resolved = match tier.and_then(|value| KvCacheTier::try_from(value).ok()) {
        Some(KvCacheTier::Unspecified) | None => match cache_level.unwrap_or(0) {
            0 => KvCacheTier::Device,
            1 => KvCacheTier::Host,
            2 => KvCacheTier::Disk,
            _ => KvCacheTier::External,
        },
        Some(value) => value,
    };
    match resolved {
        KvCacheTier::Unspecified | KvCacheTier::Device => Some(IndexedTier::Device),
        KvCacheTier::Host => Some(IndexedTier::Host),
        KvCacheTier::Disk | KvCacheTier::External => None,
    }
}

fn model_stored_tier(stored: &KvBlocksStored) -> Option<IndexedTier> {
    model_tier(
        stored.tier,
        stored.blocks.first().and_then(|block| block.cache_level),
    )
}

fn model_width(stored: &KvBlocksStored) -> Option<i32> {
    stored
        .blocks
        .first()
        .map(|block| block.block_size)
        .filter(|&width| width > 0)
}

fn model_group_kind(kind: Option<&str>, window: Option<u32>) -> Option<GroupKind> {
    let kind = kind?;
    Some(if MODEL_MAIN_KINDS.contains(&kind) {
        GroupKind::Main
    } else if MODEL_WINDOW_KINDS.contains(&kind) {
        GroupKind::SlidingWindow {
            window: window.unwrap_or(0),
        }
    } else if kind == "mamba" {
        GroupKind::State
    } else {
        GroupKind::Unknown
    })
}

pub(super) fn model_owned_clear(event: &KvCacheEvent) -> bool {
    matches!(
        &event.data,
        Some(kv_cache_event::Data::Cleared(cleared))
            if !model_foreign_owner(cleared.ownership.as_deref())
    )
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ModelAdmit {
    Main,
    MainSignal,
    Group(u32),
    MainAndGroup(u32),
    ForeignOwner,
    Remote,
    GroupNameless,
}

impl ModelShown {
    fn show_batch(&mut self, events: &[KvCacheEvent]) -> (Option<(u32, usize)>, bool) {
        let mut restarted = None;
        let mut hybrid = false;
        for event in events {
            if let Some(kv_cache_event::Data::Stored(stored)) = &event.data {
                if model_foreign_store(stored) {
                    continue;
                }
                let is_main = match (stored.kv_cache_spec_kind.as_deref(), stored.group_idx) {
                    (Some(kind), _) => MODEL_MAIN_KINDS.contains(&kind),
                    (None, None) => true,
                    (None, Some(_)) => false,
                };
                if is_main && !self.main_shown {
                    self.main_shown = true;
                    if !self.main_signal.is_empty() {
                        let count = self.main_signal.len();
                        let first = std::mem::take(&mut self.main_signal_first);
                        self.non_main.extend(std::mem::take(&mut self.main_signal));
                        restarted = Some((first, count));
                        hybrid = true;
                    }
                }
            }
        }
        for event in events {
            if let Some(kv_cache_event::Data::Stored(stored)) = &event.data {
                if model_foreign_store(stored) {
                    continue;
                }
                if let (Some(kind), Some(group)) =
                    (stored.kv_cache_spec_kind.as_deref(), stored.group_idx)
                {
                    if MODEL_MAIN_KINDS.contains(&kind) {
                        continue;
                    }
                    if self.main_shown || !model_tokenful(stored) {
                        self.non_main.insert(group);
                        hybrid = true;
                    } else {
                        if self.main_signal.is_empty() {
                            self.main_signal_first = group;
                        }
                        self.main_signal.insert(group);
                    }
                }
            }
        }
        (restarted, hybrid)
    }

    fn admit(
        &mut self,
        kind: Option<&str>,
        group_idx: Option<u32>,
        is_tokenful: bool,
        locality: Option<i32>,
        ownership: Option<&str>,
    ) -> ModelAdmit {
        if model_foreign_owner(ownership) {
            return ModelAdmit::ForeignOwner;
        }
        if model_remote(locality) {
            return ModelAdmit::Remote;
        }
        match (kind, group_idx) {
            (Some(kind), group) if MODEL_MAIN_KINDS.contains(&kind) => {
                self.main_shown = true;
                if let Some(group) = group {
                    self.non_main.remove(&group);
                }
                ModelAdmit::Main
            }
            (Some(_), Some(group)) if is_tokenful && !self.main_shown => {
                if self.main_signal.is_empty() {
                    self.main_signal_first = group;
                }
                self.main_signal.insert(group);
                ModelAdmit::MainSignal
            }
            (Some(_), Some(group)) => {
                self.non_main.insert(group);
                ModelAdmit::Group(group)
            }
            (Some(_), None) => ModelAdmit::GroupNameless,
            (None, Some(group)) => match (
                self.main_signal.contains(&group),
                self.non_main.contains(&group),
            ) {
                (true, true) => ModelAdmit::MainAndGroup(group),
                (false, true) => ModelAdmit::Group(group),
                _ => ModelAdmit::Main,
            },
            (None, None) => ModelAdmit::Main,
        }
    }

    fn is_group_store(&self, stored: &KvBlocksStored) -> bool {
        match (stored.kv_cache_spec_kind.as_deref(), stored.group_idx) {
            (Some(kind), Some(_)) => {
                !MODEL_MAIN_KINDS.contains(&kind) && (self.main_shown || !model_tokenful(stored))
            }
            (None, Some(group)) => {
                self.non_main.contains(&group) && !self.main_signal.contains(&group)
            }
            _ => false,
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct ModelCounters {
    pub(super) untracked_tier: u64,
    pub(super) group_stores: u64,
    pub(super) group_blocks: u64,
    pub(super) group_unplaced: u64,
    pub(super) group_removals: u64,
    pub(super) group_nameless: u64,
    pub(super) group_dropped: u64,
    pub(super) group_unnamed: u64,
    pub(super) group_view_late: u64,
    pub(super) tokenless_stores: u64,
    pub(super) window_only_stores: u64,
    pub(super) window_only_removals: u64,
    pub(super) main_signal_dropped: u64,
    pub(super) remote: u64,
    pub(super) foreign_owner: u64,
    pub(super) unknown_copy: u64,
    pub(super) duplicate_copies: u64,
    pub(super) capped_copies: u64,
    pub(super) parentless_stores: u64,
    pub(super) parentless_blocks: u64,
    pub(super) cap_refused_stores: u64,
    pub(super) cap_refused_blocks: u64,
    pub(super) sub_block_stores: u64,
    pub(super) sub_block_blocks: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ModelMode {
    StrictNoDefer,
    BarrierRuns,
}

#[derive(Clone, Debug)]
pub(super) struct ModelWorker {
    mode: ModelMode,
    allow_special_hashes: bool,
    pub(super) held: HashMap<SequenceHash, SequenceHash>,
    pub(super) copies: HashMap<SequenceHash, (u8, u8)>,
    pub(super) groups: Option<ModelGroups>,
    pub(super) shown: ModelShown,
    pub(super) block_of_record: i32,
    pub(super) record_before_clear: i32,
    pub(super) counters: ModelCounters,
    incarnation: u64,
}

impl ModelWorker {
    pub(super) fn new(mode: ModelMode, allow_special_hashes: bool) -> Self {
        Self {
            mode,
            allow_special_hashes,
            held: HashMap::new(),
            copies: HashMap::new(),
            groups: None,
            shown: ModelShown::default(),
            block_of_record: 0,
            record_before_clear: 0,
            counters: ModelCounters::default(),
            incarnation: 0,
        }
    }

    fn clear_worker(&mut self) {
        self.held.clear();
        if let Some(groups) = &mut self.groups {
            groups.clear();
        }
        self.copies.clear();
        self.record_before_clear = self.block_of_record;
        self.block_of_record = 0;
    }

    pub(super) fn apply_batch(&mut self, batch: &KvEventBatch) -> bool {
        if batch.publisher_incarnation != 0 {
            if self.incarnation != 0 && batch.publisher_incarnation != self.incarnation {
                self.clear_worker();
            }
            self.incarnation = batch.publisher_incarnation;
        }
        self.apply_events(&batch.events);
        batch.snapshot.is_none() && !batch.replayed && batch.timestamp > 0.0
    }

    pub(super) fn apply_events(&mut self, events: &[KvCacheEvent]) {
        let mut start = 0usize;
        for (idx, event) in events.iter().enumerate() {
            if model_owned_clear(event) {
                self.apply_segment(&events[start..idx]);
                self.apply_one_event(event, &mut Vec::new());
                start = idx + 1;
            }
        }
        if start < events.len() {
            self.apply_segment(&events[start..]);
        }
    }

    fn apply_segment(&mut self, events: &[KvCacheEvent]) {
        let (restarted, hybrid) = self.shown.show_batch(events);
        if let Some((group, group_count)) = restarted {
            let mut signal: Vec<SequenceHash> = self.held.keys().copied().collect();
            signal.sort_unstable();
            self.held.clear();
            self.copies.clear();
            self.counters.main_signal_dropped += signal.len() as u64;
            let view = self.groups.get_or_insert_with(ModelGroups::default);
            view.restarted();
            if group_count == 1 && group < MODEL_MAX_GROUPS {
                view.waiting(&[group], &signal);
            } else if !signal.is_empty() {
                self.counters.group_view_late += 1;
                view.incomplete = true;
            }
            self.counters.group_dropped = view.dropped;
        }
        if hybrid && self.groups.is_none() {
            let indexed = self.held.len();
            if indexed > 0 {
                self.counters.group_view_late += 1;
            }
            let view = self.groups.get_or_insert_with(ModelGroups::default);
            if indexed > 0 {
                view.incomplete = true;
            }
        }

        if self.mode == ModelMode::StrictNoDefer {
            let mut empty = Vec::new();
            for event in events {
                self.apply_one_event(event, &mut empty);
            }
            return;
        }

        let mut waiting: Vec<&KvCacheEvent> = Vec::new();
        for event in events {
            if let Some(kv_cache_event::Data::Stored(stored)) = &event.data {
                let deferrable = !model_foreign_store(stored)
                    && model_stored_tier(stored).is_some()
                    && self.shown.is_group_store(stored)
                    && stored
                        .group_idx
                        .is_some_and(|group| group < MODEL_MAX_GROUPS)
                    && !model_width(stored).is_some_and(|width| width < self.block_of_record);
                if deferrable {
                    if let (Some(_), Some(group)) =
                        (stored.kv_cache_spec_kind.as_deref(), stored.group_idx)
                    {
                        self.shown.non_main.insert(group);
                    }
                    waiting.push(event);
                    continue;
                }
            }
            if !waiting.is_empty() && self.is_rule_barrier(event, &waiting) {
                self.flush_waiting(&mut waiting);
            }
            self.apply_one_event(event, &mut waiting);
        }
        self.flush_waiting(&mut waiting);
    }

    fn is_rule_barrier(&self, event: &KvCacheEvent, waiting: &[&KvCacheEvent]) -> bool {
        match &event.data {
            Some(kv_cache_event::Data::Removed(removed)) => {
                if removed.block_hashes.is_empty()
                    || model_foreign_owner(removed.ownership.as_deref())
                    || model_remote(removed.locality)
                    || model_tier(removed.tier, removed.cache_level).is_none()
                {
                    return false;
                }
                !removed.group_idx.is_some_and(|group| {
                    self.shown.non_main.contains(&group)
                        && !self.shown.main_signal.contains(&group)
                        && group >= MODEL_MAX_GROUPS
                })
            }
            Some(kv_cache_event::Data::Stored(stored)) => {
                if model_foreign_store(stored) {
                    return false;
                }
                let is_main = stored
                    .kv_cache_spec_kind
                    .as_deref()
                    .is_some_and(|kind| MODEL_MAIN_KINDS.contains(&kind));
                if is_main
                    && stored
                        .group_idx
                        .is_some_and(|group| self.shown.non_main.contains(&group))
                {
                    return true;
                }
                if self.shown.is_group_store(stored)
                    || (stored.kv_cache_spec_kind.is_some()
                        && !is_main
                        && stored.group_idx.is_none())
                {
                    return false;
                }
                if model_stored_tier(stored).is_none() {
                    return false;
                }
                let Some(width) = model_width(stored) else {
                    return false;
                };
                waiting.iter().any(|queued| {
                    matches!(
                        &queued.data,
                        Some(kv_cache_event::Data::Stored(prev))
                            if model_width(prev).is_some_and(|pw| pw < width)
                    )
                })
            }
            _ => false,
        }
    }

    fn flush_waiting(&mut self, waiting: &mut Vec<&KvCacheEvent>) {
        let mut empty = Vec::new();
        for event in waiting.drain(..) {
            self.apply_one_event(event, &mut empty);
        }
    }

    fn apply_one_event(&mut self, event: &KvCacheEvent, waiting: &mut Vec<&KvCacheEvent>) {
        let Some(data) = &event.data else {
            return;
        };
        match data {
            kv_cache_event::Data::Stored(stored) => {
                match self.shown.admit(
                    stored.kv_cache_spec_kind.as_deref(),
                    stored.group_idx,
                    model_tokenful(stored),
                    stored.locality,
                    stored.ownership.as_deref(),
                ) {
                    ModelAdmit::Main | ModelAdmit::MainAndGroup(_) => {
                        self.apply_main_stored(stored, waiting);
                    }
                    ModelAdmit::MainSignal => {
                        self.counters.window_only_stores += 1;
                        self.apply_main_stored(stored, waiting);
                    }
                    ModelAdmit::Group(group) => self.apply_group_stored(stored, group),
                    ModelAdmit::ForeignOwner => self.counters.foreign_owner += 1,
                    ModelAdmit::Remote => self.counters.remote += 1,
                    ModelAdmit::GroupNameless => self.counters.group_nameless += 1,
                }
            }
            kv_cache_event::Data::Removed(removed) => {
                match self.shown.admit(
                    None,
                    removed.group_idx,
                    false,
                    removed.locality,
                    removed.ownership.as_deref(),
                ) {
                    ModelAdmit::Main | ModelAdmit::MainSignal => {
                        if removed
                            .group_idx
                            .is_some_and(|group| self.shown.main_signal.contains(&group))
                        {
                            self.counters.window_only_removals += 1;
                        }
                        self.apply_main_removed(removed);
                    }
                    ModelAdmit::MainAndGroup(group) => {
                        self.counters.window_only_removals += 1;
                        self.apply_main_removed(removed);
                        self.apply_group_removed(removed, group);
                    }
                    ModelAdmit::Group(group) => self.apply_group_removed(removed, group),
                    ModelAdmit::ForeignOwner => self.counters.foreign_owner += 1,
                    ModelAdmit::Remote => self.counters.remote += 1,
                    ModelAdmit::GroupNameless => self.counters.group_nameless += 1,
                }
            }
            kv_cache_event::Data::Cleared(cleared) => {
                if model_foreign_owner(cleared.ownership.as_deref()) {
                    self.counters.foreign_owner += 1;
                } else {
                    self.clear_worker();
                }
            }
        }
    }

    fn apply_main_stored(&mut self, stored: &KvBlocksStored, waiting: &mut Vec<&KvCacheEvent>) {
        if let (Some(group), Some(view)) = (stored.group_idx, &mut self.groups) {
            let is_main = stored
                .kv_cache_spec_kind
                .as_deref()
                .is_some_and(|kind| MODEL_MAIN_KINDS.contains(&kind));
            if is_main && view.knows(group) {
                view.learn(group, Some(GroupKind::Main), 0);
            }
        }
        let Some(tier) = model_stored_tier(stored) else {
            self.counters.untracked_tier += 1;
            return;
        };
        if let Some(width) = model_width(stored) {
            if self.record_before_clear > 0 {
                self.record_before_clear = 0;
            }
            if width > self.block_of_record {
                self.block_of_record = width;
            } else if width < self.block_of_record {
                self.counters.sub_block_stores += 1;
                self.counters.sub_block_blocks += stored.blocks.len() as u64;
                return;
            }
        }
        if stored.blocks.is_empty() {
            return;
        }
        if stored.blocks.iter().any(|block| block.token_ids.is_empty()) {
            self.counters.tokenless_stores += 1;
            return;
        }
        let parent = stored.parent_block_hash.map(SequenceHash::from);
        if parent.is_some_and(|parent_hash| !self.held.contains_key(&parent_hash)) {
            self.counters.parentless_stores += 1;
            self.counters.parentless_blocks += stored.blocks.len() as u64;
            if !self.held.is_empty() {
                for block in &stored.blocks {
                    let hash = SequenceHash::from(block.block_hash);
                    if self.held.contains_key(&hash) {
                        self.note_stored(&[hash], &[true], 0, tier);
                    }
                }
            }
            return;
        }

        let seed = namespace_seed(stored.lora_name.as_deref(), stored.cache_salt.as_deref());
        let blocks: Vec<StoredBlock> = stored
            .blocks
            .iter()
            .map(|block| StoredBlock {
                seq_hash: SequenceHash::from(block.block_hash),
                content_hash: content_hash_with_seed(&block.token_ids, seed),
            })
            .collect();
        let had_blocks = !self.held.is_empty();
        let was_indexed: Vec<bool> = blocks
            .iter()
            .map(|block| self.held.contains_key(&block.seq_hash))
            .collect();
        let hashes: Vec<SequenceHash> = blocks.iter().map(|block| block.seq_hash).collect();

        let cap_err: Option<usize> = if self.allow_special_hashes
            && blocks
                .first()
                .is_some_and(|block| block.seq_hash == SequenceHash::from(EMPTY_CAP_HASH))
        {
            self.held.clear();
            Some(0)
        } else {
            let take = if self.allow_special_hashes
                && blocks.len() >= 2
                && blocks
                    .first()
                    .is_some_and(|block| block.seq_hash == SequenceHash::from(PARTIAL_CAP_HASH))
            {
                1
            } else {
                blocks.len()
            };
            let mut prev = parent.and_then(|parent_hash| self.held.get(&parent_hash).copied());
            for block in &blocks[..take] {
                let prefix = match prev {
                    Some(parent_prefix) => chain_prefix_hash(parent_prefix, block.content_hash),
                    None => SequenceHash(block.content_hash.0),
                };
                self.held.insert(block.seq_hash, prefix);
                prev = Some(prefix);
            }
            (take < blocks.len()).then_some(take)
        };

        let placed_after = match cap_err {
            None => {
                self.note_stored(&hashes, &was_indexed, blocks.len(), tier);
                Some((parent, blocks.len()))
            }
            Some(placed) => {
                self.counters.cap_refused_stores += 1;
                self.counters.cap_refused_blocks += (blocks.len() - placed) as u64;
                if had_blocks && self.held.is_empty() {
                    if !waiting.is_empty() {
                        self.flush_waiting(waiting);
                    }
                    self.copies.clear();
                    if let Some(view) = &mut self.groups {
                        view.restarted();
                        self.counters.group_dropped = view.dropped;
                    }
                    None
                } else {
                    self.note_stored(&hashes, &was_indexed, placed, tier);
                    (placed > 0).then_some((parent, placed))
                }
            }
        };

        if let (Some((parent_hash, placed)), Some(view)) = (placed_after, &mut self.groups) {
            let named: Vec<(SequenceHash, ContentHash)> = blocks
                .iter()
                .take(placed)
                .map(|block| (block.seq_hash, block.content_hash))
                .collect();
            self.counters.group_blocks += view.main_stored(parent_hash, &named) as u64;
            self.counters.group_unnamed = view.unnamed;
        }
    }

    fn note_stored(
        &mut self,
        hashes: &[SequenceHash],
        was_indexed: &[bool],
        placed: usize,
        tier: IndexedTier,
    ) {
        if tier == IndexedTier::Device && self.copies.is_empty() && !was_indexed.contains(&true) {
            return;
        }
        for (idx, (&hash, &indexed)) in hashes.iter().zip(was_indexed).enumerate() {
            if idx >= placed && !indexed {
                continue;
            }
            let entry = match self.copies.entry(hash) {
                Entry::Occupied(occ) => occ.into_mut(),
                Entry::Vacant(vac) => {
                    if tier == IndexedTier::Device && !indexed {
                        continue;
                    }
                    vac.insert((u8::from(indexed), 0))
                }
            };
            let count = match tier {
                IndexedTier::Device => &mut entry.0,
                IndexedTier::Host => &mut entry.1,
            };
            if *count > 0 {
                self.counters.duplicate_copies += 1;
            }
            if *count < MODEL_COPIES_CAP {
                *count += 1;
            } else {
                self.counters.capped_copies += 1;
            }
        }
    }

    fn apply_group_stored(&mut self, stored: &KvBlocksStored, group: u32) {
        if model_stored_tier(stored).is_none() {
            self.counters.untracked_tier += 1;
            return;
        }
        let width = stored
            .blocks
            .first()
            .map_or(0, |block| block.block_size)
            .max(0);
        if width > 0 && self.block_of_record > 0 && width < self.block_of_record {
            self.counters.sub_block_stores += 1;
            self.counters.sub_block_blocks += stored.blocks.len() as u64;
            return;
        }
        let view = self.groups.get_or_insert_with(ModelGroups::default);
        let kind = model_group_kind(
            stored.kv_cache_spec_kind.as_deref(),
            stored.kv_cache_spec_sliding_window,
        );
        if group < MODEL_MAX_GROUPS {
            view.learn(group, kind, width as u32);
        }
        let hashes: Vec<SequenceHash> = stored
            .blocks
            .iter()
            .map(|block| SequenceHash::from(block.block_hash))
            .collect();
        let (placed, unplaced) = view.stored(&[group], &hashes);
        self.counters.group_stores += 1;
        self.counters.group_blocks += placed as u64;
        self.counters.group_unplaced += unplaced as u64;
        self.counters.group_dropped = view.dropped;
    }

    fn apply_group_removed(&mut self, removed: &KvBlocksRemoved, group: u32) {
        if model_tier(removed.tier, removed.cache_level).is_none() {
            self.counters.untracked_tier += 1;
            return;
        }
        self.counters.group_removals += 1;
        if let Some(view) = &mut self.groups {
            let hashes: Vec<SequenceHash> = removed
                .block_hashes
                .iter()
                .map(|&hash| SequenceHash::from(hash))
                .collect();
            view.removed(&[group], &hashes);
        }
    }

    fn apply_main_removed(&mut self, removed: &KvBlocksRemoved) {
        let Some(tier) = model_tier(removed.tier, removed.cache_level) else {
            self.counters.untracked_tier += 1;
            return;
        };
        let mut released = Vec::new();
        for &raw in &removed.block_hashes {
            let hash = SequenceHash::from(raw);
            let evict = if tier == IndexedTier::Device && self.copies.is_empty() {
                true
            } else {
                match self.copies.get_mut(&hash) {
                    Some(entry) => {
                        let count = match tier {
                            IndexedTier::Device => &mut entry.0,
                            IndexedTier::Host => &mut entry.1,
                        };
                        if *count == 0 {
                            self.counters.unknown_copy += 1;
                            false
                        } else {
                            *count -= 1;
                            if entry.0 == 0 && entry.1 == 0 {
                                self.copies.remove(&hash);
                                true
                            } else {
                                false
                            }
                        }
                    }
                    None => match tier {
                        IndexedTier::Device => true,
                        IndexedTier::Host => {
                            self.counters.unknown_copy += 1;
                            false
                        }
                    },
                }
            };
            if evict {
                released.push(hash);
            }
        }
        let mut wipe = false;
        for &hash in &released {
            if self.allow_special_hashes && hash == SequenceHash::from(WIPE_ON_REM_HASH) {
                wipe = true;
            }
            self.held.remove(&hash);
        }
        if wipe {
            self.held.clear();
        }
        if let Some(view) = &mut self.groups {
            view.main_removed(&released);
        }
    }

    pub(super) fn score(&self, prefixes: &[SequenceHash]) -> u32 {
        let held_prefixes: BTreeSet<SequenceHash> = self.held.values().copied().collect();
        let mut depth = 0u32;
        for prefix in prefixes {
            if held_prefixes.contains(prefix) {
                depth += 1;
            } else {
                break;
            }
        }
        depth
    }
}
