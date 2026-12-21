//! A bounded, contiguous history of relayed KV-event batches; a sequence the relay could not obtain
//! stays in its slot as a hole, and eviction always spares the newest entry.

use std::{collections::VecDeque, mem::size_of, sync::Arc};

use bytes::Bytes;
use kv_index::salt::{content_hash_with_seed, namespace_seed};
use prost::Message;
use smg_grpc_client::common_proto::{
    kv_cache_event, KvBlock, KvBlocksStored, KvCacheEvent, KvCacheTier, KvEventBatch, NamedValue,
};
use tracing::error;

enum Entry {
    Batch(HistoryBatch),
    Lost,
}

const ENTRY_OVERHEAD: usize = 96;

/// A relayed batch as the window keeps it: encoded once, decoded by each stream that replays it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EncodedBatch(Bytes);

impl EncodedBatch {
    /// Encodes `batch` into the bytes the window keeps; call it outside any lock.
    pub fn new(batch: &KvEventBatch) -> Self {
        Self(Bytes::from(batch.encode_to_vec()))
    }

    fn len(&self) -> usize {
        self.0.len()
    }

    /// The batch. `None` for bytes that do not decode: this module encoded them itself, so that
    /// is a defect, logged; the stream passes the slot over as it passes a hole.
    pub(crate) fn decode(&self) -> Option<KvEventBatch> {
        match KvEventBatch::decode(self.0.as_ref()) {
            Ok(batch) => Some(batch),
            Err(error) => {
                error!(
                    %error,
                    bytes = self.0.len(),
                    "a KV-event batch kept by the history does not decode"
                );
                None
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct HistoryBatch(BatchEntry);

#[derive(Clone, Debug, PartialEq)]
enum BatchEntry {
    Encoded(EncodedBatch),
    Shared {
        batch: Arc<KvEventBatch>,
        bytes: usize,
        legacy_safe: bool,
    },
}

impl HistoryBatch {
    fn len(&self) -> usize {
        match &self.0 {
            BatchEntry::Encoded(e) => e.len(),
            BatchEntry::Shared { bytes, .. } => *bytes,
        }
    }

    fn legacy_safe(&self) -> bool {
        match &self.0 {
            BatchEntry::Encoded(_) => true,
            BatchEntry::Shared { legacy_safe, .. } => *legacy_safe,
        }
    }

    pub(crate) fn decode_for(&self, flat: bool) -> Option<KvEventBatch> {
        let mut batch = match &self.0 {
            BatchEntry::Encoded(e) => e.decode()?,
            BatchEntry::Shared { batch, .. } => KvEventBatch::clone(batch),
        };
        if flat {
            project_batch_prehashed(&mut batch);
        }
        Some(batch)
    }
}

struct FlatStore {
    index: usize,
    tier: Option<i32>,
    block_size: u32,
    block_hashes: Vec<i64>,
    content_hashes: Vec<u64>,
    displaced: Vec<KvBlock>,
}

impl FlatStore {
    /// Wire contract with `smg_worker::kv_events::apply::apply_stored` and `common.proto`
    /// (`content_hashes`): XXH3-64 over LE `u32` tokens seeded by `kv_index::salt::namespace_seed`.
    fn from_stored(index: usize, stored: &KvBlocksStored) -> Option<Self> {
        let first = stored.blocks.first()?;
        let tier = match (
            stored.tier.and_then(|t| KvCacheTier::try_from(t).ok()),
            first.cache_level,
        ) {
            (None | Some(KvCacheTier::Unspecified), Some(l)) => Some(match l {
                0 => KvCacheTier::Device,
                1 => KvCacheTier::Host,
                2 => KvCacheTier::Disk,
                _ => KvCacheTier::External,
            } as i32),
            _ => stored.tier,
        };
        let block_size = u32::try_from(first.block_size).unwrap_or(0);
        let block_hashes = stored.blocks.iter().map(|b| b.block_hash).collect();
        let content_hashes = if stored.blocks.iter().all(|b| !b.token_ids.is_empty()) {
            let seed = namespace_seed(stored.lora_name.as_deref(), stored.cache_salt.as_deref());
            stored
                .blocks
                .iter()
                .map(|b| content_hash_with_seed(&b.token_ids, seed).0)
                .collect()
        } else {
            Vec::new()
        };
        Some(Self {
            index,
            tier,
            block_size,
            block_hashes,
            content_hashes,
            displaced: Vec::new(),
        })
    }

    fn caps(&self) -> (usize, usize) {
        (self.block_hashes.capacity(), self.content_hashes.capacity())
    }

    fn apply_to(&mut self, events: &mut [KvCacheEvent]) {
        if let Some(kv_cache_event::Data::Stored(s)) =
            events.get_mut(self.index).and_then(|e| e.data.as_mut())
        {
            self.swap_into(s);
        }
    }

    fn swap_into(&mut self, stored: &mut KvBlocksStored) {
        self.displaced = std::mem::take(&mut stored.blocks);
        stored.tier = self.tier;
        stored.block_size = self.block_size;
        stored.block_hashes = std::mem::take(&mut self.block_hashes);
        stored.content_hashes = std::mem::take(&mut self.content_hashes);
    }
}

pub(crate) fn project_batch_prehashed(batch: &mut KvEventBatch) {
    for event in &mut batch.events {
        if let Some(kv_cache_event::Data::Stored(s)) = &mut event.data {
            if let Some(mut flat) = FlatStore::from_stored(0, s) {
                flat.swap_into(s);
            }
        }
    }
}

/// Off-lock pre-hashed projection and byte accounting; dropping frees displaced `KvBlock`s.
pub(crate) struct PreparedFlat {
    stores: Vec<FlatStore>,
    bytes: usize,
    legacy_safe: bool,
}

impl PreparedFlat {
    pub(crate) fn prepare(batch: &KvEventBatch) -> Self {
        let mut bytes =
            size_of::<KvEventBatch>() + batch.events.capacity() * size_of::<KvCacheEvent>();
        if let Some(l) = &batch.load {
            bytes += l.values.capacity() * size_of::<NamedValue>()
                + l.values
                    .iter()
                    .map(|v| v.name.capacity() + v.unit.capacity())
                    .sum::<usize>()
                + l.disaggregation.as_ref().map_or(0, |d| d.mode.capacity());
        }
        let mut legacy_safe = true;
        let mut stores = Vec::new();
        for (index, event) in batch.events.iter().enumerate() {
            bytes = bytes.saturating_add(match &event.data {
                Some(kv_cache_event::Data::Stored(s)) => {
                    let (hc, cc) = if let Some(flat) = FlatStore::from_stored(index, s) {
                        legacy_safe = false;
                        let caps = flat.caps();
                        stores.push(flat);
                        caps
                    } else {
                        legacy_safe &= s.block_hashes.is_empty() && s.content_hashes.is_empty();
                        (s.block_hashes.capacity(), s.content_hashes.capacity())
                    };
                    flat_store_bytes(hc, cc, s)
                }
                Some(kv_cache_event::Data::Removed(r)) => {
                    r.block_hashes.capacity() * size_of::<i64>()
                        + str_cap(r.medium.as_ref())
                        + str_cap(r.ownership.as_ref())
                }
                Some(kv_cache_event::Data::Cleared(c)) => str_cap(c.ownership.as_ref()),
                None => 0,
            });
        }
        Self {
            stores,
            bytes,
            legacy_safe,
        }
    }

    pub(crate) fn apply_in_place(
        &mut self,
        mut batch: KvEventBatch,
    ) -> (Arc<KvEventBatch>, HistoryBatch) {
        for store in &mut self.stores {
            store.apply_to(&mut batch.events);
        }
        let shared = Arc::new(batch);
        let entry = HistoryBatch(BatchEntry::Shared {
            batch: Arc::clone(&shared),
            bytes: self.bytes,
            legacy_safe: self.legacy_safe,
        });
        (shared, entry)
    }
}

fn str_cap(s: Option<&String>) -> usize {
    s.map_or(0, String::capacity)
}

fn flat_store_bytes(hashes_cap: usize, content_cap: usize, s: &KvBlocksStored) -> usize {
    hashes_cap * size_of::<i64>()
        + content_cap * size_of::<u64>()
        + str_cap(s.medium.as_ref())
        + str_cap(s.kv_cache_spec_kind.as_ref())
        + str_cap(s.ownership.as_ref())
        + str_cap(s.session_id.as_ref())
        + str_cap(s.lora_name.as_ref())
        + str_cap(s.cache_salt.as_ref())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Window {
    /// Nothing relayed yet.
    Empty,
    /// The batch after the cursor is older than the oldest one kept.
    Behind { oldest: u64 },
    /// A cursor past the newest sequence belongs to another publisher incarnation.
    Ahead { newest: u64 },
    /// Retained batches after the cursor omit token IDs and cannot serve a legacy subscriber.
    Tokenless,
}

pub struct History {
    first: u64,
    entries: VecDeque<Entry>,
    bytes: usize,
    holes: usize,
    flat_only: usize,
    max_batches: usize,
    max_bytes: usize,
}

impl History {
    pub fn new(max_batches: usize, max_bytes: usize) -> Self {
        Self {
            first: 0,
            entries: VecDeque::new(),
            bytes: 0,
            holes: 0,
            flat_only: 0,
            max_batches: max_batches.max(1),
            max_bytes,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub(crate) fn holes(&self) -> usize {
        self.holes
    }

    pub fn bytes(&self) -> usize {
        self.bytes
    }

    pub(crate) fn oldest(&self) -> Option<u64> {
        (!self.is_empty()).then_some(self.first)
    }

    pub(crate) fn newest(&self) -> Option<u64> {
        self.oldest()
            .map(|first| first + self.entries.len() as u64 - 1)
    }

    /// A subscriber without a cursor can take a nonempty, hole-free history starting at zero
    /// as the publisher's whole state.
    pub(crate) fn complete_from_start_for(&self, flat: bool) -> bool {
        !self.entries.is_empty()
            && self.first == 0
            && self.holes == 0
            && (flat || self.flat_only == 0)
    }

    #[cfg(test)]
    pub(crate) fn complete_from_start(&self) -> bool {
        self.complete_from_start_for(false)
    }

    /// Append the batch for `seq`, which must be the next sequence (any when the history is
    /// empty). A non-contiguous append is a caller bug and is ignored.
    pub fn push(&mut self, seq: u64, encoded: EncodedBatch) {
        self.push_entry(seq, HistoryBatch(BatchEntry::Encoded(encoded)));
    }

    pub(crate) fn push_entry(&mut self, seq: u64, entry: HistoryBatch) {
        let bytes = entry.len() + ENTRY_OVERHEAD;
        self.append(seq, Entry::Batch(entry), bytes);
    }

    #[cfg(test)]
    pub(crate) fn push_flat(&mut self, seq: u64, batch: KvEventBatch) -> Arc<KvEventBatch> {
        let mut prepared = PreparedFlat::prepare(&batch);
        let (shared, entry) = prepared.apply_in_place(batch);
        self.push_entry(seq, entry);
        shared
    }

    pub(crate) fn push_lost(&mut self, seq: u64) {
        self.append(seq, Entry::Lost, ENTRY_OVERHEAD);
    }

    /// Only the newest `max_batches` can stay, so a run longer than that starts the window over at
    /// the slots that would have survived.
    pub(crate) fn push_lost_range(&mut self, from: u64, to: u64) {
        if to < from {
            return;
        }
        let mut from = from;
        if to - from + 1 > self.max_batches as u64 {
            self.clear();
            from = to + 1 - self.max_batches as u64;
        }
        for seq in from..=to {
            self.push_lost(seq);
        }
    }

    fn append(&mut self, seq: u64, entry: Entry, bytes: usize) {
        if let Some(newest) = self.newest() {
            if seq != newest + 1 {
                return;
            }
        } else {
            self.first = seq;
        }
        if matches!(entry, Entry::Lost) {
            self.holes += 1;
        } else if matches!(&entry, Entry::Batch(b) if !b.legacy_safe()) {
            self.flat_only += 1;
        }
        self.entries.push_back(entry);
        self.bytes += bytes;
        self.evict();
    }

    fn evict(&mut self) {
        while self.entries.len() > self.max_batches
            || (self.bytes > self.max_bytes && self.entries.len() > 1)
        {
            let Some(entry) = self.entries.pop_front() else {
                break;
            };
            self.first += 1;
            match entry {
                Entry::Batch(encoded) => {
                    if !encoded.legacy_safe() {
                        self.flat_only -= 1;
                    }
                    self.bytes = self.bytes.saturating_sub(encoded.len() + ENTRY_OVERHEAD);
                }
                Entry::Lost => {
                    self.holes -= 1;
                    self.bytes = self.bytes.saturating_sub(ENTRY_OVERHEAD);
                }
            }
        }
    }

    pub(crate) fn clear(&mut self) {
        self.entries.clear();
        self.bytes = 0;
        self.holes = 0;
        self.flat_only = 0;
        self.first = 0;
    }

    pub(crate) fn after_for(&self, cursor: u64, flat: bool) -> Result<Vec<HistoryBatch>, Window> {
        let (Some(oldest), Some(newest)) = (self.oldest(), self.newest()) else {
            return Err(Window::Empty);
        };
        if cursor > newest {
            return Err(Window::Ahead { newest });
        }
        let want = cursor + 1;
        if want < oldest {
            return Err(Window::Behind { oldest });
        }
        let skip = (want - oldest) as usize;
        if !flat
            && self.flat_only > 0
            && self
                .entries
                .iter()
                .skip(skip)
                .any(|e| matches!(e, Entry::Batch(b) if !b.legacy_safe()))
        {
            return Err(Window::Tokenless);
        }
        Ok(self.batches(skip))
    }

    #[cfg(test)]
    pub(crate) fn after(&self, cursor: u64) -> Result<Vec<HistoryBatch>, Window> {
        self.after_for(cursor, false)
    }

    /// Every batch in the window, holes skipped.
    pub(crate) fn all(&self) -> Vec<HistoryBatch> {
        self.batches(0)
    }

    fn batches(&self, skip: usize) -> Vec<HistoryBatch> {
        self.entries
            .iter()
            .skip(skip)
            .filter_map(|entry| match entry {
                Entry::Batch(encoded) => Some(encoded.clone()),
                Entry::Lost => None,
            })
            .collect()
    }
}

#[cfg(test)]
#[path = "../tests/unit/kv_history/tests.rs"]
mod tests;
