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

pub(crate) type Retired = Vec<Arc<KvEventBatch>>;

#[derive(Clone, Debug, PartialEq)]
enum BatchEntry {
    Encoded(EncodedBatch),
    Shared {
        batch: Arc<KvEventBatch>,
        bytes: usize,
        legacy_safe: bool,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct HistoryBatch(BatchEntry);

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

    pub(crate) fn decode(&self) -> Option<KvEventBatch> {
        match &self.0 {
            BatchEntry::Encoded(e) => e.decode(),
            BatchEntry::Shared { batch, .. } => Some(KvEventBatch::clone(batch)),
        }
    }

    #[cfg(test)]
    pub(crate) fn decode_for(&self, flat: bool) -> Option<KvEventBatch> {
        let mut batch = self.decode()?;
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
    fn from_stored(index: usize, s: &KvBlocksStored) -> Option<Self> {
        let first = s.blocks.first()?;
        let t = s.tier.and_then(|t| KvCacheTier::try_from(t).ok());
        let tier = match (t, first.cache_level) {
            (None | Some(KvCacheTier::Unspecified), Some(0)) => Some(KvCacheTier::Device as i32),
            (None | Some(KvCacheTier::Unspecified), Some(1)) => Some(KvCacheTier::Host as i32),
            (None | Some(KvCacheTier::Unspecified), Some(2)) => Some(KvCacheTier::Disk as i32),
            (None | Some(KvCacheTier::Unspecified), Some(_)) => Some(KvCacheTier::External as i32),
            _ => s.tier,
        };
        let content_hashes = if s.blocks.iter().all(|b| !b.token_ids.is_empty()) {
            let seed = namespace_seed(s.lora_name.as_deref(), s.cache_salt.as_deref());
            let hash = |b: &KvBlock| content_hash_with_seed(&b.token_ids, seed).0;
            s.blocks.iter().map(hash).collect()
        } else {
            Vec::new()
        };
        Some(Self {
            index,
            tier,
            block_size: u32::try_from(first.block_size).unwrap_or(0),
            block_hashes: s.blocks.iter().map(|b| b.block_hash).collect(),
            content_hashes,
            displaced: Vec::new(),
        })
    }

    fn caps(&self) -> (usize, usize) {
        (self.block_hashes.capacity(), self.content_hashes.capacity())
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
            let cap = |x: &NamedValue| x.name.capacity() + x.unit.capacity();
            let v: usize = l.values.iter().map(cap).sum();
            let m = l.disaggregation.as_ref().map_or(0, |d| d.mode.capacity());
            bytes += l.values.capacity() * size_of::<NamedValue>() + v + m;
        }
        let c = |s: &Option<String>| s.as_ref().map_or(0, String::capacity);
        let (mut legacy_safe, mut stores) = (true, Vec::new());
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
                    let sc = c(&s.medium) + c(&s.kv_cache_spec_kind) + c(&s.ownership);
                    let sc = sc + c(&s.session_id) + c(&s.lora_name) + c(&s.cache_salt);
                    hc * size_of::<i64>() + cc * size_of::<u64>() + sc
                }
                Some(kv_cache_event::Data::Removed(r)) => {
                    r.block_hashes.capacity() * size_of::<i64>() + c(&r.medium) + c(&r.ownership)
                }
                Some(kv_cache_event::Data::Cleared(cl)) => c(&cl.ownership),
                None => 0,
            });
        }
        Self {
            stores,
            bytes,
            legacy_safe,
        }
    }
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
        self.oldest() == Some(0) && self.holes == 0 && (flat || self.flat_only == 0)
    }

    #[cfg(test)]
    pub(crate) fn complete_from_start(&self) -> bool {
        self.complete_from_start_for(false)
    }

    /// Append the batch for `seq`, which must be the next sequence (any when the history is
    /// empty). A non-contiguous append is a caller bug and is ignored.
    pub fn push(&mut self, seq: u64, encoded: EncodedBatch) {
        let _ = self.push_encoded(seq, encoded);
    }

    pub(crate) fn push_encoded(&mut self, seq: u64, encoded: EncodedBatch) -> Retired {
        self.push_entry(seq, HistoryBatch(BatchEntry::Encoded(encoded)))
    }

    pub(crate) fn push_prepared(
        &mut self,
        seq: u64,
        prep: &mut PreparedFlat,
        mut batch: KvEventBatch,
    ) -> (Arc<KvEventBatch>, Retired) {
        for st in &mut prep.stores {
            let ev = batch.events.get_mut(st.index).and_then(|e| e.data.as_mut());
            if let Some(kv_cache_event::Data::Stored(s)) = ev {
                st.swap_into(s);
            }
        }
        let shared = Arc::new(batch);
        let entry = HistoryBatch(BatchEntry::Shared {
            batch: Arc::clone(&shared),
            bytes: prep.bytes,
            legacy_safe: prep.legacy_safe,
        });
        (shared, self.push_entry(seq, entry))
    }

    fn push_entry(&mut self, seq: u64, entry: HistoryBatch) -> Retired {
        let bytes = entry.len() + ENTRY_OVERHEAD;
        let mut out = Vec::new();
        self.append(seq, Entry::Batch(entry), bytes, &mut out);
        out
    }

    #[cfg(test)]
    pub(crate) fn push_flat(&mut self, seq: u64, batch: KvEventBatch) -> Arc<KvEventBatch> {
        let mut prepared = PreparedFlat::prepare(&batch);
        self.push_prepared(seq, &mut prepared, batch).0
    }

    #[cfg(test)]
    pub(crate) fn push_lost(&mut self, seq: u64) {
        self.append(seq, Entry::Lost, ENTRY_OVERHEAD, &mut Vec::new());
    }

    /// Only the newest `max_batches` can stay, so a run longer than that starts the window over at
    /// the slots that would have survived.
    pub(crate) fn push_lost_range(&mut self, from: u64, to: u64) -> Retired {
        let mut out = Vec::new();
        if to < from {
            return out;
        }
        let mut from = from;
        if to - from + 1 > self.max_batches as u64 {
            out = self.clear();
            from = to + 1 - self.max_batches as u64;
        }
        for seq in from..=to {
            self.append(seq, Entry::Lost, ENTRY_OVERHEAD, &mut out);
        }
        out
    }

    fn append(&mut self, seq: u64, entry: Entry, bytes: usize, out: &mut Retired) {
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
        self.evict(out);
    }

    fn evict(&mut self, out: &mut Retired) {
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
                    if let BatchEntry::Shared { batch, .. } = encoded.0 {
                        out.push(batch);
                    }
                }
                Entry::Lost => {
                    self.holes -= 1;
                    self.bytes = self.bytes.saturating_sub(ENTRY_OVERHEAD);
                }
            }
        }
    }

    pub(crate) fn clear(&mut self) -> Retired {
        let shared = |e| match e {
            Entry::Batch(HistoryBatch(BatchEntry::Shared { batch, .. })) => Some(batch),
            _ => None,
        };
        let out = self.entries.drain(..).filter_map(shared).collect();
        self.bytes = 0;
        self.holes = 0;
        self.flat_only = 0;
        self.first = 0;
        out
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
        let tok = |e: &Entry| matches!(e, Entry::Batch(b) if !b.legacy_safe());
        if !flat && self.flat_only > 0 && self.entries.iter().skip(skip).any(tok) {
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
