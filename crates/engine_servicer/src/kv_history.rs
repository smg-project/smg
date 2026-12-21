//! A bounded, contiguous history of relayed KV-event batches; a sequence the relay could not obtain
//! stays in its slot as a hole, and eviction always spares the newest entry.

use std::{collections::VecDeque, mem::size_of, sync::Arc};

use bytes::Bytes;
use prost::Message;
use smg_grpc_client::common_proto::{
    kv_block_extra_key, kv_cache_event, KvBlock, KvBlockExtraKey, KvBlocksStored, KvCacheEvent,
    KvCacheTier, KvEventBatch, NamedValue,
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
pub(crate) enum HistoryBatch {
    Encoded(EncodedBatch),
    Shared(Arc<KvEventBatch>, usize, bool),
}

impl HistoryBatch {
    fn shared(batch: Arc<KvEventBatch>) -> Self {
        let legacy_safe = !batch.events.iter().any(|e| {
            matches!(
                &e.data,
                Some(kv_cache_event::Data::Stored(s))
                    if s.blocks.is_empty()
                        && (!s.block_hashes.is_empty() || !s.content_hashes.is_empty())
            )
        });
        let bytes = batch_byte_estimate(&batch);
        Self::Shared(batch, bytes, legacy_safe)
    }

    fn len(&self) -> usize {
        match self {
            Self::Encoded(e) => e.len(),
            Self::Shared(_, bytes, _) => *bytes,
        }
    }

    fn legacy_safe(&self) -> bool {
        !matches!(self, Self::Shared(_, _, false))
    }

    pub(crate) fn decode_for(&self, content_hashes_only: bool) -> Option<KvEventBatch> {
        let mut batch = match self {
            Self::Encoded(e) => e.decode()?,
            Self::Shared(batch, _, _) => KvEventBatch::clone(batch),
        };
        if content_hashes_only {
            project_batch_prehashed(&mut batch);
        }
        Some(batch)
    }
}

pub(crate) fn project_batch_prehashed(batch: &mut KvEventBatch) {
    for event in &mut batch.events {
        if let Some(kv_cache_event::Data::Stored(s)) = &mut event.data {
            project_stored_prehashed(s);
        }
    }
}

fn project_stored_prehashed(stored: &mut KvBlocksStored) {
    if stored.blocks.is_empty() {
        return;
    }
    let blocks = std::mem::take(&mut stored.blocks);
    if matches!(
        stored
            .tier
            .and_then(|tier| KvCacheTier::try_from(tier).ok()),
        None | Some(KvCacheTier::Unspecified)
    ) {
        if let Some(lvl) = blocks.first().and_then(|b| b.cache_level) {
            stored.tier = Some(match lvl {
                0 => KvCacheTier::Device as i32,
                1 => KvCacheTier::Host as i32,
                2 => KvCacheTier::Disk as i32,
                _ => KvCacheTier::External as i32,
            });
        }
    }
    stored.block_size = blocks
        .first()
        .and_then(|b| u32::try_from(b.block_size).ok())
        .unwrap_or(0);
    stored.block_hashes = blocks.iter().map(|b| b.block_hash).collect();
    if blocks.iter().all(|b| !b.token_ids.is_empty()) {
        let seed = kv_index::salt::namespace_seed(
            stored.lora_name.as_deref(),
            stored.cache_salt.as_deref(),
        );
        stored.content_hashes = blocks
            .iter()
            .map(|b| kv_index::salt::content_hash_with_seed(&b.token_ids, seed).0)
            .collect();
    } else {
        stored.content_hashes.clear();
    }
}

fn cap_bytes<T>(cap: usize) -> usize {
    cap.saturating_mul(size_of::<T>())
}

fn opt_str_bytes(fields: &[Option<&String>]) -> usize {
    fields
        .iter()
        .map(|s| s.map_or(0, String::capacity))
        .fold(0, usize::saturating_add)
}

fn event_bytes(event: &KvCacheEvent) -> usize {
    match &event.data {
        Some(kv_cache_event::Data::Stored(s)) => {
            let mut n = cap_bytes::<i64>(s.block_hashes.capacity())
                .saturating_add(cap_bytes::<u64>(s.content_hashes.capacity()))
                .saturating_add(cap_bytes::<KvBlock>(s.blocks.capacity()))
                .saturating_add(opt_str_bytes(&[
                    s.medium.as_ref(),
                    s.kv_cache_spec_kind.as_ref(),
                    s.ownership.as_ref(),
                    s.session_id.as_ref(),
                    s.lora_name.as_ref(),
                    s.cache_salt.as_ref(),
                ]));
            for b in &s.blocks {
                n = n
                    .saturating_add(cap_bytes::<u32>(b.token_ids.capacity()))
                    .saturating_add(cap_bytes::<KvBlockExtraKey>(b.extra_keys.capacity()));
                for key in &b.extra_keys {
                    let extra = match &key.key {
                        Some(kv_block_extra_key::Key::Text(t)) => t.capacity(),
                        Some(kv_block_extra_key::Key::Blob(b)) => b.capacity(),
                        Some(kv_block_extra_key::Key::Multimodal(mm)) => mm.identifier.capacity(),
                        Some(kv_block_extra_key::Key::Number(_)) | None => 0,
                    };
                    n = n.saturating_add(extra);
                }
            }
            n
        }
        Some(kv_cache_event::Data::Removed(r)) => cap_bytes::<i64>(r.block_hashes.capacity())
            .saturating_add(opt_str_bytes(&[r.medium.as_ref(), r.ownership.as_ref()])),
        Some(kv_cache_event::Data::Cleared(c)) => opt_str_bytes(&[c.ownership.as_ref()]),
        None => 0,
    }
}

fn batch_byte_estimate(batch: &KvEventBatch) -> usize {
    let mut n = size_of::<KvEventBatch>()
        .saturating_add(cap_bytes::<KvCacheEvent>(batch.events.capacity()));
    for event in &batch.events {
        n = n.saturating_add(event_bytes(event));
    }
    if let Some(load) = &batch.load {
        n = n.saturating_add(cap_bytes::<NamedValue>(load.values.capacity()));
        for v in &load.values {
            n = n
                .saturating_add(v.name.capacity())
                .saturating_add(v.unit.capacity());
        }
        if let Some(d) = &load.disaggregation {
            n = n.saturating_add(d.mode.capacity());
        }
    }
    n
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Window {
    /// Nothing relayed yet.
    Empty,
    /// The batch after the cursor is older than the oldest one kept.
    Behind { oldest: u64 },
    /// A cursor past the newest sequence belongs to another publisher incarnation.
    Ahead { newest: u64 },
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
    pub(crate) fn complete_from_start_for(&self, content_hashes_only: bool) -> bool {
        !self.entries.is_empty()
            && self.first == 0
            && self.holes == 0
            && (content_hashes_only || self.flat_only == 0)
    }

    #[cfg(test)]
    pub(crate) fn complete_from_start(&self) -> bool {
        self.complete_from_start_for(false)
    }

    /// Append the batch for `seq`, which must be the next sequence (any when the history is
    /// empty). A non-contiguous append is a caller bug and is ignored.
    pub fn push(&mut self, seq: u64, encoded: EncodedBatch) {
        let bytes = encoded.len() + ENTRY_OVERHEAD;
        self.append(seq, Entry::Batch(HistoryBatch::Encoded(encoded)), bytes);
    }

    pub(crate) fn push_shared(&mut self, seq: u64, batch: Arc<KvEventBatch>) {
        let entry = HistoryBatch::shared(batch);
        let bytes = entry.len() + ENTRY_OVERHEAD;
        self.append(seq, Entry::Batch(entry), bytes);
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
        match &entry {
            Entry::Lost => self.holes += 1,
            Entry::Batch(batch) if !batch.legacy_safe() => self.flat_only += 1,
            Entry::Batch(_) => {}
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

    pub(crate) fn after_for(
        &self,
        cursor: u64,
        content_hashes_only: bool,
    ) -> Result<Vec<HistoryBatch>, Window> {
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
        if !content_hashes_only
            && self.flat_only > 0
            && self
                .entries
                .iter()
                .skip(skip)
                .any(|e| matches!(e, Entry::Batch(b) if !b.legacy_safe()))
        {
            return Err(Window::Behind { oldest });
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
