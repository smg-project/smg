//! A bounded, contiguous history of relayed KV-event batches; a sequence the relay could not obtain
//! stays in its slot as a hole, and eviction always spares the newest entry.

use std::collections::VecDeque;

use bytes::Bytes;
use prost::{
    encoding::{encode_key, encode_varint, encoded_len_varint, key_len, WireType},
    Message,
};
use smg_grpc_client::common_proto::{
    kv_cache_event, EngineLoad, KvBlock, KvBlocksStored, KvCacheEvent, KvEventBatch,
};
use tracing::error;

enum Entry {
    Batch(EncodedBatch),
    Lost,
}

const ENTRY_OVERHEAD: usize = 96;
const _: () = assert!(ENTRY_OVERHEAD >= size_of::<Entry>());

/// A relayed batch as the window keeps it: encoded once, shared by history and live subscribers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EncodedBatch {
    pub(crate) bytes: Bytes,
    pub(crate) dp_rank: Option<i32>,
    pub(crate) sequence: u64,
    pub(crate) replayed: bool,
    /// Length of fields 1..=7; both encoders write fields 8..=10 last.
    prefix_len: usize,
}

impl EncodedBatch {
    /// Encodes `batch` into the bytes the window keeps; call it outside any lock.
    pub fn new(batch: &KvEventBatch) -> Self {
        let bytes = if has_blocks(batch) {
            encode(batch)
        } else {
            batch.encode_to_vec()
        };
        let b = batch;
        let tail = tail_len(b.load.as_ref(), b.publisher_incarnation, b.replayed).1;
        Self {
            prefix_len: bytes.len() - tail,
            bytes: Bytes::from(bytes),
            dp_rank: b.dp_rank,
            sequence: b.sequence_number,
            replayed: b.replayed,
        }
    }

    fn len(&self) -> usize {
        self.bytes.len()
    }

    /// Shared encoded fields 1..=7 without per-stream tail fields (8..=10).
    pub(crate) fn wire_bytes(self) -> Bytes {
        let mut bytes = self.bytes;
        bytes.truncate(self.prefix_len);
        bytes
    }

    /// Decodes `bytes` into a `KvEventBatch`, logging and returning `None` on corruption.
    pub(crate) fn decode_bytes(bytes: &[u8]) -> Option<KvEventBatch> {
        match KvEventBatch::decode(bytes) {
            Ok(batch) => Some(batch),
            Err(error) => {
                error!(
                    %error,
                    bytes = bytes.len(),
                    "a KV-event batch kept by the history does not decode"
                );
                None
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn decode(&self) -> Option<KvEventBatch> {
        Self::decode_bytes(self.bytes.as_ref())
    }
}

pub(crate) fn tail_len(load: Option<&EngineLoad>, inc: u64, rep: bool) -> (Option<usize>, usize) {
    let load_len = load.map(Message::encoded_len);
    let total = load_len.map_or(0, |n| key_len(8) + encoded_len_varint(n as u64) + n)
        + usize::from(inc != 0) * (key_len(9) + encoded_len_varint(inc))
        + usize::from(rep) * (key_len(10) + encoded_len_varint(1));
    (load_len, total)
}

fn has_blocks(batch: &KvEventBatch) -> bool {
    batch.events.iter().any(|event| {
        matches!(
            &event.data,
            Some(kv_cache_event::Data::Stored(stored)) if !stored.blocks.is_empty()
        )
    })
}

/// `batch.encode_to_vec()`, byte for byte, written from the last field to the first. A message's
/// length stands before it, so prost, which writes forward, counts a block's token ids again for
/// each of the five lengths around them; here the length is known once the message is written.
#[inline(never)]
fn encode(batch: &KvEventBatch) -> Vec<u8> {
    let mut bytes = vec![0; batch.encoded_len()];
    let mut out = Backward {
        at: bytes.len(),
        bytes: &mut bytes,
    };
    let KvEventBatch {
        sequence_number,
        timestamp,
        ref events,
        dp_rank,
        snapshot,
        ref load,
        publisher_incarnation,
        replayed,
    } = *batch;
    if replayed {
        out.put_varint(10, 1);
    }
    if publisher_incarnation != 0 {
        out.put_varint(9, publisher_incarnation);
    }
    if let Some(load) = load {
        out.field(8, |out| out.put(load));
    }
    if let Some(snapshot) = snapshot {
        out.field(7, |out| out.put(&snapshot));
    }
    if let Some(dp_rank) = dp_rank {
        out.put_varint(4, dp_rank as i64 as u64);
    }
    for event in events.iter().rev() {
        let KvCacheEvent { event_id, ref data } = *event;
        out.field(3, |out| {
            if let Some(kv_cache_event::Data::Stored(stored)) = data {
                out.field(2, |out| out.put_stored(stored));
                if event_id != 0 {
                    out.put_varint(1, event_id);
                }
            } else {
                out.put(event);
            }
        });
    }
    out.put(&KvEventBatch {
        sequence_number,
        timestamp,
        ..KvEventBatch::default()
    });
    debug_assert_eq!(out.at, 0);
    bytes
}

/// Fills `bytes` from its end; what is written stands from `at` on.
struct Backward<'a> {
    bytes: &'a mut [u8],
    at: usize,
}

impl Backward<'_> {
    fn before(&mut self, len: usize) -> &mut [u8] {
        self.at -= len;
        &mut self.bytes[self.at..][..len]
    }

    fn put(&mut self, fields: &impl Message) {
        let mut place = self.before(fields.encoded_len());
        fields.encode_raw(&mut place);
    }

    fn put_varint(&mut self, tag: u32, value: u64) {
        let mut place = self.before(key_len(tag) + encoded_len_varint(value));
        encode_key(tag, WireType::Varint, &mut place);
        encode_varint(value, &mut place);
    }

    fn put_opt_str(&mut self, tag: u32, value: Option<&String>) {
        if let Some(value) = value {
            let bytes = value.as_bytes();
            self.field(tag, |out| out.before(bytes.len()).copy_from_slice(bytes));
        }
    }

    /// The length-delimited field `tag` around what `content` writes.
    fn field(&mut self, tag: u32, content: impl FnOnce(&mut Self)) {
        let end = self.at;
        content(self);
        let len = (end - self.at) as u64;
        let mut place = self.before(key_len(tag) + encoded_len_varint(len));
        encode_key(tag, WireType::LengthDelimited, &mut place);
        encode_varint(len, &mut place);
    }

    fn put_stored(&mut self, stored: &KvBlocksStored) {
        let KvBlocksStored {
            ref blocks,
            parent_block_hash,
            tier,
            ref medium,
            group_idx,
            ref kv_cache_spec_kind,
            kv_cache_spec_sliding_window,
            locality,
            ref ownership,
            ref session_id,
            ref lora_name,
            ref cache_salt,
            group_mask,
            ref block_hashes,
            ref content_hashes,
            block_size,
        } = *stored;
        if block_size != 0 {
            self.put_varint(16, u64::from(block_size));
        }
        if !content_hashes.is_empty() {
            self.field(15, |out| {
                for &hash in content_hashes.iter().rev() {
                    out.before(8).copy_from_slice(&hash.to_le_bytes());
                }
            });
        }
        if !block_hashes.is_empty() {
            self.field(14, |out| {
                for &hash in block_hashes.iter().rev() {
                    out.before(8).copy_from_slice(&hash.to_le_bytes());
                }
            });
        }
        if let Some(v) = group_mask {
            self.put_varint(13, v);
        }
        self.put_opt_str(12, cache_salt.as_ref());
        self.put_opt_str(11, lora_name.as_ref());
        self.put_opt_str(10, session_id.as_ref());
        self.put_opt_str(9, ownership.as_ref());
        if let Some(v) = locality {
            self.put_varint(8, v as i64 as u64);
        }
        if let Some(v) = kv_cache_spec_sliding_window {
            self.put_varint(7, u64::from(v));
        }
        self.put_opt_str(6, kv_cache_spec_kind.as_ref());
        if let Some(v) = group_idx {
            self.put_varint(5, u64::from(v));
        }
        self.put_opt_str(4, medium.as_ref());
        if let Some(v) = tier {
            self.put_varint(3, v as i64 as u64);
        }
        if let Some(v) = parent_block_hash {
            self.put_varint(2, v as u64);
        }
        for block in blocks.iter().rev() {
            self.field(1, |out| out.put_block(block));
        }
    }

    fn put_block(&mut self, block: &KvBlock) {
        let KvBlock {
            block_hash,
            ref token_ids,
            block_size,
            lora_id,
            cache_level,
            ref extra_keys,
        } = *block;
        for key in extra_keys.iter().rev() {
            self.field(6, |out| out.put(key));
        }
        if let Some(v) = cache_level {
            self.put_varint(5, v as i64 as u64);
        }
        if let Some(v) = lora_id {
            self.put_varint(4, v as u64);
        }
        if block_size != 0 {
            self.put_varint(3, block_size as i64 as u64);
        }
        if !token_ids.is_empty() {
            self.field(2, |out| out.put_ids(token_ids));
        }
        if block_hash != 0 {
            self.put_varint(1, block_hash as u64);
        }
    }

    /// Each id as one word that ends where the id's varint ends. The bytes under it are of what
    /// stands before, which is written later; the keys and lengths of the four fields around the
    /// ids are always there, so the word never starts before the buffer.
    fn put_ids(&mut self, ids: &[u32]) {
        const MORE: u64 = 0x0080_8080_8080_8080;
        for &id in ids.iter().rev() {
            let width = encoded_len_varint(id.into());
            // Opens a gap at the top of each byte: 7 bits of the id a byte.
            let groups = [0x7f_u64, 0x7fff, 0x7f_ffff, 0x7fff_ffff]
                .iter()
                .fold(u64::from(id), |word, low| word + (word & !low));
            let word = (groups << (64 - 8 * width)) + MORE;
            self.bytes[self.at - 8..][..8].copy_from_slice(&word.to_le_bytes());
            self.at -= width;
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
}

pub struct History {
    first: u64,
    entries: VecDeque<Entry>,
    bytes: usize,
    holes: usize,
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
            .map(|first| first + (self.entries.len() as u64 - 1))
    }

    /// A subscriber without a cursor can take a nonempty, hole-free history starting at zero
    /// as the publisher's whole state.
    pub(crate) fn complete_from_start(&self) -> bool {
        !self.entries.is_empty() && self.first == 0 && self.holes == 0
    }

    /// Append the batch for `seq`, which must be the next sequence (any when the history is
    /// empty). A non-contiguous append is a caller bug and is ignored.
    pub fn push(&mut self, seq: u64, encoded: EncodedBatch) {
        let bytes = encoded.len() + ENTRY_OVERHEAD;
        self.append(seq, Entry::Batch(encoded), bytes);
    }

    pub(crate) fn push_lost(&mut self, seq: u64) {
        self.append(seq, Entry::Lost, ENTRY_OVERHEAD);
    }

    /// Only the newest surviving slots can stay, so a run longer than that starts the window over
    /// at the slots that would have survived.
    pub(crate) fn push_lost_range(&mut self, from: u64, to: u64) {
        if to < from {
            return;
        }
        let cap = self
            .max_batches
            .min((self.max_bytes / ENTRY_OVERHEAD).max(1));
        let max_span = (cap - 1) as u64;
        let start = if to - from > max_span {
            self.clear();
            to - max_span
        } else {
            from
        };
        for seq in start..=to {
            self.push_lost(seq);
        }
    }

    fn append(&mut self, seq: u64, entry: Entry, bytes: usize) {
        if let Some(newest) = self.newest() {
            if newest.checked_add(1) != Some(seq) {
                return;
            }
        } else {
            self.first = seq;
        }
        // Evict before pushing so a full window reuses existing ring slots instead of doubling
        // `self.entries` capacity right before popping.
        self.evict_for(bytes);
        if matches!(entry, Entry::Lost) {
            self.holes += 1;
        }
        self.entries.push_back(entry);
        self.bytes += bytes;
    }

    fn evict_for(&mut self, incoming_bytes: usize) {
        while !self.entries.is_empty()
            && (self.entries.len() >= self.max_batches
                || self.bytes.saturating_add(incoming_bytes) > self.max_bytes)
        {
            let Some(entry) = self.entries.pop_front() else {
                break;
            };
            self.first += 1;
            match entry {
                Entry::Batch(encoded) => {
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
        self.first = 0;
    }

    pub(crate) fn after(&self, cursor: u64) -> Result<Vec<EncodedBatch>, Window> {
        let (Some(oldest), Some(newest)) = (self.oldest(), self.newest()) else {
            return Err(Window::Empty);
        };
        if cursor > newest {
            return Err(Window::Ahead { newest });
        }
        if cursor == newest {
            return Ok(Vec::new());
        }
        let want = cursor + 1;
        if want < oldest {
            return Err(Window::Behind { oldest });
        }
        let skip = (want - oldest) as usize;
        Ok(self.batches(skip))
    }

    /// Batches after `cursor` when the suffix is in-window with no `Entry::Lost` holes.
    pub(crate) fn unbroken_after(&self, cursor: u64) -> Option<Vec<EncodedBatch>> {
        let (oldest, newest) = (self.oldest()?, self.newest()?);
        if cursor > newest {
            return None;
        }
        if cursor == newest {
            return Some(Vec::new());
        }
        let want = cursor + 1;
        if want < oldest {
            return None;
        }
        let skip = (want - oldest) as usize;
        if self.holes > 0
            && self
                .entries
                .iter()
                .skip(skip)
                .any(|entry| matches!(entry, Entry::Lost))
        {
            return None;
        }
        Some(self.batches(skip))
    }

    /// Every batch in the window, holes skipped.
    pub(crate) fn all(&self) -> Vec<EncodedBatch> {
        self.batches(0)
    }

    fn batches(&self, skip: usize) -> Vec<EncodedBatch> {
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
