//! A bounded, contiguous history of relayed KV-event batches; a sequence the relay could not obtain
//! stays in its slot as a hole, and eviction always spares the newest entry.

use std::collections::VecDeque;

use bytes::Bytes;
use prost::Message;
use smg_grpc_client::common_proto::KvEventBatch;
use tracing::error;

enum Entry {
    Batch(EncodedBatch),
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
            .map(|first| first + self.entries.len() as u64 - 1)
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

    pub(crate) fn fits(&self, q: &[&EncodedBatch], owed: &[EncodedBatch]) -> Option<()> {
        let qb: usize = q.iter().map(|b| b.len() + ENTRY_OVERHEAD).sum();
        let ob: usize = owed.iter().map(|b| b.len() + ENTRY_OVERHEAD).sum();
        (q.len() + owed.len() <= self.max_batches && qb + ob <= self.max_bytes).then_some(())
    }

    pub(crate) fn after(&self, cursor: u64) -> Result<Vec<EncodedBatch>, Window> {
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
