use std::{
    collections::VecDeque,
    sync::atomic::{AtomicU64, Ordering},
    time::{Duration, Instant},
};

use dashmap::{mapref::entry::Entry, DashMap};
use parking_lot::Mutex;

use crate::{FRAME_OVERHEAD, GEN_BYTES};

pub(crate) struct OccSlot {
    pub(crate) slot: u32,
    pub(crate) at: Instant,
}

pub(crate) struct SlotPool {
    base: usize,
    slot_bytes: usize,
    /// FIFO, not LIFO: round-robin reuse maximizes the time before a freed slot is re-leased,
    /// widening the window for a slow worker READ.
    free: Mutex<VecDeque<u32>>,
    occupied: DashMap<i64, OccSlot>,
    /// Starts at 1, so a never-written slot (gen 0 in the zeroed arena) matches no descriptor.
    gen: AtomicU64,
}

impl SlotPool {
    pub(crate) fn new(base: usize, slot_bytes: usize, n_slots: usize) -> SlotPool {
        SlotPool {
            base,
            slot_bytes,
            free: Mutex::new((0..n_slots as u32).collect()),
            occupied: DashMap::new(),
            gen: AtomicU64::new(1),
        }
    }

    /// Returns `None` if the framed image exceeds `slot_bytes`, `slot_key` is already occupied, or
    /// no slot is free (caller -> inline).
    pub(crate) fn lease_and_write(
        &self,
        slot_key: i64,
        bytes: &[u8],
        now: Instant,
    ) -> Option<(u32, u64, u64)> {
        if bytes
            .len()
            .checked_add(FRAME_OVERHEAD)
            .is_none_or(|n| n > self.slot_bytes)
        {
            return None;
        }
        let slot = self.free.lock().pop_front()?;
        let addr = self.base + slot as usize * self.slot_bytes;
        // Relaxed: only uniqueness counts; the descriptor ship orders the write for the worker.
        let gen = self.gen.fetch_add(1, Ordering::Relaxed);
        let gen_le = gen.to_le_bytes();
        // SAFETY: `slot` is exclusively leased, its frame lies within the arena and no other leased
        // slot, and the worker reads only after the descriptor ships; write header gen first,
        // trailer gen last (seqlock).
        #[expect(
            unsafe_code,
            reason = "seqlock gen-stamp write into the pre-registered NIXL slot arena"
        )]
        unsafe {
            let p = addr as *mut u8;
            std::ptr::copy_nonoverlapping(gen_le.as_ptr(), p, GEN_BYTES);
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), p.add(GEN_BYTES), bytes.len());
            std::ptr::copy_nonoverlapping(
                gen_le.as_ptr(),
                p.add(GEN_BYTES + bytes.len()),
                GEN_BYTES,
            );
        }
        let inserted = match self.occupied.entry(slot_key) {
            Entry::Vacant(vacant) => {
                vacant.insert(OccSlot { slot, at: now });
                true
            }
            Entry::Occupied(_) => false,
        };
        if !inserted {
            self.free.lock().push_back(slot);
            return None;
        }
        Some((slot, addr as u64, gen))
    }

    pub(crate) fn free_slot_key(&self, slot_key: i64) {
        if let Some((_key, occ)) = self.occupied.remove(&slot_key) {
            self.free.lock().push_back(occ.slot);
        }
    }

    fn reap_if_stale(&self, slot_key: i64, now: Instant, ttl: Duration) -> bool {
        let removed = self.occupied.remove_if(&slot_key, |_, occ| {
            now.saturating_duration_since(occ.at) >= ttl
        });
        let Some((_key, occ)) = removed else {
            return false;
        };
        self.free.lock().push_back(occ.slot);
        true
    }

    pub(crate) fn reap_stale(&self, now: Instant, ttl: Duration) -> usize {
        let stale: Vec<i64> = self
            .occupied
            .iter()
            .filter(|e| now.saturating_duration_since(e.value().at) >= ttl)
            .map(|e| *e.key())
            .collect();
        stale
            .into_iter()
            .filter(|&key| self.reap_if_stale(key, now, ttl))
            .count()
    }
}

#[cfg(test)]
#[path = "../tests/unit/slot_pool/tests.rs"]
mod tests;
