//! A run's pair of hash arrays in the word arena, the content hashes and the engine hashes,
//! taken, shared and freed as one. A pair that fits the words one allocation may take is one
//! allocation behind one header,
//! `[used | capacity << 32][refs][content; capacity][engine; capacity]`; a longer pair is two
//! hash arrays, each behind its header, the content array's counting the runs for both.

use super::*;

impl WordArena {
    /// The free lists of pairs, behind those of single arrays in `free_arrays`.
    fn free_pairs(&self) -> &[SegQueue<u32>] {
        &self.free_arrays[ARRAY_CLASSES..]
    }

    /// A run's two hash arrays, `contents` and `engines` of one length, each with room for at
    /// least `capacity`; returns the two data starts, or `None` where the arena is at its end.
    /// A pair that fits the words one allocation may take is one allocation behind one header:
    /// each array has the capacity of the class the pair is given, which may be larger than
    /// `capacity`, and the engine array starts that many words after the content array's
    /// start. A longer pair is laid as two arrays, each with its header, so the longest run is
    /// the one `array_fits` allows. In both forms the content array's header counts the runs
    /// sharing the pair and claims room for both; `pair_release` tells the two forms apart by
    /// where the engine array starts.
    pub(super) fn alloc_pair(
        &self,
        contents: impl ExactSizeIterator<Item = u64>,
        engines: impl ExactSizeIterator<Item = u64>,
        capacity: usize,
    ) -> Option<(u32, u32)> {
        let len = contents.len();
        debug_assert_eq!(len, engines.len(), "one engine hash a content hash");
        let wanted = array_class(capacity.max(len).max(8));
        if 2 * class_capacity(wanted) + 2 > self.cap_words {
            let block = self.alloc_array(contents, capacity)?;
            // The engine array must hold at least what the content array can: an in-place
            // append claims room from the content array's header and writes both.
            let Some(engine) = self.alloc_array(engines, self.array_capacity(block)) else {
                self.array_release(block);
                return None;
            };
            return Some((block, engine));
        }
        // A freed pair of the wanted class, else of one of the `ARRAY_FIT_SPAN` classes above
        // it, as an array's.
        let (class, recycled) = (wanted..ARRAY_CLASSES.min(wanted + ARRAY_FIT_SPAN + 1))
            .find_map(|class| Self::freed(&self.free_pairs()[class]).map(|start| (class, start)))
            .unwrap_or((wanted, 0));
        let capacity = class_capacity(class);
        let start = if recycled == 0 {
            self.bump(2 * capacity + 2)?
        } else {
            recycled
        };
        let block = start + 2;
        let engine = block + capacity as u32;
        for (slot, hash) in self.words(block, len).iter().zip(contents) {
            slot.store(hash, Ordering::Relaxed);
        }
        for (slot, hash) in self.words(engine, len).iter().zip(engines) {
            slot.store(hash, Ordering::Relaxed);
        }
        self.word(start + 1).store(1, Ordering::Relaxed);
        self.word(start)
            .store(pack(len as u32, capacity as u32), Ordering::Release);
        Some((block, engine))
    }

    /// One run fewer uses this pair; the last one frees it, as one block or, where it was laid
    /// as two arrays, as those.
    pub(super) fn pair_release(&self, block: u32, engine: u32) {
        if block == NONE {
            return;
        }
        if self.word(block - 1).fetch_sub(1, Ordering::AcqRel) == 1 {
            let (_, capacity) = unpack(self.array_header(block).load(Ordering::Relaxed));
            let class = array_class(capacity as usize);
            // Summed in `u64`: the content array of a pair laid as two arrays may be the
            // arena's last words, and its start and capacity then sum to 2^32, where no engine
            // array starts.
            if u64::from(engine) == u64::from(block) + u64::from(capacity) {
                self.free_pairs()[class].push(block - 2);
            } else {
                self.free_arrays[class].push(block - 2);
                self.array_release(engine);
            }
        }
    }

    /// Words of the freed pairs sitting in their free lists.
    pub(super) fn free_pair_words(&self) -> usize {
        self.free_pairs()
            .iter()
            .enumerate()
            .map(|(class, list)| list.len() * (2 * class_capacity(class) + 2))
            .sum()
    }
}
