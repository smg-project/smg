//! Content/engine hash-array pair: `[used | capacity << 32][refs][content; cap][engine; cap]`
//! behind one header if it fits `cap_words`, else two single-header arrays sharing `block`'s refs.

use super::*;

impl WordArena {
    fn free_pairs(&self) -> &[SegQueue<u32>] {
        &self.free_arrays[ARRAY_CLASSES..]
    }

    #[cold]
    #[inline(never)]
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
            // In-place append claims room from block's header; engine needs >= block's capacity.
            let Some(engine) = self.alloc_array(engines, self.array_capacity(block)) else {
                self.array_release(block);
                return None;
            };
            return Some((block, engine));
        }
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

    pub(super) fn pair_release(&self, block: u32, engine: u32) {
        if block == NONE {
            return;
        }
        if self.word(block - 1).fetch_sub(1, Ordering::AcqRel) == 1 {
            let (_, capacity) = unpack(self.array_header(block).load(Ordering::Relaxed));
            let class = array_class(capacity as usize);
            // Sum in u64: a two-array block can end the arena (block + capacity == 2^32).
            if u64::from(engine) == u64::from(block) + u64::from(capacity) {
                self.free_pairs()[class].push(block - 2);
            } else {
                self.free_arrays[class].push(block - 2);
                self.array_release(engine);
            }
        }
    }

    pub(super) fn free_pair_words(&self) -> usize {
        self.free_pairs()
            .iter()
            .enumerate()
            .map(|(class, list)| list.len() * (2 * class_capacity(class) + 2))
            .sum()
    }
}
