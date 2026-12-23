//! Content/engine hash-array pair: `[used:20 | class:8 | refs:36][content; cap][engine; cap]`
//! behind one header word if it fits `cap_words`, else two arrays sharing `block`'s refs.

use super::*;

impl WordArena {
    fn free_pairs(&self) -> &[SegQueue<u32>] {
        &self.free_arrays[ARRAY_CLASSES..]
    }

    pub(super) fn alloc_pair(
        &self,
        contents: impl ExactSizeIterator<Item = u64>,
        engines: impl ExactSizeIterator<Item = u64>,
        capacity: usize,
    ) -> Option<(u32, u32)> {
        #[cfg(test)]
        wait_alloc_pair_pause();
        let len = contents.len();
        debug_assert_eq!(len, engines.len(), "one engine hash a content hash");
        let wanted = array_class(capacity.max(len).max(8));
        if 2 * class_capacity(wanted) >= self.cap_words {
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
            self.bump(2 * capacity + 1)?
        } else {
            recycled
        };
        let block = start + 1;
        let engine = block + capacity as u32;
        for (slot, hash) in self.words(block, len).iter().zip(contents) {
            slot.store(hash, Ordering::Relaxed);
        }
        for (slot, hash) in self.words(engine, len).iter().zip(engines) {
            slot.store(hash, Ordering::Relaxed);
        }
        self.word(start)
            .store(pack_array(len as u32, class, 1), Ordering::Release);
        Some((block, engine))
    }

    pub(super) fn pair_release(&self, block: u32, engine: u32) {
        if block == NONE {
            return;
        }
        let prev = self
            .array_header(block)
            .fetch_sub(ARRAY_REF_ONE, Ordering::AcqRel);
        if prev >> ARRAY_REF_SHIFT == 1 {
            let (_, class) = unpack_array(prev);
            let capacity = class_capacity(class) as u64;
            // Sum in u64: a two-array block can end the arena (block + capacity == 2^32).
            if u64::from(engine) == u64::from(block) + capacity {
                self.free_pairs()[class].push(block - 1);
            } else {
                self.free_arrays[class].push(block - 1);
                self.array_release(engine);
            }
        }
    }

    pub(super) fn free_pair_words(&self) -> usize {
        self.free_pairs()
            .iter()
            .enumerate()
            .map(|(class, list)| list.len() * (2 * class_capacity(class) + 1))
            .sum()
    }
}

const CLASS_CAPACITY: [u32; 256] = {
    let mut table = [WORD_CHUNK as u32; 256];
    let mut class = 0;
    while class < ARRAY_CLASSES {
        table[class] = if class < FINE_ARRAY_CLASSES {
            4 * (class + 2)
        } else if class < SMALL_ARRAY_CLASSES {
            8 * (class - FINE_ARRAY_CLASSES + 5)
        } else {
            let above = class - SMALL_ARRAY_CLASSES;
            let low = 1usize << (7 + above / 4);
            low + (above % 4 + 1) * (low / 4)
        } as u32;
        class += 1;
    }
    table
};

#[inline]
pub(super) fn class_capacity(class: usize) -> usize {
    CLASS_CAPACITY[class & 0xFF] as usize
}

pub(super) const ARRAY_USED_MASK: u64 = (1 << 20) - 1;
const ARRAY_CLASS_SHIFT: u32 = 20;
pub(super) const ARRAY_REF_SHIFT: u32 = 28;
pub(super) const ARRAY_REF_ONE: u64 = 1u64 << ARRAY_REF_SHIFT;

const _: () = assert!(WORD_CHUNK == 1 << 20);
const _: () = assert!(ARRAY_CLASSES <= 256);
const _: () = assert!((RUN_DIR * RUN_CHUNK) as u64 <= (u64::MAX >> ARRAY_REF_SHIFT));

#[inline]
pub(super) fn pack_array(used: u32, class: usize, refs: u64) -> u64 {
    debug_assert!(u64::from(used) <= ARRAY_USED_MASK);
    debug_assert!(class < ARRAY_CLASSES);
    debug_assert!(refs <= (u64::MAX >> ARRAY_REF_SHIFT));
    (refs << ARRAY_REF_SHIFT) + ((class as u64) << ARRAY_CLASS_SHIFT) + u64::from(used)
}

#[inline]
pub(super) fn unpack_array(header: u64) -> (u32, usize) {
    (
        (header & ARRAY_USED_MASK) as u32,
        (header >> ARRAY_CLASS_SHIFT) as u8 as usize,
    )
}

#[cfg(test)]
pub(super) type AllocPairHook = Box<dyn FnOnce() + Send>;

#[cfg(test)]
thread_local! {
    static ALLOC_PAIR_PAUSE: std::cell::RefCell<Option<AllocPairHook>> =
        const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
fn wait_alloc_pair_pause() {
    let cb = ALLOC_PAIR_PAUSE.with(|slot| slot.borrow_mut().take());
    if let Some(cb) = cb {
        cb();
    }
}

#[cfg(test)]
pub(super) fn with_alloc_pair_pause_hook<T>(cb: AllocPairHook, f: impl FnOnce() -> T) -> T {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            ALLOC_PAIR_PAUSE.with(|slot| *slot.borrow_mut() = None);
        }
    }
    ALLOC_PAIR_PAUSE.with(|slot| *slot.borrow_mut() = Some(cb));
    let _reset = Reset;
    f()
}
