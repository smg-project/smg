//! Lazy, index-owned free caches (`worker % 64`) and 8-slot aligned run batching.

use std::{cell::Cell, cmp::Ordering as Cmp};

use parking_lot::MutexGuard;

use super::*;

pub(super) const FREE_SHARDS: usize = 64;
pub(super) const RUN_BATCH: u32 = 8;
pub(super) const SHARD_CLASS_CAP: usize = 8;
const SPILL_COUNT: usize = SHARD_CLASS_CAP / 2;
pub(super) const SHARD_WORD_CAP: usize = 8_192;
pub(super) const SMALL_TABLE_CLASSES: usize = 4;
const TOTAL_BINS: usize = SMALL_ARRAY_CLASSES + SMALL_TABLE_CLASSES;

const _: () = assert!(
    FREE_SHARDS == u64::BITS as usize
        && RUN_CHUNK.is_multiple_of(RUN_BATCH as usize)
        && ROOT_SHARDS.is_multiple_of(RUN_BATCH)
        && SHARD_CLASS_CAP == 2 * SPILL_COUNT
);

thread_local! {
    static CURRENT_SHARD: Cell<u8> = const { Cell::new(0) };
}

#[inline]
pub(super) fn set_shard(worker: u32) {
    CURRENT_SHARD.set((worker as usize & (FREE_SHARDS - 1)) as u8);
}

pub(super) fn pair_words(class: usize) -> usize {
    2 * class_capacity(class) + 1
}

pub(super) fn table_words(class: usize) -> usize {
    2 + 2 * (MIN_TABLE_SLOTS << class)
}

#[derive(Clone, Copy, Default)]
pub(super) struct SmallBin {
    items: [u32; SHARD_CLASS_CAP],
    pub(super) len: u8,
    /// Mirrors this shard's bit in the bin's `ShardPool` mask; both change only under the shard
    /// lock: set by `push`, cleared only once the bin is empty. Stealers read the mask alone, so a
    /// bin holding items must stay announced, or no peer finds them, even at the run or arena cap.
    announced: bool,
}

impl SmallBin {
    pub(super) fn pop(&mut self) -> Option<u32> {
        (self.len > 0).then(|| {
            self.len -= 1;
            self.items[self.len as usize]
        })
    }

    fn push(&mut self, item: u32, mask: &AtomicU64, shard: usize, global: &SegQueue<u32>) -> bool {
        let spilled = (self.len as usize) == SHARD_CLASS_CAP;
        if spilled {
            self.len -= SPILL_COUNT as u8;
            for &x in &self.items[self.len as usize..SHARD_CLASS_CAP] {
                global.push(x);
            }
        }
        self.items[self.len as usize] = item;
        self.len += 1;
        if !self.announced {
            self.announced = true;
            mask.fetch_or(1u64 << shard, Ordering::Release);
        }
        spilled
    }

    fn silence(&mut self, mask: &AtomicU64, shard: usize) {
        debug_assert_eq!(self.len, 0);
        if self.announced {
            self.announced = false;
            mask.fetch_and(!(1u64 << shard), Ordering::Release);
        }
    }
}

type ShardSlots<T> = [OnceLock<Box<CachePadded<Mutex<T>>>>; FREE_SHARDS];
type ShardGuards<'a, T> = [Option<MutexGuard<'a, T>>; FREE_SHARDS];

pub(super) struct ShardPool<T, const BINS: usize> {
    dir: Box<(ShardSlots<T>, [AtomicU64; BINS])>,
    #[cfg(test)]
    steal_probes: AtomicUsize,
}

impl<T: Default, const BINS: usize> ShardPool<T, BINS> {
    pub(super) fn new() -> Self {
        Self {
            dir: Box::new((
                [const { OnceLock::new() }; FREE_SHARDS],
                [const { AtomicU64::new(0) }; BINS],
            )),
            #[cfg(test)]
            steal_probes: AtomicUsize::new(0),
        }
    }

    fn slot(&self, index: usize) -> &CachePadded<Mutex<T>> {
        self.dir.0[index].get_or_init(|| Box::new(CachePadded::new(Mutex::new(T::default()))))
    }

    fn steal(
        &self,
        bin: usize,
        own: usize,
        global: &SegQueue<u32>,
        mut f: impl FnMut(usize, &Mutex<T>) -> Option<u32>,
    ) -> Option<u32> {
        let mask = &self.dir.1[bin];
        if mask.load(Ordering::Acquire) != 0 {
            if let Some(hit) = global.pop() {
                return Some(hit);
            }
            let mut rot = mask.load(Ordering::Acquire).rotate_right(own as u32);
            for _ in 0..FREE_SHARDS {
                if rot == 0 {
                    break;
                }
                let idx = (own + rot.trailing_zeros() as usize) & (FREE_SHARDS - 1);
                rot &= rot - 1;
                if let Some(hit) = self.dir.0[idx].get().and_then(|s| {
                    #[cfg(test)]
                    self.steal_probes.fetch_add(1, Ordering::Relaxed);
                    f(idx, s)
                }) {
                    return Some(hit);
                }
            }
        }
        global.pop()
    }

    pub(super) fn snapshot(&self, mut f: impl FnMut(&T) -> usize) -> (usize, ShardGuards<'_, T>) {
        let mut total = 0;
        let guards = std::array::from_fn(|i| {
            let g = self.dir.0[i].get()?.lock();
            total += f(&g);
            Some(g)
        });
        (total, guards)
    }
}

#[derive(Default)]
pub(super) struct ArenaShard {
    bins: [SmallBin; TOTAL_BINS],
    pub(super) cached_words: usize,
}

impl ArenaShard {
    fn pop(&mut self, bin: usize, words: usize) -> Option<u32> {
        let b = self.bins[bin].pop()?;
        debug_assert_ne!(b, NONE);
        self.cached_words -= words;
        Some(b)
    }
}

pub(super) type ArenaFreeCache = ShardPool<ArenaShard, TOTAL_BINS>;

impl ArenaFreeCache {
    #[inline]
    fn pop_local(&self, bin: usize, words: usize) -> Option<u32> {
        let own = CURRENT_SHARD.get() as usize;
        let mut g = self.dir.0[own].get()?.lock();
        let Some(block) = g.pop(bin, words) else {
            g.bins[bin].silence(&self.dir.1[bin], own);
            return None;
        };
        drop(g);
        // `WordArena::freed`'s fence: the shard lock orders the push before this pop, not the
        // taker's first stores in the block.
        fence(Ordering::Release);
        Some(block)
    }

    pub(super) fn take_pair(&self, w: usize, globals: &[SegQueue<u32>]) -> Option<(usize, u32)> {
        (w < SMALL_ARRAY_CLASSES)
            .then(|| self.pop_local(w, pair_words(w)).map(|b| (w, b)))
            .flatten()
            .or_else(|| self.take_pair_slow(w, globals))
    }

    #[cold]
    fn take_pair_slow(&self, w: usize, globals: &[SegQueue<u32>]) -> Option<(usize, u32)> {
        (w..ARRAY_CLASSES.min(w + ARRAY_FIT_SPAN + 1)).find_map(|c| {
            let b = if c < SMALL_ARRAY_CLASSES {
                self.take_slow(c, pair_words(c), &globals[c])
            } else {
                WordArena::freed(&globals[c])
            }?;
            Some((c, b))
        })
    }

    pub(super) fn take_table(&self, c: usize, global: &SegQueue<u32>) -> Option<u32> {
        if c >= SMALL_TABLE_CLASSES {
            return WordArena::freed(global);
        }
        let (bin, words) = (SMALL_ARRAY_CLASSES + c, table_words(c));
        self.pop_local(bin, words)
            .or_else(|| self.take_slow(bin, words, global))
    }

    pub(super) fn put_pair(&self, c: usize, block: u32, global: &SegQueue<u32>) {
        if c >= SMALL_ARRAY_CLASSES {
            return global.push(block);
        }
        self.put_bin(c, pair_words(c), block, global);
    }

    pub(super) fn put_table(&self, c: usize, table: u32, global: &SegQueue<u32>) {
        if c >= SMALL_TABLE_CLASSES {
            return global.push(table);
        }
        self.put_bin(SMALL_ARRAY_CLASSES + c, table_words(c), table, global);
    }

    #[cold]
    fn take_slow(&self, bin: usize, words: usize, global: &SegQueue<u32>) -> Option<u32> {
        let hit = self.steal(bin, CURRENT_SHARD.get() as usize, global, |peer, slot| {
            let mut g = slot.lock();
            let hit = g.pop(bin, words);
            if g.bins[bin].len == 0 {
                g.bins[bin].silence(&self.dir.1[bin], peer);
            }
            hit
        })?;
        // Same `WordArena::freed` fence as `pop_local`.
        fence(Ordering::Release);
        Some(hit)
    }

    fn put_bin(&self, bin: usize, words: usize, block: u32, global: &SegQueue<u32>) {
        let own = CURRENT_SHARD.get() as usize;
        let mut g = self.slot(own).lock();
        if (g.bins[bin].len as usize) < SHARD_CLASS_CAP && g.cached_words + words > SHARD_WORD_CAP {
            drop(g);
            return global.push(block);
        }
        let spilled = g.bins[bin].push(block, &self.dir.1[bin], own, global);
        g.cached_words = g.cached_words + words - usize::from(spilled) * SPILL_COUNT * words;
    }
}

#[derive(Default)]
pub(super) struct RunShard {
    pub(super) free: SmallBin,
    pub(super) fresh_next: u32,
    pub(super) fresh_end: u32,
}

impl RunShard {
    fn pop_fresh(&mut self) -> Option<u32> {
        (self.fresh_next < self.fresh_end).then(|| {
            let id = self.fresh_next;
            self.fresh_next += 1;
            id
        })
    }
}

pub(super) type RunFreeCache = ShardPool<RunShard, 1>;

impl RunFreeCache {
    #[inline]
    pub(super) fn take_id(&self, global: &SegQueue<u32>, next: &AtomicU32) -> Option<(u32, bool)> {
        let own = CURRENT_SHARD.get() as usize;
        let mut g = self.slot(own).lock();
        if let Some(id) = g.free.pop() {
            return Some((id, true));
        }
        g.free.silence(&self.dir.1[0], own);
        if self.dir.1[0].load(Ordering::Acquire) != 0 || !global.is_empty() {
            drop(g);
            if let Some(id) = self.steal_run(own, global) {
                return Some((id, true));
            }
            g = self.slot(own).lock();
            if let Some(id) = g.free.pop() {
                return Some((id, true));
            }
            g.free.silence(&self.dir.1[0], own);
        }
        g.pop_fresh()
            .or_else(|| self.bump_fresh(g, next))
            .map(|id| (id, false))
    }

    pub(super) fn push_free(&self, id: u32, global: &SegQueue<u32>) {
        let own = CURRENT_SHARD.get() as usize;
        let mut g = self.slot(own).lock();
        g.free.push(id, &self.dir.1[0], own, global);
    }

    #[cold]
    fn steal_run(&self, own: usize, global: &SegQueue<u32>) -> Option<u32> {
        let own_slot = self.slot(own);
        // Lock shards in ascending index order so concurrent stealers never deadlock.
        self.steal(0, own, global, |peer, peer_slot| {
            let (mut og, mut pg) = match own.cmp(&peer) {
                Cmp::Less => (own_slot.lock(), peer_slot.lock()),
                Cmp::Greater => {
                    let pg = peer_slot.lock();
                    (own_slot.lock(), pg)
                }
                Cmp::Equal => return None,
            };
            let id = pg.free.pop();
            if pg.free.len == 0 {
                pg.free.silence(&self.dir.1[0], peer);
            }
            let id = id?;
            if og.fresh_next == og.fresh_end && pg.fresh_next / RUN_BATCH == id / RUN_BATCH {
                (og.fresh_next, og.fresh_end) = (pg.fresh_next, pg.fresh_end);
                pg.fresh_next = pg.fresh_end;
            }
            Some(id)
        })
    }

    #[cold]
    fn bump_fresh(&self, mut g: MutexGuard<'_, RunShard>, next: &AtomicU32) -> Option<u32> {
        let cap = (RUN_DIR * RUN_CHUNK) as u32;
        if let Ok(base) = next.try_update(Ordering::Relaxed, Ordering::Relaxed, |cur| {
            (cur < cap).then(|| cur + (cap - cur).min(RUN_BATCH))
        }) {
            (g.fresh_next, g.fresh_end) = (base + 1, base + (cap - base).min(RUN_BATCH));
            return Some(base);
        }
        drop(g);
        let mut guards = [const { None }; FREE_SHARDS];
        for (i, slot) in guards.iter_mut().enumerate() {
            if let Some(id) = slot.insert(self.slot(i).lock()).pop_fresh() {
                return Some(id);
            }
        }
        None
    }
}

#[cfg(test)]
impl<T: Default, const BINS: usize> ShardPool<T, BINS> {
    pub(super) fn nonempty_mask(&self, bin: usize) -> u64 {
        self.dir.1[bin].load(Ordering::Acquire)
    }

    pub(super) fn take_steal_probes(&self) -> usize {
        self.steal_probes.swap(0, Ordering::Relaxed)
    }

    pub(super) fn steal_probes(&self) -> usize {
        self.steal_probes.load(Ordering::Relaxed)
    }

    pub(super) fn is_shard_init(&self, shard: usize) -> bool {
        self.dir.0[shard].get().is_some()
    }

    pub(super) fn lock_shard(&self, shard: usize) -> MutexGuard<'_, T> {
        self.slot(shard).lock()
    }

    pub(super) fn try_lock_shard(&self, shard: usize) -> Option<MutexGuard<'_, T>> {
        self.dir.0[shard].get()?.try_lock()
    }
}

#[cfg(test)]
impl ArenaFreeCache {
    pub(super) fn drain_tables(&self) {
        for (shard, cell) in self.dir.0.iter().enumerate() {
            let Some(slot) = cell.get() else {
                continue;
            };
            let mut guard = slot.lock();
            for c in 0..SMALL_TABLE_CLASSES {
                let bin = SMALL_ARRAY_CLASSES + c;
                let count = guard.bins[bin].len as usize;
                guard.cached_words -= count * table_words(c);
                guard.bins[bin].len = 0;
                guard.bins[bin].silence(&self.dir.1[bin], shard);
            }
        }
    }

    pub(super) fn shard_cached_words(&self, shard: usize) -> usize {
        self.dir.0[shard].get().map_or(0, |s| s.lock().cached_words)
    }

    pub(super) fn shard_pair_len(&self, shard: usize, class: usize) -> usize {
        self.dir.0[shard]
            .get()
            .map_or(0, |s| s.lock().bins[class].len as usize)
    }

    pub(super) fn shard_table_len(&self, shard: usize, class: usize) -> usize {
        self.dir.0[shard].get().map_or(0, |s| {
            s.lock().bins[SMALL_ARRAY_CLASSES + class].len as usize
        })
    }
}

#[cfg(test)]
impl RunFreeCache {
    pub(super) fn clear_fresh(&self) {
        for slot in self.dir.0.iter().filter_map(OnceLock::get) {
            let mut g = slot.lock();
            g.fresh_next = g.fresh_end;
        }
    }

    pub(super) fn shard_free_len(&self, shard: usize) -> usize {
        self.dir.0[shard]
            .get()
            .map_or(0, |s| s.lock().free.len as usize)
    }
}
