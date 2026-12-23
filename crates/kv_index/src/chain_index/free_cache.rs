//! Lazy, index-owned free caches (`worker % 64`) and 8-slot aligned run batching.

use std::{cell::Cell, cmp::Ordering as Cmp, mem::replace, ops::Range};

use parking_lot::MutexGuard;

use super::*;

pub(super) const FREE_SHARDS: usize = 64;
pub(super) const RUN_BATCH: u32 = 8;
pub(super) const SHARD_CLASS_CAP: usize = 8;
pub(super) const SHARD_WORD_CAP: usize = 8_192;
pub(super) const SMALL_TABLE_CLASSES: usize = 4;
const TOTAL_BINS: usize = SMALL_ARRAY_CLASSES + SMALL_TABLE_CLASSES;

const _: () = assert!(FREE_SHARDS == u64::BITS as usize && RUN_CHUNK.is_multiple_of(8));

thread_local! {
    static CURRENT_SHARD: Cell<u8> = const { Cell::new(0) };
}

pub(super) fn set_shard(worker: u32) {
    CURRENT_SHARD.set((worker as usize & (FREE_SHARDS - 1)) as u8);
}

pub(super) fn pair_words(class: usize) -> usize {
    2 * class_capacity(class) + 1
}

pub(super) fn table_words(class: usize) -> usize {
    2 + 2 * (MIN_TABLE_SLOTS << class)
}

fn bin_words(b: usize) -> usize {
    b.checked_sub(SMALL_ARRAY_CLASSES)
        .map_or_else(|| pair_words(b), table_words)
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
        self.len = self.len.checked_sub(1)?;
        Some(self.items[self.len as usize])
    }

    fn take(&mut self, mask: &AtomicU64, shard: usize, local: bool) -> Option<u32> {
        let hit = self.pop();
        if (hit.is_none() || (!local && self.len == 0)) && replace(&mut self.announced, false) {
            mask.fetch_and(!(1u64 << shard), Ordering::Release);
        }
        hit
    }

    fn push(&mut self, item: u32, mask: &AtomicU64, shard: usize, global: &Queue) -> bool {
        let spilled = (self.len as usize) == SHARD_CLASS_CAP;
        if spilled {
            self.len -= (SHARD_CLASS_CAP / 2) as u8;
            self.items[self.len as usize..]
                .iter()
                .for_each(|&x| global.push(x));
        }
        self.items[self.len as usize] = item;
        self.len += 1;
        if !replace(&mut self.announced, true) {
            mask.fetch_or(1u64 << shard, Ordering::Release);
        }
        spilled
    }
}

type Lock<T> = Mutex<T>;
type Slot<T> = OnceLock<Box<CachePadded<Lock<T>>>>;
type Queue = SegQueue<u32>;
type RunGuard<'a> = MutexGuard<'a, RunShard>;

pub(super) struct ShardPool<T, const BINS: usize> {
    dir: Box<([Slot<T>; FREE_SHARDS], [AtomicU64; BINS])>,
    #[cfg(test)]
    steal_probes: AtomicUsize,
}

impl<T: Default, const BINS: usize> ShardPool<T, BINS> {
    pub(super) fn new() -> Self {
        let s = [const { OnceLock::new() }; FREE_SHARDS];
        Self {
            dir: Box::new((s, [const { AtomicU64::new(0) }; BINS])),
            #[cfg(test)]
            steal_probes: AtomicUsize::new(0),
        }
    }

    fn slot(&self, index: usize) -> &CachePadded<Mutex<T>> {
        self.dir.0[index].get_or_init(|| Box::new(CachePadded::new(Mutex::new(T::default()))))
    }

    pub(super) fn lock_all(&self) -> [MutexGuard<'_, T>; FREE_SHARDS] {
        std::array::from_fn(|i| self.slot(i).lock())
    }

    pub(super) fn lock_init(&self) -> [Option<MutexGuard<'_, T>>; FREE_SHARDS] {
        std::array::from_fn(|i| self.dir.0[i].get().map(|s| s.lock()))
    }

    fn scan(&self, b: usize, q: &Queue, f: impl Fn(usize, &Lock<T>) -> Option<u32>) -> Option<u32> {
        let own = CURRENT_SHARD.get() as usize;
        // A spill pushes to `global` under the shard lock while the bin keeps its bit, so reading
        // the mask before `global` and popping `global` again after the scan finds a block that
        // left a bin mid-scan. `take_id` tests the mask before `global` for the same reason.
        let bits = self.dir.1[b].load(Ordering::Acquire);
        if let Some(hit) = q.pop() {
            return Some(hit);
        }
        let mut rot = bits.rotate_right(own as u32);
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
        q.pop()
    }
}

#[derive(Default)]
pub(super) struct ArenaShard {
    bins: [SmallBin; TOTAL_BINS],
    pub(super) cached_words: usize,
}

impl ArenaShard {
    fn take(&mut self, bin: usize, mask: &AtomicU64, shard: usize, local: bool) -> Option<u32> {
        let b = self.bins[bin].take(mask, shard, local)?;
        self.cached_words -= bin_words(bin);
        Some(b)
    }
}

pub(super) type ArenaFreeCache = ShardPool<ArenaShard, TOTAL_BINS>;

impl ArenaFreeCache {
    #[inline]
    fn pop_local(&self, bin: usize) -> Option<u32> {
        let (own, m) = (CURRENT_SHARD.get() as usize, &self.dir.1[bin]);
        let b = self.dir.0[own].get()?.lock().take(bin, m, own, true)?;
        // `WordArena::freed`'s fence: the shard lock orders the push before this pop, not the
        // taker's first stores in the block.
        fence(Ordering::Release);
        Some(b)
    }

    pub(super) fn take_pair(&self, w: usize, g: &[Queue]) -> Option<(usize, u32)> {
        let b = (w < SMALL_ARRAY_CLASSES).then_some(w);
        let end = ARRAY_CLASSES.min(w + ARRAY_FIT_SPAN + 1);
        b.and_then(|b| self.pop_local(b))
            .map(|p| (w, p))
            .or_else(|| self.slow(w..end, g, false, false))
    }

    pub(super) fn take_table(&self, c: usize, g: &[Queue]) -> Option<u32> {
        let b = (c < SMALL_TABLE_CLASSES).then_some(SMALL_ARRAY_CLASSES + c);
        b.and_then(|b| self.pop_local(b))
            .or_else(|| Some(self.slow(c..c + 1, g, true, false)?.1))
    }

    pub(super) fn sweep(&self, r: Range<usize>, q: &[Queue], tbl: bool) -> Option<(usize, u32)> {
        self.slow(r, q, tbl, true)
    }

    #[cold]
    fn slow(&self, r: Range<usize>, q: &[Queue], tbl: bool, cap: bool) -> Option<(usize, u32)> {
        let base = usize::from(tbl) * SMALL_ARRAY_CLASSES;
        let lim = [SMALL_ARRAY_CLASSES, SMALL_TABLE_CLASSES][usize::from(tbl)];
        if cap && r.start >= lim {
            return None;
        }
        let mut all = cap.then(|| self.lock_all());
        let hit = (r.start..r.end).find_map(|c| {
            let b = base + c;
            let m = (c < lim).then(|| &self.dir.1[b]);
            let h = match (&mut all, m) {
                (Some(s), Some(m)) => (0..FREE_SHARDS).find_map(|i| s[i].take(b, m, i, false)),
                (None, Some(m)) => self.scan(b, &q[c], |p, s| s.lock().take(b, m, p, false)),
                (_, None) => q[c].pop(),
            };
            let h = h.or_else(|| all.is_some().then(|| q[c].pop()).flatten())?;
            Some((c, h))
        })?;
        drop(all);
        // Same `WordArena::freed` fence as `pop_local`.
        fence(Ordering::Release);
        Some(hit)
    }

    pub(super) fn put(&self, bin: Option<usize>, block: u32, global: &Queue) {
        let Some(bin) = bin else {
            return global.push(block);
        };
        let (own, w) = (CURRENT_SHARD.get() as usize, bin_words(bin));
        let mut g = self.slot(own).lock();
        if (g.bins[bin].len as usize) < SHARD_CLASS_CAP && g.cached_words + w > SHARD_WORD_CAP {
            return global.push(block);
        }
        let spilled = g.bins[bin].push(block, &self.dir.1[bin], own, global);
        g.cached_words = g.cached_words + w - usize::from(spilled) * (SHARD_CLASS_CAP / 2) * w;
    }
}

#[derive(Default)]
pub(super) struct RunShard {
    pub(super) free: SmallBin,
    pub(super) fresh_next: u32,
    pub(super) fresh_end: u32,
}

pub(super) type RunFreeCache = ShardPool<RunShard, 1>;

impl RunFreeCache {
    #[inline]
    pub(super) fn take_id(&self, g: &SegQueue<u32>, next: &AtomicU32) -> Option<(u32, bool)> {
        let (own, m) = (CURRENT_SHARD.get() as usize, &self.dir.1[0]);
        let mut s = self.slot(own).lock();
        if let Some(id) = s.free.take(m, own, true) {
            return Some((id, true));
        }
        if m.load(Ordering::Acquire) != 0 || !g.is_empty() {
            drop(s);
            if let Some(id) = self.steal_run(own, g) {
                return Some((id, true));
            }
            s = self.slot(own).lock();
            if let Some(id) = s.free.take(m, own, false) {
                return Some((id, true));
            }
        }
        if s.fresh_next < s.fresh_end {
            s.fresh_next += 1;
            return Some((s.fresh_next - 1, false));
        }
        self.bump(s, g, next)
    }

    pub(super) fn push_free(&self, id: u32, g: &Queue) {
        let own = CURRENT_SHARD.get() as usize;
        self.slot(own).lock().free.push(id, &self.dir.1[0], own, g);
    }

    #[cold]
    fn steal_run(&self, own: usize, global: &SegQueue<u32>) -> Option<u32> {
        let own_slot = self.slot(own);
        // Lock shards in ascending index order so concurrent stealers never deadlock.
        self.scan(0, global, |peer, peer_slot| {
            let (mut og, mut pg) = match own.cmp(&peer) {
                Cmp::Less => (own_slot.lock(), peer_slot.lock()),
                Cmp::Greater => {
                    let pg = peer_slot.lock();
                    (own_slot.lock(), pg)
                }
                Cmp::Equal => return None,
            };
            let id = pg.free.take(&self.dir.1[0], peer, false)?;
            if og.fresh_next == og.fresh_end && pg.fresh_next / RUN_BATCH == id / RUN_BATCH {
                og.fresh_end = pg.fresh_end;
                og.fresh_next = replace(&mut pg.fresh_next, og.fresh_end);
            }
            Some(id)
        })
    }

    #[cold]
    fn bump(&self, mut g: RunGuard<'_>, q: &Queue, next: &AtomicU32) -> Option<(u32, bool)> {
        let cap = (RUN_DIR * RUN_CHUNK) as u32;
        let step = |c: u32| (c < cap).then(|| c + (cap - c).min(RUN_BATCH));
        if let Ok(base) = next.try_update(Ordering::Relaxed, Ordering::Relaxed, step) {
            (g.fresh_next, g.fresh_end) = (base + 1, base + (cap - base).min(RUN_BATCH));
            return Some((base, false));
        }
        drop(g);
        // Hold all 64 locks, creating missing caches, so `steal_run` can't move a batch tail
        // or a concurrent return behind the sweep.
        let mut s = self.lock_all();
        if let Some(sh) = s.iter_mut().find(|sh| sh.fresh_next < sh.fresh_end) {
            sh.fresh_next += 1;
            return Some((sh.fresh_next - 1, false));
        }
        let free = (0..FREE_SHARDS).find_map(|i| s[i].free.take(&self.dir.1[0], i, false));
        free.or_else(|| q.pop()).map(|id| (id, true))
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
impl ArenaShard {
    pub(super) fn pop_for_test(&mut self, bin: usize) -> Option<u32> {
        let b = self.bins[bin].pop()?;
        self.cached_words -= bin_words(bin);
        Some(b)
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
                if replace(&mut guard.bins[bin].announced, false) {
                    self.dir.1[bin].fetch_and(!(1u64 << shard), Ordering::Release);
                }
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
