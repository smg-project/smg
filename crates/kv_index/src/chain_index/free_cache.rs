//! Lazy, index-owned per-worker free caches and 8-slot aligned run batching.

use std::cell::Cell;

use super::*;

pub(super) const FREE_SHARDS: usize = 64;
pub(super) const RUN_BATCH: u32 = 8;
pub(super) const SHARD_CLASS_CAP: usize = 8;
const SPILL_COUNT: usize = SHARD_CLASS_CAP / 2;
pub(super) const SHARD_WORD_CAP: usize = 8_192;
pub(super) const SMALL_TABLE_CLASSES: usize = 4;
const TABLE_BASE: usize = SMALL_ARRAY_CLASSES;
const TOTAL_BINS: usize = TABLE_BASE + SMALL_TABLE_CLASSES;

const _: () = assert!(
    FREE_SHARDS.is_power_of_two()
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

#[inline]
pub(super) fn pair_words(class: usize) -> usize {
    2 * class_capacity(class) + 1
}

#[inline]
pub(super) fn table_words(class: usize) -> usize {
    2 + 2 * (MIN_TABLE_SLOTS << class)
}

#[derive(Clone, Copy, Default)]
struct SmallBin {
    items: [u32; SHARD_CLASS_CAP],
    len: u8,
}

impl SmallBin {
    fn pop(&mut self) -> Option<u32> {
        (self.len > 0).then(|| {
            self.len -= 1;
            self.items[self.len as usize]
        })
    }

    fn push_or_spill(&mut self, item: u32) -> Option<[u32; SPILL_COUNT]> {
        let spilled = ((self.len as usize) == SHARD_CLASS_CAP).then(|| {
            let mut out = [0u32; SPILL_COUNT];
            for slot in &mut out {
                self.len -= 1;
                *slot = self.items[self.len as usize];
            }
            out
        });
        self.items[self.len as usize] = item;
        self.len += 1;
        spilled
    }
}

#[cold]
#[inline(never)]
fn flush_batch(batch: [u32; SPILL_COUNT], global: &SegQueue<u32>) {
    for item in batch {
        global.push(item);
    }
}

type ShardDir<T> = Box<[OnceLock<Box<CachePadded<Mutex<T>>>>]>;

pub(super) struct ShardPool<T> {
    shards: ShardDir<T>,
}

impl<T: Default> ShardPool<T> {
    pub(super) fn new() -> Self {
        Self {
            shards: (0..FREE_SHARDS).map(|_| OnceLock::new()).collect(),
        }
    }

    #[inline]
    fn slot(&self, index: usize) -> &CachePadded<Mutex<T>> {
        self.shards[index]
            .get()
            .map_or_else(|| self.init(index), |s| s)
    }

    #[cold]
    #[inline(never)]
    fn init(&self, index: usize) -> &CachePadded<Mutex<T>> {
        self.shards[index].get_or_init(|| Box::new(CachePadded::new(Mutex::new(T::default()))))
    }

    fn find_map<R>(
        &self,
        mut f: impl FnMut(usize, &CachePadded<Mutex<T>>) -> Option<R>,
    ) -> Option<R> {
        self.shards
            .iter()
            .enumerate()
            .find_map(|(idx, cell)| cell.get().and_then(|slot| f(idx, slot)))
    }

    fn sum(&self, mut f: impl FnMut(&T) -> usize) -> usize {
        self.shards
            .iter()
            .filter_map(OnceLock::get)
            .map(|slot| f(&slot.lock()))
            .sum()
    }
}

#[derive(Default)]
pub(super) struct ArenaShard {
    bins: [SmallBin; TOTAL_BINS],
    cached_words: usize,
}

impl ArenaShard {
    fn pop(&mut self, bin: usize, words: usize) -> Option<u32> {
        let block = self.bins[bin].pop()?;
        debug_assert_ne!(block, NONE);
        self.cached_words -= words;
        Some(block)
    }
}

pub(super) type ArenaFreeCache = ShardPool<ArenaShard>;

impl ArenaFreeCache {
    #[inline]
    fn pop_local(&self, bin: usize, words: usize) -> Option<u32> {
        let block = self
            .slot(CURRENT_SHARD.get() as usize)
            .lock()
            .pop(bin, words)?;
        fence(Ordering::Release);
        Some(block)
    }

    pub(super) fn take_pair(
        &self,
        wanted: usize,
        globals: &[SegQueue<u32>],
    ) -> Option<(usize, u32)> {
        if wanted < SMALL_ARRAY_CLASSES {
            if let Some(b) = self.pop_local(wanted, pair_words(wanted)) {
                return Some((wanted, b));
            }
        }
        self.take_pair_slow(wanted, globals)
    }

    #[cold]
    #[inline(never)]
    fn take_pair_slow(&self, wanted: usize, globals: &[SegQueue<u32>]) -> Option<(usize, u32)> {
        let end = ARRAY_CLASSES.min(wanted + ARRAY_FIT_SPAN + 1);
        (wanted..end).find_map(|c| {
            WordArena::freed(&globals[c])
                .or_else(|| {
                    (c < SMALL_ARRAY_CLASSES)
                        .then(|| self.steal_bin(c, pair_words(c)))
                        .flatten()
                })
                .map(|b| (c, b))
        })
    }

    pub(super) fn take_table(&self, c: usize, global: &SegQueue<u32>) -> Option<u32> {
        if c >= SMALL_TABLE_CLASSES {
            return WordArena::freed(global);
        }
        let (bin, words) = (TABLE_BASE + c, table_words(c));
        self.pop_local(bin, words)
            .or_else(|| WordArena::freed(global))
            .or_else(|| self.steal_bin(bin, words))
    }

    pub(super) fn put_pair(&self, c: usize, block: u32, global: &SegQueue<u32>) {
        if c < SMALL_ARRAY_CLASSES {
            self.put_bin(c, pair_words(c), block, global);
        } else {
            global.push(block);
        }
    }

    pub(super) fn put_table(&self, c: usize, table: u32, global: &SegQueue<u32>) {
        if c < SMALL_TABLE_CLASSES {
            self.put_bin(TABLE_BASE + c, table_words(c), table, global);
        } else {
            global.push(table);
        }
    }

    #[cold]
    #[inline(never)]
    fn steal_bin(&self, bin: usize, words: usize) -> Option<u32> {
        let hit = self.find_map(|_, slot| slot.lock().pop(bin, words))?;
        fence(Ordering::Release);
        Some(hit)
    }

    fn put_bin(&self, bin: usize, words: usize, block: u32, global: &SegQueue<u32>) {
        let mut g = self.slot(CURRENT_SHARD.get() as usize).lock();
        if (g.bins[bin].len as usize) < SHARD_CLASS_CAP && g.cached_words + words > SHARD_WORD_CAP {
            drop(g);
            global.push(block);
            return;
        }
        let spilled = g.bins[bin].push_or_spill(block);
        if spilled.is_some() {
            g.cached_words -= (SPILL_COUNT - 1) * words;
        } else {
            g.cached_words += words;
        }
        drop(g);
        if let Some(batch) = spilled {
            flush_batch(batch, global);
        }
    }

    pub(super) fn free_words(&self) -> usize {
        self.sum(|s| s.cached_words)
    }

    #[cfg(test)]
    pub(super) fn drain_tables(&self) {
        self.find_map(|_, slot| {
            let mut guard = slot.lock();
            for c in 0..SMALL_TABLE_CLASSES {
                let count = guard.bins[TABLE_BASE + c].len as usize;
                guard.cached_words -= count * table_words(c);
                guard.bins[TABLE_BASE + c].len = 0;
            }
            None::<()>
        });
    }

    #[cfg(test)]
    pub(super) fn shard_cached_words(&self, shard: usize) -> usize {
        self.shards[shard]
            .get()
            .map_or(0, |s| s.lock().cached_words)
    }

    #[cfg(test)]
    pub(super) fn shard_pair_len(&self, shard: usize, class: usize) -> usize {
        self.shards[shard]
            .get()
            .map_or(0, |s| s.lock().bins[class].len as usize)
    }

    #[cfg(test)]
    pub(super) fn shard_table_len(&self, shard: usize, class: usize) -> usize {
        self.shards[shard]
            .get()
            .map_or(0, |s| s.lock().bins[TABLE_BASE + class].len as usize)
    }
}

#[derive(Default)]
pub(super) struct RunShard {
    free: SmallBin,
    fresh_next: u32,
    fresh_end: u32,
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

pub(super) type RunFreeCache = ShardPool<RunShard>;

impl RunFreeCache {
    #[inline]
    pub(super) fn pop_free(&self, global: &SegQueue<u32>) -> Option<u32> {
        if let Some(id) = self.slot(CURRENT_SHARD.get() as usize).lock().free.pop() {
            return Some(id);
        }
        self.pop_free_slow(global)
    }

    pub(super) fn push_free(&self, id: u32, global: &SegQueue<u32>) {
        if let Some(batch) = self
            .slot(CURRENT_SHARD.get() as usize)
            .lock()
            .free
            .push_or_spill(id)
        {
            flush_batch(batch, global);
        }
    }

    #[cold]
    #[inline(never)]
    fn pop_free_slow(&self, global: &SegQueue<u32>) -> Option<u32> {
        let own = CURRENT_SHARD.get() as usize;
        let own_slot = self.slot(own);
        // Lock shards in ascending index order so concurrent stealers never deadlock.
        global.pop().or_else(|| {
            self.find_map(|peer, peer_slot| match own.cmp(&peer) {
                std::cmp::Ordering::Less => {
                    take_peer_run(&mut own_slot.lock(), &mut peer_slot.lock())
                }
                std::cmp::Ordering::Greater => {
                    let mut peer_g = peer_slot.lock();
                    take_peer_run(&mut own_slot.lock(), &mut peer_g)
                }
                std::cmp::Ordering::Equal => None,
            })
        })
    }

    #[cold]
    #[inline(never)]
    pub(super) fn take_fresh(&self, next: &AtomicU32) -> Option<u32> {
        {
            let mut g = self.slot(CURRENT_SHARD.get() as usize).lock();
            if let Some(id) = g.pop_fresh() {
                return Some(id);
            }
            if let Some((base, end)) = bump_run_batch(next) {
                (g.fresh_next, g.fresh_end) = (base + 1, end);
                return Some(base);
            }
        }
        self.find_map(|_, slot| slot.lock().pop_fresh())
    }

    pub(super) fn free_count(&self) -> usize {
        self.sum(|s| s.free.len as usize)
    }

    pub(super) fn fresh_remaining(&self) -> usize {
        self.sum(|s| (s.fresh_end - s.fresh_next) as usize)
    }

    #[cfg(test)]
    pub(super) fn clear_fresh(&self) {
        self.find_map(|_, slot| {
            let mut g = slot.lock();
            g.fresh_next = g.fresh_end;
            None::<()>
        });
    }

    #[cfg(test)]
    pub(super) fn shard_free_len(&self, shard: usize) -> usize {
        self.shards[shard]
            .get()
            .map_or(0, |s| s.lock().free.len as usize)
    }
}

fn take_peer_run(own: &mut RunShard, peer: &mut RunShard) -> Option<u32> {
    let id = peer.free.pop()?;
    if own.fresh_next == own.fresh_end && peer.fresh_next / RUN_BATCH == id / RUN_BATCH {
        (own.fresh_next, own.fresh_end) = (peer.fresh_next, peer.fresh_end);
        peer.fresh_next = peer.fresh_end;
    }
    Some(id)
}

fn bump_run_batch(next: &AtomicU32) -> Option<(u32, u32)> {
    let cap = (RUN_DIR * RUN_CHUNK) as u32;
    let mut end = 0;
    let base = next
        .try_update(Ordering::Relaxed, Ordering::Relaxed, |cur| {
            (cur < cap).then(|| {
                end = cur + (cap - cur).min(RUN_BATCH);
                end
            })
        })
        .ok()?;
    Some((base, end))
}
