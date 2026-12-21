use std::sync::atomic::{AtomicBool, Ordering::*};

use parking_lot::MutexGuard;

use super::*;

pub(super) const HOT_DIRECT: u64 = 0x0100_0000;
pub(super) const HOT_MASK: u64 = 0xFE00_0000;
pub(super) const SEQ_MASK: u64 = 0x00FF_FFFF;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Flip {
    Join,
    Leave,
}

pub(super) const fn hot_slot(v: u64) -> Option<usize> {
    (((v >> 25) & 0x7F) as usize).checked_sub(1)
}

pub(super) struct HotCoverage {
    stripes: [CachePadded<AtomicU64>; 64],
    pub(super) witness: CachePadded<AtomicU32>,
    // Flat-combiner sequence counters: [started, want, done].
    seq: [CachePadded<AtomicU64>; 3],
    combining: CachePadded<AtomicBool>,
}

impl HotCoverage {
    fn new() -> Self {
        let z = || CachePadded::new(AtomicU64::new(0));
        Self {
            stripes: std::array::from_fn(|_| z()),
            witness: CachePadded::new(AtomicU32::new(GONE)),
            seq: [z(), z(), z()],
            combining: CachePadded::new(AtomicBool::new(false)),
        }
    }

    pub(super) fn has(&self, w: u32) -> bool {
        self.stripes[(w & 63) as usize].load(Relaxed) & (1u64 << (w >> 6)) != 0
    }

    fn any_holder(&self) -> u32 {
        for (s, st) in self.stripes.iter().enumerate() {
            let b = st.load(Relaxed);
            if b != 0 {
                return (b.trailing_zeros() as usize * 64 + s) as u32;
            }
        }
        GONE
    }

    pub(super) fn copy_into(&self, to: Coverage<'_>, words: usize, interned: usize) {
        for i in 0..words {
            let mut val = 0u64;
            for (s, st) in self.stripes[..interned.min(64)].iter().enumerate() {
                val |= ((st.load(Relaxed) >> i) & 1) << s;
            }
            let cell = match val {
                0 => to.cell(i),
                _ => Some(to.cell_or_make(i)),
            };
            if let Some(c) = cell.filter(|c| c.load(Relaxed) != val) {
                fence(Acquire);
                c.store(val, Release);
            }
        }
    }

    /// Updates the worker's stripe bit and, in combined mode, flat-combines into `cov`.
    fn flip(&self, cov: Coverage<'_>, slab: &RunSlab, n: &AtomicUsize, w: u32, op: Flip, v: u64) {
        let (st, bit) = (&self.stripes[(w & 63) as usize], 1u64 << (w >> 6));
        match op {
            Flip::Join => st.fetch_or(bit, SeqCst),
            Flip::Leave => st.fetch_and(!bit, SeqCst),
        };
        if v & HOT_DIRECT != 0 {
            return;
        }
        let target = self.seq[0].load(SeqCst) + 1;
        self.seq[1].fetch_max(target, SeqCst);
        while self.seq[2].load(Acquire) < target {
            if self.combining.load(Relaxed) {
                std::hint::spin_loop();
            } else if !self.combining.swap(true, Acquire) {
                let mut cur = self.seq[0].load(Relaxed);
                for _ in 0..8 {
                    if self.seq[1].load(SeqCst) == cur {
                        break;
                    }
                    cur += 1;
                    self.seq[0].store(cur, Release);
                    fence(SeqCst);
                    let words = slab.live_words.load(Acquire).min(slab.words);
                    self.copy_into(cov, words, n.load(Acquire));
                    self.seq[2].store(cur, Release);
                }
                self.combining.store(false, SeqCst);
            }
        }
    }

    fn load_from(&self, from: Coverage<'_>, words: usize) {
        let mut wit = GONE;
        for i in 0..words {
            let mut val = from.cell(i).map_or(0, |c| c.swap(0, Relaxed));
            while val != 0 {
                let s = val.trailing_zeros() as usize;
                wit = wit.min((i * 64 + s) as u32);
                self.stripes[s].fetch_or(1u64 << i, Relaxed);
                val &= val - 1;
            }
        }
        self.witness.store(wit, Relaxed);
    }

    fn clear_all(&self, cov: Coverage<'_>, words: usize) {
        self.stripes.iter().for_each(|s| s.store(0, Relaxed));
        (0..words)
            .filter_map(|i| cov.cell(i))
            .for_each(|c| c.store(0, Relaxed));
        self.witness.store(GONE, Relaxed);
    }
}

pub(super) struct HotPool([OnceLock<Box<HotCoverage>>; 64], Mutex<u64>);

impl RunSlab {
    pub(super) fn hot_get(&self, v: u64) -> Option<&HotCoverage> {
        hot_slot(v).and_then(|s| self.hot_slot_ref(s))
    }

    #[cold]
    fn hot_slot_ref(&self, s: usize) -> Option<&HotCoverage> {
        self.hot.get()?.0[s].get().map(Box::as_ref)
    }
}

impl ChainIndex {
    #[inline]
    pub(super) fn lock_run<'a>(&self, id: u32, w: &'a RunWriter) -> MutexGuard<'a, RunMeta> {
        w.meta.try_lock().unwrap_or_else(|| self.lock_slow(id, w))
    }

    #[cold]
    pub(super) fn lock_slow<'a>(&self, id: u32, w: &'a RunWriter) -> MutexGuard<'a, RunMeta> {
        let meta = w.meta.lock();
        if meta.dead || is_root(id) || self.slab.run(id).version.load(Relaxed) & HOT_MASK != 0 {
            return meta;
        }
        let pool = self.slab.hot.get_or_init(|| {
            let f = Mutex::new(u64::MAX);
            Box::new(HotPool(std::array::from_fn(|_| OnceLock::new()), f))
        });
        let mut free = pool.1.lock();
        let Some(slot) = (*free != 0).then(|| free.trailing_zeros() as usize) else {
            return meta;
        };
        *free &= !(1u64 << slot);
        drop(free);
        let hot = pool.0[slot].get_or_init(|| Box::new(HotCoverage::new()));
        let (run, writer, cov) = self.slab.run_writer_and_coverage(id);
        run.begin_update();
        writer.wait_inflight();
        hot.load_from(cov, self.coverage_words());
        let tag = (((slot + 1) as u64) << 25) + HOT_DIRECT;
        run.end_update_flags(0xFF00_0000, tag);
        meta
    }

    #[cold]
    pub(super) fn switch_hot_to_combined(&self, id: u32) {
        let (run, writer, cov) = self.slab.run_writer_and_coverage(id);
        let meta = writer.meta.lock();
        let v = run.version.load(Relaxed);
        if meta.dead || v & HOT_DIRECT == 0 {
            return;
        }
        if let Some(hot) = self.slab.hot_get(v) {
            run.begin_update();
            writer.wait_inflight();
            self.drain_hot(id, v);
            let n = self.interned_workers.load(Acquire);
            hot.copy_into(cov, self.coverage_words(), n);
            run.end_update_flags(HOT_DIRECT, 0);
        }
    }

    pub(super) fn drain_hot(&self, id: u32, v: u64) {
        if v & HOT_MASK != 0 {
            for s in &self.active_runs[..self.interned_workers.load(SeqCst)] {
                while s.load(SeqCst) == id {
                    std::hint::spin_loop();
                }
            }
        }
    }

    pub(super) fn end_kill(&self, id: u32, run: &Run, v: u64) {
        let Some(slot) = hot_slot(v) else {
            return run.end_update();
        };
        if let Some(pool) = self.slab.hot.get() {
            let cov = self.slab.coverage(id);
            pool.0[slot].get().inspect(|h| h.clear_all(cov, self.words));
            run.end_update_flags(0xFF00_0000, 0);
            *pool.1.lock() |= 1u64 << slot;
        }
    }

    #[cold]
    pub(super) fn hot_write_locked(&self, id: u32, w: u32, op: Flip) {
        let (run, cov) = self.slab.run_and_coverage(id);
        let v = run.version.load(Relaxed);
        if let Some(hot) = self.slab.hot_get(v) {
            let wit = hot.witness.load(Relaxed);
            let handoff = op == Flip::Leave && wit == w;
            let top = handoff && v & 1 == 0;
            if top {
                run.begin_update();
            }
            if handoff {
                self.drain_hot(id, v);
            }
            hot.flip(cov, &self.slab, &self.interned_workers, w, op, v);
            if op == Flip::Join && wit == GONE {
                hot.witness.store(w, Release);
            } else if handoff {
                hot.witness.store(hot.any_holder(), Release);
            }
            if top {
                run.end_update();
            }
        }
    }

    #[inline(never)]
    pub(super) fn try_hot_flip(&self, w: u32, id: u32, ver: u64, op: Flip) -> bool {
        self.slab.hot_get(ver).is_some_and(|h| {
            let (run, cov) = self.slab.run_and_coverage(id);
            self.active_runs[w as usize].store(id, SeqCst);
            let wit = h.witness.load(Acquire);
            let ok = run.version.load(SeqCst) == ver
                && wit != GONE
                && (op == Flip::Join || (wit != w && h.has(w)));
            if ok {
                h.flip(cov, &self.slab, &self.interned_workers, w, op, ver);
            }
            self.active_runs[w as usize].store(GONE, Release);
            ok
        })
    }

    #[inline(never)]
    pub(super) fn try_leave_hot(&self, w: u32, id: u32, gen: Option<u32>, off: &mut [u32]) -> bool {
        let (run, writer) = self.slab.run_and_writer(id);
        let (win, ver) = run.snapshot_full(writer);
        let ok = win.forwards == NONE
            && gen.is_none_or(|g| g == (ver >> 32) as u32)
            && covers_whole_run(off, win.len)
            && self.try_hot_flip(w, id, ver, Flip::Leave);
        if ok {
            self.debit(w, win.len as usize);
        }
        ok
    }
}

pub(super) fn covers_whole_run(off: &mut [u32], len: u32) -> bool {
    let n = len as usize;
    if off.len() == n && off.iter().enumerate().all(|(i, &o)| o == i as u32) {
        return true;
    }
    off.len() >= n && {
        off.sort_unstable();
        let step = |k, &o| (o <= k).then_some(k + u32::from(o == k));
        off.iter().try_fold(0u32, step) == Some(len)
    }
}
