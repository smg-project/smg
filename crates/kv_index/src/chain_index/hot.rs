//! Adaptive hot-run coverage: 64 cache-line-padded stripes (`HOT_DIRECT`) switching on
//! the writer side to flat-combined contiguous coverage words once a reader visits.
//! - Witness: `witness.0 == GONE` iff all stripes are 0; a departing witness drains and
//!   hands off under `meta` (installing a first witness needs no version step).
//! - Dekker: `try_hot_flip` stores `active_runs[w]` then loads `version`, paired with
//!   `begin_update` + `drain_hot` before any window, mode, slot, or departing-witness change.

use std::sync::atomic::{AtomicBool, Ordering::*};

use parking_lot::MutexGuard;

use super::*;

pub(super) const HOT_DIRECT: u64 = 0x0100_0000;
const HOT_SHIFT: u32 = 25;
pub(super) const HOT_MASK: u64 = 0x7F << HOT_SHIFT;
pub(super) const SEQ_MASK: u64 = 0x00FF_FFFF;
pub(super) const PROMOTE_MISSES: u64 = 4;

type MetaGuard<'a> = MutexGuard<'a, RunMeta>;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Flip {
    Join,
    Leave,
}

pub(super) const fn hot_slot(v: u64) -> Option<usize> {
    (((v & HOT_MASK) >> HOT_SHIFT) as usize).checked_sub(1)
}

pub(super) struct HotCoverage {
    stripes: [CachePadded<AtomicU64>; 64],
    // (anchor witness worker id, reader hint requesting combined mode).
    pub(super) witness: CachePadded<(AtomicU32, AtomicBool)>,
    // Flat-combiner sequence counters: [started, want, done].
    seq: [CachePadded<AtomicU64>; 3],
    combining: CachePadded<AtomicBool>,
}

impl HotCoverage {
    fn new() -> Box<Self> {
        Box::new(Self {
            stripes: [const { CachePadded::new(AtomicU64::new(0)) }; 64],
            witness: CachePadded::new((AtomicU32::new(GONE), AtomicBool::new(false))),
            seq: [const { CachePadded::new(AtomicU64::new(0)) }; 3],
            combining: CachePadded::new(AtomicBool::new(false)),
        })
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

    fn read_words(&self, dst: &mut [u64], n: usize) {
        for (s, st) in self.stripes[..n.min(64)].iter().enumerate() {
            let b = st.load(Relaxed);
            for (i, w) in dst.iter_mut().enumerate() {
                *w |= ((b >> i) & 1) << s;
            }
        }
    }

    pub(super) fn copy_into(&self, to: Coverage<'_>, slab: &RunSlab, n: &AtomicUsize) {
        let words = slab.live_words.load(Acquire).min(slab.words);
        let mut vals = [0u64; MAX_WORDS];
        self.read_words(&mut vals[..words], n.load(Acquire));
        for (i, &v) in vals[..words].iter().enumerate() {
            let cell = (v != 0).then(|| to.cell_or_make(i)).or_else(|| to.cell(i));
            if let Some(c) = cell.filter(|c| c.load(Relaxed) != v) {
                fence(Acquire);
                c.store(v, Release);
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
        if v & HOT_DIRECT == 0 {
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
                        self.copy_into(cov, slab, n);
                        self.seq[2].store(cur, Release);
                    }
                    self.combining.store(false, SeqCst);
                }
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
        self.witness.0.store(wit, Relaxed);
    }
}

pub(super) struct HotPool([OnceLock<Box<HotCoverage>>; 64], AtomicU64);

impl RunSlab {
    pub(super) fn hot_get(&self, v: u64) -> Option<&HotCoverage> {
        hot_slot(v).and_then(|s| self.hot_slot_ref(s))
    }

    #[cold]
    fn hot_slot_ref(&self, s: usize) -> Option<&HotCoverage> {
        let h = self.hot.get().and_then(|p| p.0[s].get()).map(Box::as_ref);
        debug_assert!(h.is_some());
        h
    }

    pub(super) fn hot_bytes(&self) -> usize {
        let Some(p) = self.hot.get() else { return 0 };
        let slots = p.0.iter().filter(|s| s.get().is_some()).count();
        size_of::<HotPool>() + slots * size_of::<HotCoverage>()
    }
}

impl ChainIndex {
    #[inline(always)]
    pub(super) fn has_cov(&self, cov: Coverage<'_>, v: u64, w: u32) -> bool {
        let h = self.slab.hot_get(v);
        h.map_or_else(|| has(cov, w), |h| h.has(w))
    }

    pub(super) fn is_empty_cov(&self, cov: Coverage<'_>, v: u64) -> bool {
        let h = self.slab.hot_get(v);
        let empty = || coverage_is_empty(cov, self.coverage_words());
        h.map_or_else(empty, |h| h.witness.0.load(Acquire) == GONE)
    }

    pub(super) fn set_full(&self, id: u32, cov: Coverage<'_>, v: u64, w: u32, op: Flip) {
        match (v & HOT_MASK != 0, op) {
            (true, _) => self.hot_write_locked(id, w, op),
            (false, Flip::Join) => set(cov, w),
            (false, Flip::Leave) => clear(cov, w),
        }
    }

    #[cold]
    pub(super) fn lock_slow<'a>(&self, id: u32, w: &'a RunWriter, exp: u32) -> MetaGuard<'a> {
        let meta = w.meta.lock();
        let (run, cov) = self.slab.run_and_coverage(id);
        let v = run.version.load(Relaxed);
        if !meta.dead && !is_root(id) && v & HOT_MASK == 0 && (v >> 32) as u32 == exp {
            let (cell, tag) = (&self.hot_misses[id as usize & 63], u64::from(id) << 8);
            let cur = cell.load(Relaxed);
            let hits = u64::from(cur & !0xFF == tag) * (cur & 0xFF) + 1;
            let cold = hits < PROMOTE_MISSES;
            cell.store(u64::from(cold) * (tag + hits), Relaxed);
            let mk = || Box::new(HotPool([const { OnceLock::new() }; 64], AtomicU64::new(!0)));
            let take = |m: u64| (m != 0).then(|| m & (m - 1));
            if !cold {
                let pool = self.slab.hot.get_or_init(mk);
                if let Ok(prev) = pool.1.try_update(AcqRel, Relaxed, take) {
                    let slot = prev.trailing_zeros() as usize;
                    let hot = pool.0[slot].get_or_init(HotCoverage::new);
                    run.begin_update();
                    hot.load_from(cov, self.coverage_words());
                    let tag = (((slot + 1) as u64) << HOT_SHIFT) + HOT_DIRECT;
                    run.end_update_flags(0, tag);
                }
            }
        }
        meta
    }

    #[cold]
    pub(super) fn or_hot_cov(&self, v: u64, dst: &mut [u64]) {
        if let Some(h) = self.slab.hot_get(v) {
            (!h.witness.1.load(Relaxed)).then(|| h.witness.1.store(true, Relaxed));
            h.read_words(dst, self.interned_workers.load(Acquire));
        }
    }

    #[cold]
    pub(super) fn switch_hot_to_combined(&self, id: u32) {
        let (run, writer, cov) = self.slab.run_writer_and_coverage(id);
        let (meta, v) = (writer.meta.lock(), run.version.load(Relaxed));
        if !meta.dead && v & HOT_DIRECT != 0 {
            self.slab.hot_get(v).inspect(|h| {
                run.begin_update();
                self.drain_hot(id, v);
                h.copy_into(cov, &self.slab, &self.interned_workers);
                run.end_update_flags(HOT_DIRECT, 0);
            });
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
        let pool = self.slab.hot.get();
        debug_assert!(pool.is_some());
        if let Some(h) = pool.and_then(|p| p.0[slot].get()) {
            let cov = self.slab.coverage(id);
            h.stripes.iter().for_each(|s| s.store(0, Relaxed));
            (0..self.words).for_each(|i| _ = cov.cell(i).map(|c| c.store(0, Relaxed)));
            h.witness.0.store(GONE, Relaxed);
            h.witness.1.store(false, Relaxed);
        }
        run.end_update_flags(HOT_MASK + HOT_DIRECT, 0);
        pool.inspect(|p| _ = p.1.fetch_or(1u64 << slot, Release));
    }

    #[cold]
    pub(super) fn hot_write_locked(&self, id: u32, w: u32, op: Flip) {
        let (run, cov) = self.slab.run_and_coverage(id);
        let v = run.version.load(Relaxed);
        if let Some(h) = self.slab.hot_get(v) {
            let (wit, even) = (h.witness.0.load(Relaxed), v & 1 == 0);
            let handoff = op == Flip::Leave && wit == w;
            let switch = even && v & HOT_DIRECT != 0 && h.witness.1.load(Relaxed);
            let top = switch || (handoff && even);
            top.then(|| run.begin_update());
            (handoff || switch).then(|| self.drain_hot(id, v));
            h.flip(cov, &self.slab, &self.interned_workers, w, op, v);
            (op == Flip::Join && wit == GONE).then(|| h.witness.0.store(w, Release));
            handoff.then(|| h.witness.0.store(h.any_holder(), Release));
            switch.then(|| h.copy_into(cov, &self.slab, &self.interned_workers));
            top.then(|| run.end_update_flags(if switch { HOT_DIRECT } else { 0 }, 0));
        }
    }

    #[inline(never)]
    pub(super) fn try_hot_flip(&self, w: u32, id: u32, ver: u64, op: Flip) -> bool {
        let ok = |h: &&HotCoverage| ver & HOT_DIRECT == 0 || !h.witness.1.load(Relaxed);
        self.slab.hot_get(ver).filter(ok).is_some_and(|h| {
            let (run, cov) = self.slab.run_and_coverage(id);
            self.active_runs[w as usize].store(id, SeqCst);
            let wit = h.witness.0.load(Acquire);
            let ok = run.version.load(SeqCst) == ver
                && wit != GONE
                && (op == Flip::Join || (wit != w && h.has(w)));
            ok.then(|| h.flip(cov, &self.slab, &self.interned_workers, w, op, ver));
            self.active_runs[w as usize].store(GONE, Release);
            ok
        })
    }

    #[inline(never)]
    pub(super) fn try_leave_hot(&self, w: u32, id: u32, gen: Option<u32>, off: &mut [u32]) -> bool {
        let (run, writer) = self.slab.run_and_writer(id);
        let (win, ver) = run.snapshot_full(writer);
        let ok = (win.forwards, win.partials) == (NONE, NONE)
            && gen.is_none_or(|g| g == (ver >> 32) as u32)
            && covers_whole_run(off, win.len)
            && self.try_hot_flip(w, id, ver, Flip::Leave);
        ok.then(|| self.debit(w, win.len as usize));
        ok
    }
}

pub(super) fn covers_whole_run(off: &mut [u32], len: u32) -> bool {
    let n = len as usize;
    (off.len() == n && off.iter().enumerate().all(|(i, &o)| o == i as u32))
        || (off.len() >= n && {
            off.sort_unstable();
            let step = |k, &o| (o <= k).then_some(k + u32::from(o == k));
            off.iter().try_fold(0u32, step) == Some(len)
        })
}
