//! Adaptive hot-run coverage: 64 cache-line-padded stripes (`HOT_DIRECT`) switching on
//! the writer side to flat-combined contiguous coverage words once a reader visits.
//! - Witness: `witness.0 == GONE` iff all stripes are 0; a departing witness drains and
//!   hands off under `meta` (installing a first witness needs no version step).
//! - Dekker: `try_hot_flip` stores `active_runs[w]` then loads `version`, paired with
//!   `begin_update` + `drain_hot` before any window, mode, slot, or departing-witness change.

use std::sync::atomic::{AtomicBool, Ordering::*};

use super::*;

pub(super) const HOT_DIRECT: u64 = 0x0100_0000;
pub(super) const HOT_MASK: u64 = 0x7F << 25;
pub(super) const SEQ_MASK: u64 = 0x00FF_FFFF;
pub(super) const PROMOTE_MISSES: u64 = 4;

type MetaGuard<'a> = parking_lot::MutexGuard<'a, RunMeta>;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Flip {
    Join,
    Leave,
}

pub(super) const fn hot_slot(v: u64) -> Option<usize> {
    (((v & HOT_MASK) >> 25) as usize).checked_sub(1)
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
        let f = |s: usize| Some(self.stripes[s].load(Relaxed)).filter(|&b| b != 0);
        let at = |s| f(s).map(|b| b.trailing_zeros() * 64 + s as u32);
        (0..64).find_map(at).unwrap_or(GONE)
    }

    pub(super) fn read_words(&self, dst: &mut [u64], n: usize) {
        let mask = (1u64 << dst.len()) - 1;
        for (s, st) in self.stripes[..n.min(64)].iter().enumerate() {
            let mut b = st.load(Relaxed) & mask;
            while b != 0 {
                dst[b.trailing_zeros() as usize] |= 1u64 << s;
                b &= b - 1;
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
        (op == Flip::Join).then(|| st.fetch_or(bit, SeqCst));
        (op == Flip::Leave).then(|| st.fetch_and(!bit, SeqCst));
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
        for i in 0..words {
            let mut val = from.cell(i).map_or(0, |c| c.swap(0, Relaxed));
            while val != 0 {
                self.stripes[val.trailing_zeros() as usize].fetch_or(1u64 << i, Relaxed);
                val &= val - 1;
            }
        }
        self.witness.0.store(self.any_holder(), Relaxed);
    }
}

pub(super) struct HotPool([OnceLock<Box<HotCoverage>>; 64], AtomicU64);

impl RunSlab {
    pub(super) fn hot_get(&self, v: u64) -> Option<&HotCoverage> {
        hot_slot(v).and_then(|s| self.hot_slot_ref(s))
    }

    #[cold]
    fn hot_slot_ref(&self, s: usize) -> Option<&HotCoverage> {
        self.hot.get().and_then(|p| p.0[s].get()).map(Box::as_ref)
    }

    pub(super) fn hot_bytes(&self) -> usize {
        let Some(p) = self.hot.get() else { return 0 };
        size_of::<HotPool>()
            + p.0.iter().filter(|s| s.get().is_some()).count() * size_of::<HotCoverage>()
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
            let tag = (u64::from(exp) << 36) + (u64::from(id) << 4);
            let cur = self.hot_misses[id as usize & 63].load(Relaxed);
            let hits = u64::from(cur & !0xF == tag) * (cur & 0xF) + 1;
            let cold = hits < PROMOTE_MISSES;
            self.hot_misses[id as usize & 63].store(u64::from(cold) * (tag + hits), Relaxed);
            let mk = || Box::new(HotPool([const { OnceLock::new() }; 64], AtomicU64::new(!0)));
            let take = |m: u64| (m != 0).then(|| m & (m - 1));
            if !cold {
                let pool = self.slab.hot.get_or_init(mk);
                if let Ok(prev) = pool.1.try_update(AcqRel, Relaxed, take) {
                    let slot = prev.trailing_zeros() as usize;
                    let hot = pool.0[slot].get_or_init(HotCoverage::new);
                    run.begin_update();
                    hot.load_from(cov, self.coverage_words());
                    run.end_update_flags(0, (((slot + 1) as u64) << 25) + HOT_DIRECT);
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
        let (run, wr, cov) = self.slab.run_writer_and_coverage(id);
        let (meta, v) = (wr.meta.lock(), run.version.load(Relaxed));
        let ok = !meta.dead && v & HOT_DIRECT != 0;
        if let Some(h) = ok.then(|| self.slab.hot_get(v)).flatten() {
            run.begin_update();
            self.drain_hot(id, v);
            h.copy_into(cov, &self.slab, &self.interned_workers);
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
        let Some((slot, p)) = hot_slot(v).zip(self.slab.hot.get()) else {
            return run.end_update();
        };
        if let Some(h) = p.0[slot].get() {
            let cov = self.slab.coverage(id);
            h.stripes.iter().for_each(|s| s.store(0, Relaxed));
            (0..self.words).for_each(|i| _ = cov.cell(i).map(|c| c.store(0, Relaxed)));
            h.witness.0.store(GONE, Relaxed);
            h.witness.1.store(false, Relaxed);
        }
        run.end_update_flags(HOT_MASK + HOT_DIRECT, 0);
        p.1.fetch_or(1u64 << slot, Release);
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
    pub(super) fn try_hot_flip(&self, w: u32, id: u32, ver: u64, len: u32, op: Flip) -> bool {
        let ok = |h: &&HotCoverage| ver & HOT_DIRECT == 0 || !h.witness.1.load(Relaxed);
        self.slab.hot_get(ver).filter(ok).is_some_and(|h| {
            let (run, wr, cov) = self.slab.run_writer_and_coverage(id);
            self.active_runs[w as usize].store(id, SeqCst);
            let j = op == Flip::Join;
            let ok = run.version.load(SeqCst) == ver
                && (run.len.load(Relaxed), run.partials.load(Relaxed)) == (len, NONE)
                && (j || (wr.forwards.load(Relaxed) == NONE && h.has(w)))
                && matches!(h.witness.0.load(Acquire), t if t != GONE && (j || t != w));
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
            && self.try_hot_flip(w, id, ver, win.len, Flip::Leave);
        ok.then(|| self.debit(w, win.len as usize));
        ok
    }

    #[cold]
    pub(super) fn claim_locked(&self, id: u32, exp: u32, off: usize, ch: u32, hd: u64) -> Claim {
        let (r, wr) = self.slab.run_and_writer(id);
        let meta = wr.meta.lock();
        let (len, dead) = (r.len(), meta.dead || r.generation() != exp);
        let p = || r.block.load(Relaxed) + r.base.load(Relaxed) + off as u32;
        if dead || off > len || (off < len && self.arena.words(p(), 1)[0].load(Relaxed) == hd) {
            return Claim::Changed;
        }
        let c = self.slab.run(ch);
        c.start.store((r.start() + off) as u32, Relaxed);
        let f = |x: Option<(u32, u32)>| x.map_or(Claim::Inserted, |(o, g)| Claim::Exists(o, g));
        self.link_child(id, r, wr, off, hd, ch)
            .map_or(Claim::Full, f)
    }
}

pub(super) fn covers_whole_run(off: &mut [u32], len: u32) -> bool {
    (0..len).eq(off.iter().copied())
        || (off.len() >= len as usize && {
            off.sort_unstable();
            let f = |k, &o| (o <= k).then_some(k + u32::from(o == k));
            off.iter().try_fold(0u32, f) == Some(len)
        })
}
