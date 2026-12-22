//! Adaptive hot-run coverage: 64 cache-line-padded stripes (`HOT_DIRECT`) switching on
//! the writer side to flat-combined contiguous coverage words once a reader visits.
//! - Witness: outside a handoff, `witness.0 == GONE` iff all stripes are 0; a departing
//!   witness stores `witness.0 = GONE` (`SeqCst`) and drains without stepping `version`.
//! - Dekker: `try_hot_flip` stores `active_runs[w]` then loads `version` and `witness.0`,
//!   paired with `drain_hot` in splits, kills, the combined-mode switch, and witness handoffs.

use std::sync::atomic::{AtomicBool, Ordering::*};

use super::*;

pub(super) const HOT_DIRECT: u64 = 0x0100_0000;
pub(super) const HOT_MASK: u64 = 0x7F << 25;
pub(super) const HINT_BIT: u64 = 1 << 31;
pub(super) const SEQ_MASK: u64 = 0x00FF_FFFF;
pub(super) const PROMOTE_MISSES: u64 = 4;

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
    // (anchor witness worker id, owner tag (gen << 32 | id) + HINT_BIT requesting combined mode).
    pub(super) witness: CachePadded<(AtomicU32, AtomicU64)>,
    // Flat-combiner sequence counters: [started, want, done].
    seq: [CachePadded<AtomicU64>; 3],
    combining: CachePadded<AtomicBool>,
}

impl HotCoverage {
    pub(super) fn has(&self, w: u32) -> bool {
        self.stripes[(w & 63) as usize].load(Relaxed) & (1u64 << (w >> 6)) != 0
    }

    pub(super) fn hinted(&self) -> bool {
        self.witness.1.load(Relaxed) & HINT_BIT != 0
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
        fence(Acquire);
        for (i, &v) in vals[..words].iter().enumerate() {
            let cell = (v != 0).then(|| to.cell_or_make(i)).or_else(|| to.cell(i));
            let _ = cell.map(|c| (c.load(Relaxed) != v).then(|| c.store(v, Release)));
        }
    }

    /// Updates the worker's stripe bit and, in combined mode, flat-combines into `cov`.
    fn flip(&self, cov: Coverage<'_>, slab: &RunSlab, n: &AtomicUsize, w: u32, op: Flip, v: u64) {
        let (st, bit) = (&self.stripes[(w & 63) as usize], 1u64 << (w >> 6));
        (op == Flip::Join).then(|| st.fetch_or(bit, SeqCst));
        (op == Flip::Leave).then(|| st.fetch_and(!bit, SeqCst));
        if v & HOT_DIRECT == 0 {
            let (s, target) = (&self.seq, self.seq[0].load(SeqCst) + 1);
            s[1].fetch_max(target, SeqCst);
            while s[2].load(Acquire) < target {
                if self.combining.load(Relaxed) {
                    std::hint::spin_loop();
                } else if !self.combining.swap(true, Acquire) {
                    for _ in (0..8).take_while(|_| s[1].load(SeqCst) != s[0].load(Relaxed)) {
                        let cur = s[0].load(Relaxed) + 1;
                        s[0].store(cur, Release);
                        fence(SeqCst);
                        self.copy_into(cov, slab, n);
                        s[2].store(cur, Release);
                    }
                    self.combining.store(false, SeqCst);
                }
            }
        }
    }
}

pub(super) struct HotPool(pub(super) [OnceLock<Box<HotCoverage>>; 64], AtomicU64);

impl ChainIndex {
    #[inline(always)]
    pub(super) fn has_cov(&self, id: u32, w: u32) -> bool {
        let (r, c) = self.slab.run_and_coverage(id);
        let h = self.slab.hot_get(r.version.load(Relaxed));
        Option::map_or_else(h, || has(c, w), |h| h.has(w))
    }

    pub(super) fn is_empty_cov(&self, cov: Coverage<'_>, v: u64) -> bool {
        let h = self.slab.hot_get(v);
        let empty = || coverage_is_empty(cov, self.coverage_words());
        h.map_or_else(empty, |h| h.witness.0.load(Acquire) == GONE)
    }

    #[cold]
    pub(super) fn lock_slow(&self, id: u32, exp: u32) -> parking_lot::MutexGuard<'_, RunMeta> {
        let (run, w, cov) = self.slab.run_writer_and_coverage(id);
        let (meta, v) = (w.meta.lock(), run.version.load(Relaxed));
        if !meta.dead && !is_root(id) && v & HOT_MASK == 0 && (v >> 32) as u32 == exp {
            let tag = (u64::from(exp) << 36) + (u64::from(id) << 4);
            let cur = self.hot_misses[id as usize & 63].load(Relaxed);
            let hits = u64::from(cur & !0xF == tag) * (cur & 0xF) + 1;
            let cold = hits < PROMOTE_MISSES;
            self.hot_misses[id as usize & 63].store(u64::from(cold) * (tag + hits), Relaxed);
            let mk = || Box::new(HotPool([const { OnceLock::new() }; 64], AtomicU64::new(!0)));
            let take = |m: u64| (m != 0).then(|| m & (m - 1));
            let p = (!cold).then(|| self.slab.hot.get_or_init(mk));
            if let Some((p, Ok(prev))) = p.map(|p| (p, p.1.try_update(AcqRel, Relaxed, take))) {
                let slot = prev.trailing_zeros() as usize;
                let hot = p.0[slot].get_or_init(|| {
                    Box::new(HotCoverage {
                        stripes: [const { CachePadded::new(AtomicU64::new(0)) }; 64],
                        witness: CachePadded::new((AtomicU32::new(GONE), AtomicU64::new(0))),
                        seq: [const { CachePadded::new(AtomicU64::new(0)) }; 3],
                        combining: CachePadded::new(AtomicBool::new(false)),
                    })
                });
                hot.witness.1.store((v >> 32 << 32) + id as u64, Relaxed);
                run.begin_update();
                for i in 0..self.coverage_words() {
                    let mut val = cov.cell(i).map_or(0, |c| c.swap(0, Relaxed));
                    while val != 0 {
                        hot.stripes[val.trailing_zeros() as usize].fetch_or(1u64 << i, Relaxed);
                        val &= val - 1;
                    }
                }
                hot.witness.0.store(hot.any_holder(), Relaxed);
                run.end_update_flags(0, (((slot + 1) as u64) << 25) + HOT_DIRECT);
            }
        }
        meta
    }

    #[cold]
    pub(super) fn or_hot(&self, id: u32, v: u64, dst: &mut [u64]) {
        if let Some(h) = self.slab.hot_get(v) {
            let (t, c) = ((v >> 32 << 32) + id as u64, &h.witness.1);
            (c.load(Relaxed) == t).then(|| c.compare_exchange(t, t + HINT_BIT, Relaxed, Relaxed));
            h.read_words(dst, self.interned_workers.load(Acquire));
        }
    }

    pub(super) fn direct_hinted(&self, v: u64) -> bool {
        v & HOT_DIRECT != 0 && self.slab.hot_get(v).is_some_and(HotCoverage::hinted)
    }

    /// Locks `meta` and switches a live direct hot run to combined mode (`force` bypasses hint).
    pub(super) fn switch_hot(&self, id: u32, force: bool) {
        let m = self.slab.writer(id).meta.lock();
        (!m.dead).then(|| self.apply_hot(id, self.slab.coverage(id), None, force));
    }

    pub(super) fn drain_hot(&self, id: u32, v: u64) {
        let n = (v & HOT_MASK != 0).then(|| self.interned_workers.load(SeqCst));
        for s in &self.active_runs[..n.unwrap_or(0)] {
            while s.load(SeqCst) == id {
                std::hint::spin_loop();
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
            h.witness.1.store(0, Relaxed);
        }
        run.end_update_flags(HOT_MASK + HOT_DIRECT, 0);
        p.1.fetch_or(1u64 << slot, Release);
    }

    /// Flips worker `w`'s full-run bit under `meta`, draining on witness handoff or hinted switch.
    pub(super) fn set_full(&self, id: u32, cov: Coverage<'_>, w: u32, op: Flip) {
        self.apply_hot(id, cov, Some((w, op)), false);
    }

    /// Under `meta`, drains and switches an even hinted direct hot run to combined mode.
    pub(super) fn switch_if_hinted(&self, id: u32) {
        self.apply_hot(id, self.slab.coverage(id), None, false);
    }

    fn apply_hot(&self, id: u32, cov: Coverage<'_>, change: Option<(u32, Flip)>, force: bool) {
        let run = self.slab.run(id);
        let v = run.version.load(Relaxed);
        if let Some(h) = self.slab.hot_get(v) {
            let (wit, even) = (h.witness.0.load(Relaxed), v & 1 == 0);
            let handoff = matches!(change, Some((w, Flip::Leave)) if wit == w);
            let switch = even && v & HOT_DIRECT != 0 && (force || h.hinted());
            switch.then(|| run.begin_update());
            handoff.then(|| h.witness.0.store(GONE, SeqCst));
            (handoff || switch).then(|| self.drain_hot(id, v));
            if let Some((w, op)) = change {
                h.flip(cov, &self.slab, &self.interned_workers, w, op, v);
                (op == Flip::Join && wit == GONE).then(|| h.witness.0.store(w, Release));
            }
            handoff.then(|| h.witness.0.store(h.any_holder(), Release));
            switch.then(|| h.copy_into(cov, &self.slab, &self.interned_workers));
            switch.then(|| run.end_update_flags(HOT_DIRECT, 0));
        } else if let Some((w, op)) = change {
            (if op == Flip::Join { set } else { clear })(cov, w);
        }
    }

    #[inline(never)]
    pub(super) fn try_hot_flip(&self, w: u32, id: u32, r: (u64, u64), n: usize, op: Flip) -> bool {
        let ok = |h: &&HotCoverage| r.0 & HOT_DIRECT == 0 || !h.hinted();
        self.slab.hot_get(r.0).filter(ok).is_some_and(|h| {
            let ((run, wr, cov), j) = (self.slab.run_writer_and_coverage(id), op == Flip::Join);
            self.active_runs[w as usize].store(id, SeqCst);
            let ok = (run.version.load(SeqCst), SEQLOCK_WRAPS.load(Relaxed)) == r
                && (run.len.load(Relaxed) as usize, run.partials.load(Relaxed)) == (n, NONE)
                && (j || (wr.forwards.load(Relaxed) == NONE && h.has(w)))
                && matches!(h.witness.0.load(SeqCst), t if t != GONE && (j || t != w));
            ok.then(|| h.flip(cov, &self.slab, &self.interned_workers, w, op, r.0));
            self.active_runs[w as usize].store(GONE, Release);
            ok.then(|| (if j { Self::credit } else { Self::debit })(self, w, n));
            ok
        })
    }

    #[inline(never)]
    pub(super) fn try_leave_hot(&self, w: u32, id: u32, gen: Option<u32>, off: &mut [u32]) -> bool {
        let (run, writer) = self.slab.run_and_writer(id);
        let (win, rev) = run.snapshot_full(writer);
        (win.forwards, win.partials) == (NONE, NONE)
            && gen.is_none_or(|g| g == (rev.0 >> 32) as u32)
            && covers_whole_run(off, win.len)
            && self.try_hot_flip(w, id, rev, win.len as usize, Flip::Leave)
    }

    #[cold]
    pub(super) fn claim_locked(&self, id: u32, exp: u32, off: usize, ch: u32, hd: u64) -> Claim {
        let ((r, wr), c) = (self.slab.run_and_writer(id), self.slab.run(ch));
        let (m, n) = (wr.meta.lock(), r.len());
        if m.dead || r.generation() != exp || off > n || (off < n && self.hash_at(r, off) == hd) {
            return Claim::Changed;
        }
        c.start.store((r.start() + off) as u32, Relaxed);
        let f = |x: Option<(u32, u32)>| x.map_or(Claim::Inserted, |(o, g)| Claim::Exists(o, g));
        Result::map_or(self.link_child(id, r, wr, off, hd, ch), Claim::Full, f)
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
