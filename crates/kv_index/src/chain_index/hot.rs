//! Adaptive hot-run coverage: 64 cache-line-padded stripes (`HOT_DIRECT`) switching on
//! the writer side to flat-combined contiguous coverage words once a reader visits.
//! - Witness: outside a handoff, `witness.0 == GONE` iff all stripes are 0; a departing
//!   witness stores `witness.0 = GONE` (`SeqCst`) and drains without stepping `version`.
//! - Dekker: `try_hot_flip` stores `active_runs[w]` then loads `version` and `witness.0`,
//!   paired with `drain_hot` in splits, kills, the combined-mode switch, and witness handoffs.

use super::{Ordering::*, *};

pub(super) const HOT_DIRECT: u64 = 0x0100_0000;
pub(super) const HOT_MASK: u64 = 0x7F << 25;
pub(super) const SEQ_MASK: u64 = 0x00FF_FFFF;
pub(super) const PROMOTE_MISSES: u64 = 4;

pub(super) const fn hot_slot(v: u64) -> Option<usize> {
    (((v & HOT_MASK) >> 25) as usize).checked_sub(1)
}

#[derive(Default)]
pub(super) struct HotCoverage {
    // 0..64: per-stripe coverage bitmasks; comb: combiner [started, want, done, lock].
    s: [[CachePadded<AtomicU64>; 32]; 2],
    comb: [CachePadded<AtomicU64>; 4],
    // (anchor witness worker id, owner tag (gen << 32 | id) + bit 31 requesting combined mode).
    pub(super) witness: CachePadded<(AtomicU32, AtomicU64)>,
}

impl HotCoverage {
    pub(super) fn has(&self, w: u32) -> bool {
        self.s.as_flattened()[(w & 63) as usize].load(Relaxed) & (1u64 << (w >> 6)) != 0
    }

    pub(super) fn hinted(&self) -> bool {
        self.witness.1.load(Relaxed) & (1 << 31) != 0
    }

    fn any_holder(&self) -> u32 {
        let f = |i: usize| Some(self.s.as_flattened()[i].load(Relaxed)).filter(|&b| b != 0);
        let at = |i| f(i).map(|b| b.trailing_zeros() * 64 + i as u32);
        (0..64).find_map(at).unwrap_or(GONE)
    }

    pub(super) fn read_words(&self, dst: &mut [u64], n: usize) {
        for (s, st) in self.s.as_flattened()[..n.min(64)].iter().enumerate() {
            let mut b = st.load(Relaxed) & ((1u64 << dst.len()) - 1);
            while b != 0 {
                let _ = (dst[b.trailing_zeros() as usize] |= 1u64 << s, b &= b - 1);
            }
        }
    }
}

pub(super) struct HotPool(pub(super) [OnceLock<Box<HotCoverage>>; 64], AtomicU64);

impl ChainIndex {
    pub(super) fn copy_hot(&self, h: &HotCoverage, to: Coverage<'_>) {
        let (mut v, n) = ([0u64; MAX_WORDS], self.coverage_words());
        h.read_words(&mut v[..n], self.interned.load(Acquire));
        let cell = |i, w| (w != 0).then(|| to.cell_or_make(i)).or_else(|| to.cell(i));
        let put = |i, w| cell(i, w).map(|c| (c.load(Relaxed) != w).then(|| c.store(w, Release)));
        let _ = (fence(Acquire), (0..n).for_each(|i| _ = put(i, v[i])));
    }

    /// Updates the worker's stripe bit and, in combined mode, flat-combines into `cov`.
    fn flip_hot(&self, h: &HotCoverage, cov: Coverage<'_>, w: u32, j: bool, v: u64) {
        let (s, b) = (&h.s.as_flattened()[(w & 63) as usize], 1u64 << (w >> 6));
        Option::unwrap_or_else(j.then(|| s.fetch_or(b, SeqCst)), || s.fetch_and(!b, SeqCst));
        if let Some(t) = (v & HOT_DIRECT == 0).then(|| h.comb[0].load(SeqCst) + 1) {
            let (s, _) = (&h.comb, h.comb[1].fetch_max(t, SeqCst));
            while s[2].load(Acquire) < t {
                let ok = s[3].load(Relaxed) == 0 && s[3].swap(1, Acquire) == 0;
                for _ in (0..8).take_while(|_| ok && s[1].load(SeqCst) != s[0].load(Relaxed)) {
                    let c = (s[0].fetch_add(1, Release) + 1, fence(SeqCst)).0;
                    let _ = (self.copy_hot(h, cov), s[2].store(c, Release));
                }
                let _ = (ok.then(|| s[3].store(0, SeqCst)), std::hint::spin_loop());
            }
        }
    }

    pub(super) fn has_cov(&self, id: u32, w: u32) -> bool {
        let h = self.slab.hot_get(self.slab.run(id).version.load(Relaxed));
        Option::map_or_else(h, || has(self.slab.coverage(id), w), |h| h.has(w))
    }

    /// Callers hold `meta`: a witness handoff in flight reads as empty.
    pub(super) fn is_empty_cov(&self, cov: Coverage<'_>, r: RunAt<'_>) -> bool {
        let h = self.slab.hot_get(r.version.load(Relaxed));
        let empty = || coverage_is_empty(cov, self.coverage_words());
        h.map_or_else(empty, |h| h.witness.0.load(Acquire) == GONE)
    }

    pub(super) fn lock_slow(&self, id: u32, exp: u32) -> parking_lot::MutexGuard<'_, RunMeta> {
        let ((run, w, c), n) = (self.slab.run_writer_and_coverage(id), self.coverage_words());
        let (meta, v) = (w.meta.lock(), run.version.load(Relaxed));
        if !meta.dead && !is_root(id) && v & HOT_MASK == 0 && (v >> 32) as u32 == exp {
            let m = &self.hot_misses[id as usize & 63];
            let (tag, cur) = ((v >> 32 << 32) + ((id as u64) << 4), m.load(Relaxed));
            let hits = u64::from(cur & !0xF == tag) * (cur & 0xF) + 1;
            m.store(u64::from(hits < PROMOTE_MISSES) * (tag + hits), Relaxed);
            let mk = || Box::new(HotPool([const { OnceLock::new() }; 64], AtomicU64::new(!0)));
            let take = |m: u64| (m != 0).then(|| m & (m - 1));
            let p = (hits >= PROMOTE_MISSES).then(|| self.slab.hot.get_or_init(mk));
            if let Some((p, Ok(prev))) = p.map(|p| (p, p.1.try_update(AcqRel, Relaxed, take))) {
                let (slot, own) = (prev.trailing_zeros() as usize, (v >> 32 << 32) + id as u64);
                let (h, ()) = (p.0[slot].get_or_init(Default::default), run.begin_update());
                let (s, ()) = (h.s.as_flattened(), h.witness.1.store(own, Relaxed));
                let f = |b, v| (0..64).for_each(|k| _ = s[k].fetch_or(((v >> k) & 1) * b, Relaxed));
                (0..n).for_each(|i| f(1 << i, c.cell(i).map_or(0, |x| x.swap(0, Relaxed))));
                h.witness.0.store(h.any_holder(), Relaxed);
                run.end_update_flags(0, (((slot + 1) as u64) << 25) + HOT_DIRECT);
            }
        }
        meta
    }

    #[cold]
    pub(super) fn or_hot(&self, id: u32, v: u64, dst: &mut [u64]) {
        if let Some(h) = self.slab.hot_get(v) {
            let (t, c) = ((v >> 32 << 32) + id as u64, &h.witness.1);
            (c.load(Relaxed) == t).then(|| c.compare_exchange(t, t + (1 << 31), Relaxed, Relaxed));
            h.read_words(dst, self.interned.load(Acquire));
        }
    }

    /// Locks `meta` and switches a live direct hot run to combined mode (`force` bypasses hint).
    pub(super) fn switch_hot(&self, id: u32, force: bool) {
        let m = self.slab.writer(id).meta.lock();
        (!m.dead).then(|| self.apply_hot(id, self.slab.coverage(id), None, force));
    }

    pub(super) fn drain_hot(&self, id: u32, v: u64) {
        let n = (v & HOT_MASK != 0).then(|| self.interned.load(SeqCst));
        for s in &self.active_runs[..n.unwrap_or(0)] {
            while s.load(SeqCst) == id {
                #[cfg(test)]
                notify_drain_busy(id);
                std::hint::spin_loop();
            }
        }
    }

    pub(super) fn end_kill(&self, id: u32, run: RunAt<'_>, v: u64) {
        let s = hot_slot(v).zip(self.slab.hot_get(v)).map(|(s, h)| {
            let (cov, w) = (self.slab.coverage(id), &*h.witness);
            h.s.as_flattened().iter().for_each(|x| x.store(0, Relaxed));
            (0..self.words).for_each(|i| _ = cov.cell(i).map(|c| c.store(0, Relaxed)));
            (w.0.store(GONE, Relaxed), w.1.store(0, Relaxed), s).2
        });
        run.end_update_flags(HOT_MASK + HOT_DIRECT, 0);
        let _ = s.map(|s| self.slab.hot.get().map(|p| p.1.fetch_or(1 << s, Release)));
    }

    /// Under `meta`, applies an optional full-run flip and drains on witness handoff or switch.
    pub(super) fn apply_hot(&self, id: u32, cov: Coverage<'_>, op: Option<(u32, bool)>, f: bool) {
        let (run, v) = (self.slab.run(id), self.slab.run(id).version.load(Relaxed));
        let Some(h) = self.slab.hot_get(v) else {
            return op.map_or((), |(w, j)| (if j { set } else { clear })(cov, w));
        };
        let (wit, sw) = (h.witness.0.load(Relaxed), v & 1 == 0 && (f || h.hinted()));
        let (ho, sw) = (op == Some((wit, false)), sw && v & HOT_DIRECT != 0);
        sw.then(|| (run.begin_update(), self.drain_hot(id, v)));
        ho.then(|| (h.witness.0.store(GONE, SeqCst), self.drain_hot(id, v)));
        let _ = op.inspect(|&(w, j)| self.flip_hot(h, cov, w, j, v));
        (ho || wit == GONE).then(|| h.witness.0.store(h.any_holder(), Release));
        sw.then(|| (self.copy_hot(h, cov), run.end_update_flags(HOT_DIRECT, 0)));
    }

    pub(super) fn try_hot_flip(&self, w: u32, id: u32, r: (u64, u64), n: usize, j: bool) -> bool {
        let ok = |h: &&HotCoverage| r.0 & HOT_DIRECT == 0 || !h.hinted();
        self.slab.hot_get(r.0).filter(ok).is_some_and(|h| {
            let (run, wr, cov) = self.slab.run_writer_and_coverage(id);
            self.active_runs[w as usize].store(id, SeqCst);
            let ok = (run.version.load(SeqCst), self.slab.wraps.load(Relaxed)) == r
                && (run.len.load(Relaxed) as usize, run.partials.load(Relaxed)) == (n, NONE)
                && (j || (wr.forwards.load(Relaxed) == NONE && h.has(w)))
                && matches!(h.witness.0.load(SeqCst), t if t != GONE && (j || t != w));
            ok.then(|| self.flip_hot(h, cov, w, j, r.0));
            self.active_runs[w as usize].store(GONE, Release);
            Option::is_some(&ok.then(|| (if j { Self::credit } else { Self::debit })(self, w, n)))
        })
    }

    pub(super) fn try_leave_hot(&self, w: u32, id: u32, gen: Option<u32>, off: &mut [u32]) -> bool {
        let (x, r) = self.slab.run(id).snapshot_full(self.slab.writer(id));
        ((x.forwards, x.partials) == (NONE, NONE) && gen.is_none_or(|g| g == (r.0 >> 32) as u32))
            && (covers_whole_run(off, x.len) && self.try_hot_flip(w, id, r, x.len as usize, false))
    }

    pub(super) fn leaf(&self, id: u32, c: Coverage<'_>, w: u32, o: usize) -> Option<u64> {
        let ((r, wr), nw) = (self.slab.run_and_writer(id), self.coverage_words());
        let leaf = o == r.len() && !is_root(id) && r.children.load(Relaxed) == NONE;
        let v = (leaf && wr.forwards.load(Relaxed) == NONE).then(|| r.version.load(Relaxed))?;
        (v & HOT_MASK != 0 || covered_only_by(c, w, nw)).then_some(v & HOT_MASK)
    }

    pub(super) fn fits_in_place(&self, r: &Run, extra: usize) -> bool {
        let (u, k) = unpack_array(self.arena.array_header(r.block.load(Relaxed)).load(Acquire));
        u == r.base.load(Relaxed) + r.len() as u32 && u as usize + extra <= class_capacity(k)
    }

    /// Links `c` under `meta`; returns `Changed` if stale or `id` became an appendable leaf.
    pub(super) fn claim_locked(&self, w: u32, id: u32, e: u32, o: usize, c: u32, h: u64) -> Claim {
        let ((r, wr, cov), k) = (self.slab.run_writer_and_coverage(id), self.slab.run(c));
        let (m, n, v) = (wr.meta.lock(), r.len(), r.version.load(Relaxed));
        let ok = !m.dead && (v >> 32) as u32 == e && o <= n && (o == n || self.hash_at(r, o) != h);
        let lf = ok.then(|| self.leaf(id, cov, w, o)).flatten();
        let f = |x: Option<(u32, u32)>| x.map_or(Claim::Inserted, |(o, g)| Claim::Exists(o, g));
        let fl = lf.map_or(Claim::Full, |_| Claim::Changed);
        let q = ok && !(lf == Some(0) && self.fits_in_place(&r, k.len()));
        let g = |()| self.link_child(id, r, wr, o, h, c).map_or(fl, f);
        q.then(|| k.start.store((r.start() + o) as u32, Relaxed))
            .map_or(Claim::Changed, g)
    }

    /// Under `meta`, appends onto a promoted leaf in place after child allocation hits `AtCap`.
    pub(super) fn hot_grow(&self, w: u32, id: u32, b: &[StoredBlock]) -> bool {
        let ((r, wr, c), t) = (self.slab.run_writer_and_coverage(id), (w & 63) as usize);
        Option::and_then(self.leaf(id, c, w, r.len()), |v| self.slab.hot_get(v)).is_some_and(|h| {
            let _ = (r.begin_update(), self.drain_hot(id, HOT_MASK));
            let f = |i: usize| h.s[i >> 5][i & 31].load(Acquire) == u64::from(i == t) << (w >> 6);
            let ok = (0..64).all(f) && self.fits_in_place(&r, b.len());
            let _ = (ok.then(|| self.append(&r, wr, b)), r.end_update());
            Option::is_some(&ok.then(|| (self.credit(w, b.len()), self.distinct_add(w, b.len()))))
        })
    }
}

pub(super) fn covers_whole_run(off: &mut [u32], len: u32) -> bool {
    let f = |k, &o: &u32| (o <= k).then_some(k + u32::from(o == k));
    let ok = |a: &mut [u32]| (a.sort_unstable(), a.iter().try_fold(0, f) == Some(len)).1;
    (0..len).eq(off.iter().copied()) || (off.len() >= len as usize && ok(off))
}

#[cfg(test)]
thread_local! {
    static DRAIN_BUSY: std::cell::RefCell<Option<(u32, Arc<AtomicUsize>)>> =
        const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
fn notify_drain_busy(id: u32) {
    DRAIN_BUSY.with(|slot| {
        let slot = slot.borrow();
        if let Some((_, hits)) = slot
            .as_ref()
            .filter(|(target, hits)| *target == id && hits.load(Relaxed) < 2)
        {
            hits.fetch_add(1, Release);
        }
    });
}

#[cfg(test)]
pub(super) fn with_drain_busy_hook<T>(id: u32, hits: Arc<AtomicUsize>, f: impl FnOnce() -> T) -> T {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            DRAIN_BUSY.with(|slot| *slot.borrow_mut() = None);
        }
    }
    DRAIN_BUSY.with(|slot| *slot.borrow_mut() = Some((id, hits)));
    let _reset = Reset;
    f()
}
