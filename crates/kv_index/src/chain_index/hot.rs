//! Adaptive hot-run coverage: 64 cache-line-padded stripes (`HOT_DIRECT`) switching on
//! the writer side to flat-combined contiguous coverage words once a reader visits.
//! - Witness: outside a handoff, `witness.0 == GONE` iff all stripes are 0; a departing
//!   witness stores `witness.0 = GONE` (`SeqCst`) and drains without stepping `version`.
//! - Dekker: `try_hot_flip` stores `active_runs[w]` then loads `version` and `witness.0`,
//!   paired with `drain_hot` in splits, kills, the combined-mode switch, and witness handoffs.

use std::{hint::spin_loop, sync::atomic::Ordering::*};

use super::*;

pub(super) const HOT_DIRECT: u64 = 0x0100_0000;
pub(super) const HOT_MASK: u64 = 0x7F << 25;
pub(super) const SEQ_MASK: u64 = 0x00FF_FFFF;
pub(super) const PROMOTE_MISSES: u64 = 4;

pub(super) const fn hot_slot(v: u64) -> Option<usize> {
    (((v & HOT_MASK) >> 25) as usize).checked_sub(1)
}

pub(super) struct HotCoverage {
    // 0..64: per-stripe coverage bitmasks; 64..68: combiner [started, want, done, lock].
    stripes: [CachePadded<AtomicU64>; 68],
    // (anchor witness worker id, owner tag (gen << 32 | id) + bit 31 requesting combined mode).
    pub(super) witness: CachePadded<(AtomicU32, AtomicU64)>,
}

impl HotCoverage {
    pub(super) fn has(&self, w: u32) -> bool {
        self.stripes[(w & 63) as usize].load(Relaxed) & (1u64 << (w >> 6)) != 0
    }

    pub(super) fn hinted(&self) -> bool {
        self.witness.1.load(Relaxed) & (1 << 31) != 0
    }

    fn any_holder(&self) -> u32 {
        let f = |s: usize| Some(self.stripes[s].load(Relaxed)).filter(|&b| b != 0);
        let at = |s| f(s).map(|b| b.trailing_zeros() * 64 + s as u32);
        (0..64).find_map(at).unwrap_or(GONE)
    }

    pub(super) fn read_words(&self, dst: &mut [u64], n: usize) {
        for (s, st) in self.stripes[..n.min(64)].iter().enumerate() {
            let mut b = st.load(Relaxed) & ((1u64 << dst.len()) - 1);
            while b != 0 {
                dst[b.trailing_zeros() as usize] |= 1u64 << s;
                b &= b - 1;
            }
        }
    }
}

pub(super) struct HotPool(pub(super) [OnceLock<Box<HotCoverage>>; 64], AtomicU64);

impl ChainIndex {
    pub(super) fn copy_hot(&self, h: &HotCoverage, to: Coverage<'_>) {
        let (mut vals, words) = ([0u64; MAX_WORDS], self.coverage_words());
        h.read_words(&mut vals[..words], self.interned.load(Acquire));
        fence(Acquire);
        for (i, &v) in vals[..words].iter().enumerate() {
            let cell = (v != 0).then(|| to.cell_or_make(i)).or_else(|| to.cell(i));
            let _ = cell.map(|c| (c.load(Relaxed) != v).then(|| c.store(v, Release)));
        }
    }

    /// Updates the worker's stripe bit and, in combined mode, flat-combines into `cov`.
    fn flip_hot(&self, h: &HotCoverage, cov: Coverage<'_>, w: u32, j: bool, v: u64) {
        let (s, b) = (&h.stripes[(w & 63) as usize], 1u64 << (w >> 6));
        Option::unwrap_or_else(j.then(|| s.fetch_or(b, SeqCst)), || s.fetch_and(!b, SeqCst));
        if v & HOT_DIRECT == 0 {
            let (s, target) = (&h.stripes[64..], h.stripes[64].load(SeqCst) + 1);
            s[1].fetch_max(target, SeqCst);
            while s[2].load(Acquire) < target {
                if s[3].load(Relaxed) == 0 && s[3].swap(1, Acquire) == 0 {
                    for _ in (0..8).take_while(|_| s[1].load(SeqCst) != s[0].load(Relaxed)) {
                        let cur = s[0].fetch_add(1, Release) + 1;
                        fence(SeqCst);
                        self.copy_hot(h, cov);
                        s[2].store(cur, Release);
                    }
                    s[3].store(0, SeqCst);
                }
                spin_loop();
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

    #[cold]
    pub(super) fn lock_slow(&self, id: u32, exp: u32) -> parking_lot::MutexGuard<'_, RunMeta> {
        let (run, w, cov) = self.slab.run_writer_and_coverage(id);
        let (meta, v) = (w.meta.lock(), run.version.load(Relaxed));
        if !meta.dead && !is_root(id) && v & HOT_MASK == 0 && (v >> 32) as u32 == exp {
            let m = &self.hot_misses[id as usize & 63];
            const _: () = assert!(RUN_DIR * RUN_CHUNK <= 1 << 28);
            let (tag, cur) = ((v & !0xFFFF_FFFF) + ((id as u64) << 4), m.load(Relaxed));
            let hits = u64::from(cur & !0xF == tag) * (cur & 0xF) + 1;
            m.store(u64::from(hits < PROMOTE_MISSES) * (tag + hits), Relaxed);
            let mk = || Box::new(HotPool([const { OnceLock::new() }; 64], AtomicU64::new(!0)));
            let take = |m: u64| (m != 0).then(|| m & (m - 1));
            let p = (hits >= PROMOTE_MISSES).then(|| self.slab.hot.get_or_init(mk));
            if let Some((p, Ok(prev))) = p.map(|p| (p, p.1.try_update(AcqRel, Relaxed, take))) {
                let slot = prev.trailing_zeros() as usize;
                let hot = p.0[slot].get_or_init(|| {
                    let stripes = [const { CachePadded::new(AtomicU64::new(0)) }; 68];
                    let witness = Default::default();
                    Box::new(HotCoverage { stripes, witness })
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
                spin_loop();
            }
        }
    }

    pub(super) fn end_kill(&self, id: u32, run: RunAt<'_>, v: u64) {
        let Some((s, h)) = hot_slot(v).zip(self.slab.hot_get(v)) else {
            return run.end_update();
        };
        let (cov, w) = (self.slab.coverage(id), &*h.witness);
        h.stripes[..64].iter().for_each(|x| x.store(0, Relaxed));
        (0..self.words).for_each(|i| _ = cov.cell(i).map(|c| c.store(0, Relaxed)));
        let _ = (w.0.store(GONE, Relaxed), w.1.store(0, Relaxed));
        run.end_update_flags(HOT_MASK + HOT_DIRECT, 0);
        Option::map(self.slab.hot.get(), |p| p.1.fetch_or(1u64 << s, Release));
    }

    /// Under `meta`, applies an optional full-run flip and drains on witness handoff or switch.
    pub(super) fn apply_hot(&self, id: u32, cov: Coverage<'_>, op: Option<(u32, bool)>, f: bool) {
        let (run, v) = (self.slab.run(id), self.slab.run(id).version.load(Relaxed));
        if let Some(h) = self.slab.hot_get(v) {
            let (wit, sw) = (h.witness.0.load(Relaxed), v & 1 == 0 && (f || h.hinted()));
            let (ho, sw) = (op == Some((wit, false)), sw && v & HOT_DIRECT != 0);
            sw.then(|| run.begin_update());
            ho.then(|| h.witness.0.store(GONE, SeqCst));
            (ho || sw).then(|| self.drain_hot(id, v));
            let _ = op.inspect(|&(w, j)| self.flip_hot(h, cov, w, j, v));
            (ho || wit == GONE).then(|| h.witness.0.store(h.any_holder(), Release));
            sw.then(|| (self.copy_hot(h, cov), run.end_update_flags(HOT_DIRECT, 0)));
        } else if let Some((w, j)) = op {
            (if j { set } else { clear })(cov, w);
        }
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
            ok.then(|| (if j { Self::credit } else { Self::debit })(self, w, n));
            ok
        })
    }

    pub(super) fn try_leave_hot(&self, w: u32, id: u32, gen: Option<u32>, off: &mut [u32]) -> bool {
        let (win, rev) = self.slab.run(id).snapshot_full(self.slab.writer(id));
        ((win.forwards, win.partials) == (NONE, NONE) && covers_whole_run(off, win.len))
            && gen.is_none_or(|g| g == (rev.0 >> 32) as u32)
            && self.try_hot_flip(w, id, rev, win.len as usize, false)
    }

    pub(super) fn claim_locked(&self, w: u32, id: u32, e: u32, o: usize, c: u32, h: u64) -> Claim {
        let ((r, wr, cov), ch) = (self.slab.run_writer_and_coverage(id), self.slab.run(c));
        let (m, n, v) = (wr.meta.lock(), r.len(), r.version.load(Relaxed));
        let ok = !m.dead && (v >> 32) as u32 == e && o <= n && (o == n || self.hash_at(r, o) != h);
        let leaf = ok && o == n && !is_root(id) && v & HOT_MASK == 0;
        let own = leaf && (r.children.load(Relaxed), wr.forwards.load(Relaxed)) == (NONE, NONE);
        let fits = || {
            let (u, k) = unpack_array(self.arena.array_header(r.block.load(Relaxed)).load(Acquire));
            u == r.base.load(Relaxed) + n as u32 && u as usize + ch.len() <= class_capacity(k)
        };
        if !ok || (own && covered_only_by(cov, w, self.coverage_words()) && fits()) {
            return Claim::Changed;
        }
        ch.start.store((r.start() + o) as u32, Relaxed);
        let f = |x: Option<(u32, u32)>| x.map_or(Claim::Inserted, |(o, g)| Claim::Exists(o, g));
        Result::map_or(self.link_child(id, r, wr, o, h, c), Claim::Full, f)
    }
}

pub(super) fn covers_whole_run(off: &mut [u32], len: u32) -> bool {
    if (0..len).eq(off.iter().copied()) || off.len() < len as usize {
        return off.len() == len as usize;
    }
    off.sort_unstable();
    let f = |k, &o| (o <= k).then_some(k + u32::from(o == k));
    off.iter().try_fold(0u32, f) == Some(len)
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
