//! Adaptive hot-run coverage: 64 cache-line-padded stripes (`HOT_DIRECT`) switching on
//! the writer side to flat-combined contiguous coverage words once a reader visits.
//! - Witness: outside a handoff, `witness.0 == GONE` iff all stripes are 0; a departing
//!   witness stores `witness.0 = GONE` (`SeqCst`) and drains without stepping `version`.
//! - Dekker: `try_hot_flip` stores `active_runs[w]` then loads `version` and `witness.0`,
//!   paired with `drain_hot` in splits, kills, mode switches, witness handoffs, and leaf growth.

use super::{Claim::*, Ordering::*, *};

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
        let f = |i: usize| self.s.as_flattened()[i].load(Relaxed).trailing_zeros() * 64 + i as u32;
        (0..64).map(f).find(|&w| w < 4096).unwrap_or(GONE)
    }

    pub(super) fn only(&self, w: u32) -> bool {
        let (t, s) = ((w & 63) as usize, w >> 6);
        (0..64).all(|i| self.s.as_flattened()[i].load(Acquire) == u64::from(i == t) << s)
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

pub(super) fn hot_bytes(p: &HotPool) -> usize {
    size_of::<HotPool>() + p.0.iter().filter_map(OnceLock::get).count() * size_of::<HotCoverage>()
}

impl ChainIndex {
    pub(super) fn copy_hot(&self, h: &HotCoverage, to: Coverage<'_>) {
        // Derive both bounds from one `SeqCst` load after the round fence so a pass ordered
        // after a newly interned worker's stripe never masks its word behind a stale `live_words`.
        let (mut v, k) = ([0u64; MAX_WORDS], self.interned.load(SeqCst));
        let _ = (h.read_words(&mut v[..k.div_ceil(64)], k), fence(Acquire));
        let cell = |i, w| (w != 0).then(|| to.cell_or_make(i)).or_else(|| to.cell(i));
        let put = |i, w| cell(i, w).map(|c| (c.load(Relaxed) != w).then(|| c.store(w, Release)));
        (0..k.div_ceil(64)).for_each(|i| _ = put(i, v[i]));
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

    #[inline]
    pub(super) fn has_cov(&self, c: Coverage<'_>, w: u32) -> bool {
        Option::map_or_else(self.slab.hot_at(c), || has(c, w), |h| h.has(w))
    }

    /// Callers hold `meta`: a witness handoff in flight reads as empty.
    pub(super) fn is_empty_cov(&self, c: Coverage<'_>) -> bool {
        let h = Option::map(self.slab.hot_at(c), |h| h.witness.0.load(Acquire) == GONE);
        h.unwrap_or_else(|| coverage_is_empty(c, self.coverage_words()))
    }

    #[cold]
    pub(super) fn lock_slow(&self, id: u32, exp: u32) -> parking_lot::MutexGuard<'_, RunMeta> {
        let (run, w, c) = self.slab.run_writer_and_coverage(id);
        #[cfg(test)]
        notify_lock_slow(id);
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
                let (slot, o) = (prev.trailing_zeros() as usize, (v >> 32 << 32) + id as u64);
                let (h, ()) = (p.0[slot].get_or_init(Default::default), run.begin_update());
                for (i, s) in (0..self.coverage_words()).map(|i| (i, h.s.as_flattened())) {
                    let (b, m) = (c.cell(i).map_or(0, |x| x.swap(0, Relaxed)), 1 << i);
                    (0..64).for_each(|j| _ = (b >> j & 1 != 0).then(|| s[j].fetch_or(m, Relaxed)));
                }
                h.witness.1.store(o, Relaxed);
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
            let (cov, w, ()) = (self.slab.coverage(id), &*h.witness, self.drain_hot(id, v));
            h.s.as_flattened().iter().for_each(|x| x.store(0, Relaxed));
            (0..self.words).for_each(|i| _ = cov.cell(i).map(|c| c.store(0, Relaxed)));
            (w.0.store(GONE, Relaxed), w.1.store(0, Relaxed), s).2
        });
        run.end_update_flags(HOT_MASK + HOT_DIRECT, 0);
        let _ = s.map(|s| self.slab.hot.get().map(|p| p.1.fetch_or(1 << s, Release)));
    }

    /// Under `meta`, applies an optional full-run flip and drains on witness handoff or switch.
    #[inline]
    pub(super) fn apply_hot(&self, id: u32, cov: Coverage<'_>, op: Option<(u32, bool)>, f: bool) {
        let c = || op.map_or((), |(w, j)| (if j { set } else { clear })(cov, w));
        Option::map_or_else(self.slab.hot_at(cov), c, |h| self.hot_op(id, cov, op, f, h));
    }

    #[cold]
    fn hot_op(&self, i: u32, c: Coverage<'_>, op: Option<(u32, bool)>, f: bool, h: &HotCoverage) {
        let (run, v) = (self.slab.run(i), self.slab.run(i).version.load(Relaxed));
        let (wit, sw) = (h.witness.0.load(Relaxed), v & 1 == 0 && (f || h.hinted()));
        let (ho, sw) = (op == Some((wit, false)), sw && v & HOT_DIRECT != 0);
        sw.then(|| (run.begin_update(), self.drain_hot(i, v)));
        ho.then(|| (h.witness.0.store(GONE, SeqCst), self.drain_hot(i, v)));
        let _ = op.inspect(|&(w, j)| self.flip_hot(h, c, w, j, v));
        (ho || wit == GONE).then(|| h.witness.0.store(h.any_holder(), Release));
        sw.then(|| (self.copy_hot(h, c), run.end_update_flags(HOT_DIRECT, 0)));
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

    /// Links `c` under `meta`; returns `Changed` if stale or `id` became an appendable leaf.
    pub(super) fn claim_locked(&self, w: u32, i: u32, e: u32, o: usize, c: u32, h: u64) -> Claim {
        let ((r, u, cov), k) = (self.slab.run_writer_and_coverage(i), self.slab.run(c));
        let (m, n, v) = (u.meta.lock(), r.len(), r.version.load(Relaxed));
        let ok = !m.dead && (v >> 32) as u32 == e && o <= n && (o == n || self.hash_at(r, o) != h);
        let z = (o, r.children.load(Relaxed), u.forwards.load(Relaxed)) == (n, 0, 0) && !is_root(i);
        let only = || covered_only_by(cov, w, self.coverage_words());
        let d = z && self.slab.hot_get(v).map_or_else(only, |hc| hc.only(w));
        let (b, base) = (r.block.load(Relaxed), r.base.load(Relaxed) + n as u32);
        let fit = |(x, a)| x == base && x as usize + k.len() <= class_capacity(a);
        let q = ok && !(d && fit(unpack_array(self.arena.array_header(b).load(Acquire))));
        let f = |x: Option<(u32, u32)>| x.map_or(Inserted, |(a, b)| Exists(a, b));
        let s = q.then(|| k.start.store((r.start() + o) as u32, Relaxed));
        let l = if d { Changed } else { Full };
        s.map_or(Changed, |()| self.link_child(i, r, u, o, h, c).map_or(l, f))
    }

    /// Appends `b` if `w` solely holds `s.run`, gating fast flips first on hot runs.
    pub(super) fn grow(&self, s: RunState<'_>, w: u32, b: &[StoredBlock]) -> Result<bool, AtCap> {
        let (r, h, v) = (s.run, self.slab.hot_at(s.coverage), &s.run.0.version);
        let cold = || covered_only_by(s.coverage, w, self.coverage_words());
        let step = |h: &HotCoverage| (r.begin_update(), self.drain_hot(r.2, HOT_MASK), h.only(w)).2;
        let ok = Option::map_or_else(h, cold, |h| h.only(w) && step(h));
        let o = Option::unwrap_or(ok.then(|| self.append(r.2, b, h).map(|()| true)), Ok(false));
        ((v.load(Relaxed) & 1 != 0).then(|| r.end_update()), o).1
    }
}

pub(super) fn covers_whole_run(off: &mut [u32], len: u32) -> bool {
    let f = |k, &o: &u32| (o <= k).then_some(k + u32::from(o == k));
    let ok = |a: &mut [u32]| (a.sort_unstable(), a.iter().try_fold(0, f) == Some(len)).1;
    (0..len).eq(off.iter().copied()) || (off.len() >= len as usize && ok(off))
}

#[cfg(test)]
const _: () = assert!(RUN_DIR * RUN_CHUNK <= 1 << 28);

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
pub(super) fn test_set_stripe(h: &HotCoverage, w: u32, on: bool) {
    let (s, b) = (&h.s.as_flattened()[(w & 63) as usize], 1u64 << (w >> 6));
    if on {
        s.fetch_or(b, SeqCst);
    } else {
        s.fetch_and(!b, SeqCst);
    }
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

#[cfg(test)]
use std::sync::atomic::AtomicBool;

#[cfg(test)]
thread_local! {
    static LOCK_SLOW_AT_META: std::cell::RefCell<Option<(u32, Arc<AtomicBool>)>> =
        const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
fn notify_lock_slow(id: u32) {
    LOCK_SLOW_AT_META.with(|slot| {
        if let Some((_, ready)) = slot.borrow().as_ref().filter(|(target, _)| *target == id) {
            ready.store(true, Release);
        }
    });
}

#[cfg(test)]
pub(super) fn with_lock_slow_hook<T>(id: u32, ready: Arc<AtomicBool>, f: impl FnOnce() -> T) -> T {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            LOCK_SLOW_AT_META.with(|slot| *slot.borrow_mut() = None);
        }
    }
    LOCK_SLOW_AT_META.with(|slot| *slot.borrow_mut() = Some((id, ready)));
    let _reset = Reset;
    f()
}

#[cfg(test)]
pub(super) type SplitHook = Box<dyn FnOnce() + Send>;

#[cfg(test)]
thread_local! {
    static SPLIT_PAUSE: std::cell::RefCell<Option<(u32, SplitHook)>> =
        const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
pub(super) fn wait_split_pause(id: u32) {
    let cb = SPLIT_PAUSE.with(|slot| {
        slot.borrow_mut()
            .take_if(|(target, _)| *target == id)
            .map(|(_, cb)| cb)
    });
    if let Some(cb) = cb {
        cb();
    }
}

#[cfg(test)]
pub(super) fn with_split_pause_hook<T>(id: u32, cb: SplitHook, f: impl FnOnce() -> T) -> T {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            SPLIT_PAUSE.with(|slot| *slot.borrow_mut() = None);
        }
    }
    SPLIT_PAUSE.with(|slot| *slot.borrow_mut() = Some((id, cb)));
    let _reset = Reset;
    f()
}
