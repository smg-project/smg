//! Dense recycled-slot member list and lock-free paged dirty bitmask for sized queue admissions.

use std::sync::{
    atomic::{AtomicBool, AtomicU64, Ordering::SeqCst},
    Arc, Weak,
};

use arc_swap::ArcSwapOption;
use parking_lot::{Mutex, MutexGuard};

use super::{
    fits, has_room, live_count, put_out::RULES, reaches, Hold, LoadLimitRule, LoadLimits, Part,
    Since, WorkerLoad, BEFORE_COUNT, SLACK,
};

pub(super) const NO_SLOT: u32 = u32::MAX;
const PAGE_SLOTS: usize = 4096;
const INF: f64 = f64::INFINITY;
type Query = (usize, usize, Part, bool);
type Pair = (f64, f64);
type Leaf = ((Pair, f64), f64, f64);
type Snap = (u64, [Leaf; RULES]);
type Read<'a> = (&'a WorkerLoad, u32, &'a Weak<Since>, bool);
type Guard<'a> = MutexGuard<'a, Inner>;
type Slot = (u32, u32, Weak<Since>, Option<Snap>);

#[derive(Debug)]
struct DirtyPage {
    summary: AtomicU64,
    words: [AtomicU64; 64],
}

impl DirtyPage {
    fn new() -> Self {
        Self {
            summary: AtomicU64::new(0),
            words: std::array::from_fn(|_| AtomicU64::new(0)),
        }
    }
    #[inline(always)]
    fn mark(&self, offset: usize) {
        let (word, bit, word_bit) = (offset >> 6, 1_u64 << (offset & 63), 1_u64 << (offset >> 6));
        // Publish word bit before summary; drain swaps summary before words.
        if self.words[word].load(SeqCst) & bit == 0 {
            self.words[word].fetch_or(bit, SeqCst);
        }
        if self.summary.load(SeqCst) & word_bit == 0 {
            self.summary.fetch_or(word_bit, SeqCst);
        }
    }
    fn clear(&self, offset: usize) {
        self.words[offset >> 6].fetch_and(!(1_u64 << (offset & 63)), SeqCst);
    }
    fn drain(&self, base: usize, visit: &mut impl FnMut(usize)) {
        if self.summary.load(SeqCst) != 0 {
            let mut summary = self.summary.swap(0, SeqCst);
            while summary != 0 {
                let word = summary.trailing_zeros() as usize;
                summary &= summary - 1;
                let mut bits = self.words[word].swap(0, SeqCst);
                while bits != 0 {
                    visit(base + (word << 6) + bits.trailing_zeros() as usize);
                    bits &= bits - 1;
                }
            }
        }
    }
}

#[derive(Debug)]
struct Overflow {
    root: Arc<DirtyPage>,
    groups: Box<[Arc<DirtyPage>]>,
    pages: Box<[Arc<DirtyPage>]>,
}

#[derive(Debug)]
struct Dirty {
    inline: DirtyPage,
    overflowed: AtomicBool,
    overflow: ArcSwapOption<Overflow>,
}

impl Dirty {
    fn new() -> Self {
        Self {
            inline: DirtyPage::new(),
            overflowed: AtomicBool::new(false),
            overflow: ArcSwapOption::empty(),
        }
    }
    fn ensure_slot(&self, slot: u32) {
        let idx = slot as usize;
        if idx < PAGE_SLOTS || slot == NO_SLOT {
            return;
        }
        let need_pages = idx / PAGE_SLOTS;
        let cur = self.overflow.load();
        if cur.as_deref().is_some_and(|o| o.pages.len() >= need_pages) {
            return;
        }
        let need_groups = need_pages.div_ceil(PAGE_SLOTS);
        let root = cur
            .as_deref()
            .map_or_else(|| Arc::new(DirtyPage::new()), |o| Arc::clone(&o.root));
        let mut groups = Vec::with_capacity(need_groups);
        let mut pages = Vec::with_capacity(need_pages);
        if let Some(existing) = cur.as_deref() {
            groups.extend(existing.groups.iter().cloned());
            pages.extend(existing.pages.iter().cloned());
        }
        groups.resize_with(need_groups, || Arc::new(DirtyPage::new()));
        pages.resize_with(need_pages, || Arc::new(DirtyPage::new()));
        self.overflow.store(Some(Arc::new(Overflow {
            root,
            groups: groups.into_boxed_slice(),
            pages: pages.into_boxed_slice(),
        })));
    }
    #[inline(always)]
    fn mark(&self, slot: u32) {
        let idx = slot as usize;
        if idx < PAGE_SLOTS {
            self.inline.mark(idx);
        } else {
            self.mark_overflow(slot);
        }
    }
    #[cold]
    fn mark_overflow(&self, slot: u32) {
        if slot == NO_SLOT {
            return;
        }
        let idx = slot as usize;
        let page_idx = (idx / PAGE_SLOTS) - 1;
        let group_idx = page_idx / PAGE_SLOTS;
        let overflow = self.overflow.load();
        let page = overflow
            .as_deref()
            .and_then(|o| Some((o, o.pages.get(page_idx)?, o.groups.get(group_idx)?)));
        debug_assert!(
            page.is_some(),
            "slot {slot} has no dirty page; register must allocate it"
        );
        if let Some((o, page, group)) = page {
            // Publish page -> group -> root -> overflowed; drain swaps in reverse order.
            page.mark(idx % PAGE_SLOTS);
            group.mark(page_idx % PAGE_SLOTS);
            o.root.mark(group_idx);
            if !self.overflowed.load(SeqCst) {
                self.overflowed.store(true, SeqCst);
            }
        }
    }
    fn clear(&self, slot: u32) {
        let idx = slot as usize;
        if idx < PAGE_SLOTS {
            self.inline.clear(idx);
        } else if slot != NO_SLOT {
            let page_idx = (idx / PAGE_SLOTS) - 1;
            let overflow = self.overflow.load();
            if let Some(page) = overflow.as_deref().and_then(|o| o.pages.get(page_idx)) {
                page.clear(idx % PAGE_SLOTS);
            }
        }
    }
    fn drain(&self, mut visit: impl FnMut(usize)) {
        self.inline.drain(0, &mut visit);
        if self.overflowed.load(SeqCst) && self.overflowed.swap(false, SeqCst) {
            let overflow = self.overflow.load();
            if let Some(o) = overflow.as_deref() {
                o.root.drain(0, &mut |group_idx| {
                    if let Some(group) = o.groups.get(group_idx) {
                        group.drain(group_idx * PAGE_SLOTS, &mut |page_idx| {
                            if let Some(page) = o.pages.get(page_idx) {
                                page.drain((page_idx + 1) * PAGE_SLOTS, &mut visit);
                            }
                        });
                    }
                });
            }
        }
    }
}

#[derive(Debug, Default)]
struct Inner {
    members: Vec<Option<(Arc<WorkerLoad>, bool)>>,
    free: Vec<u32>,
    seq: Vec<Slot>,
    trees: Box<[SegTree]>,
    pending: Vec<usize>,
    busy: Vec<(usize, u32)>,
}

/// Dense recycled-slot member list with a lock-free paged dirty bitmask.
#[derive(Debug)]
pub(super) struct Sizing {
    rule_at: Box<[usize]>,
    reads_if: bool,
    dirty: Dirty,
    inner: Mutex<Inner>,
}

pub(super) fn publish_share(lim: &LoadLimits, among: u64) {
    let mut ps = Vec::new();
    for p in &lim.pools {
        if let Some(s) = p.sizing.as_deref() {
            s.drain_dirty(lim, &mut s.inner.lock());
            ps.push(s);
        }
    }
    let mut gs: Vec<_> = ps.iter().map(|s| s.inner.lock()).collect();
    lim.share.store(among, SeqCst);
    if among != Hold::FOLLOWS.to_bits() {
        lim.latch.fetch_and(!BEFORE_COUNT, SeqCst);
    }
    for (s, g) in ps.iter().zip(&mut gs) {
        let m = &mut **g;
        for i in 0..m.members.len() {
            if let Some((w, _)) = &m.members[i] {
                if let Some(snap) = &m.seq[i].3 {
                    s.put(lim, &mut m.trees, w, i, snap);
                }
                m.seq[i].0 = m.seq[i].0.wrapping_add(1);
            }
        }
    }
}

impl Sizing {
    pub(super) fn of(hold: &Hold, p: usize, rs: &[LoadLimitRule]) -> Box<Self> {
        let on = |&i: &usize| rs[i].pool == p && (rs[i].reads_sends() || rs[i].reads_request());
        let rule_at: Box<[usize]> = (0..rs.len().min(RULES)).filter(on).collect();
        let reads_if = rule_at.iter().any(|&i| rs[i].terms.in_flight != 0.0);
        let (mut inner, n) = (Inner::default(), hold.entries.levels() * rule_at.len());
        inner.trees = vec![SegTree::default(); n].into();
        Box::new(Self {
            rule_at,
            reads_if,
            dirty: Dirty::new(),
            inner: Mutex::new(inner),
        })
    }
    pub(super) fn register(&self, load: &Arc<WorkerLoad>, unobservable: bool) -> u32 {
        let mut g = self.inner.lock();
        let entry = Some((Arc::clone(load), unobservable));
        if let Some(slot) = g.free.pop() {
            g.members[slot as usize] = entry;
            return slot;
        }
        let slot = u32::try_from(g.members.len()).unwrap_or(NO_SLOT);
        if slot != NO_SLOT {
            self.dirty.ensure_slot(slot);
            g.members.push(entry);
            g.seq.push((0, 0, Weak::new(), None));
        }
        slot
    }
    pub(super) fn attach(&self, slot: u32, s: &Arc<Since>) {
        if let Some(e) = self.inner.lock().seq.get_mut(slot as usize) {
            e.2 = Arc::downgrade(s);
        }
    }
    pub(super) fn unregister(&self, slot: u32, load: &Arc<WorkerLoad>) {
        let (mut g, idx) = (self.inner.lock(), slot as usize);
        let eq = |(cur, _): &(Arc<WorkerLoad>, bool)| Arc::ptr_eq(cur, load);
        if g.members.get(idx).and_then(Option::as_ref).is_some_and(eq) {
            g.members[idx] = None;
            g.seq[idx] = (g.seq[idx].0.wrapping_add(1), 0, Weak::new(), None);
            g.trees.iter_mut().for_each(|t| t.set(idx, Node::EMPTY));
            self.dirty.clear(slot);
            g.free.push(slot);
        }
    }
    /// Callers must mark after writing load or mark state so [`Self::drain_dirty`] observes it.
    #[inline(always)]
    pub(super) fn mark_dirty(&self, slot: u32) {
        self.dirty.mark(slot);
    }
    pub(super) fn refresh_slot(&self, lim: &LoadLimits, slot: u32) -> bool {
        if slot != NO_SLOT {
            let mut g = self.inner.lock();
            self.dirty.clear(slot);
            return self.refresh(lim, &mut g, slot as usize);
        }
        false
    }
    fn drain_dirty(&self, lim: &LoadLimits, g: &mut Guard<'_>) {
        self.dirty.drain(|s| g.pending.push(s));
        while let Some(s) = g.pending.pop() {
            let _ = self.refresh(lim, g, s);
        }
        for (s, gen) in g.busy.clone() {
            if g.seq.get(s).is_some_and(|e| e.0 == gen) {
                let _ = self.refresh(lim, g, s);
            }
        }
    }
    fn read(&self, l: &LoadLimits, (w, t, sw, u): Read<'_>) -> [Leaf; RULES] {
        let (mut vals, (id, first, ranks)) = ([(((0.0, 0.0), 0.0), 0.0, 0.0); RULES], w.worker);
        for (i, &at) in self.rule_at.iter().enumerate() {
            let ((r, st), (h, c)) = ((&l.rules[at], &w.stated[at]), w.stated[at].read());
            vals[i].1 = c;
            if !r.reads_sends() {
                continue;
            }
            if l.takes_ends && (h.1 != 0.0 || w.sent.read() != (0, 0, 0)) {
                let cs = [&r.sent, &r.left, &r.untold];
                for cc in cs.into_iter().flatten().filter(|c| c.takes_ends()) {
                    let tally = cc.credits().tally.load();
                    for row in
                        (first..first.saturating_add(ranks)).filter_map(|k| tally.get(&(id, k)))
                    {
                        row.watch(sw);
                    }
                }
            }
            let (held, [r0, t0, l0]) = match r.live_units(w, t, h.1) {
                Some(v) => ((st.reported(), 0.0), v),
                None => {
                    let (a, b, d) = w.on.read();
                    (h, [a as f64, b as f64, d as f64])
                }
            };
            let (wi, mut inf) = (r.terms.in_flight, 0.0);
            if wi != 0.0 {
                inf = live_count(w.in_flight());
            }
            let add = r.weighed_units([r0, t0, l0, inf]);
            let mut fit = add;
            if u && wi > 0.0 && add.is_finite() {
                fit -= (inf - w.unsent_in_flight.load(SeqCst).max(0) as f64).max(0.0) * wi;
            }
            vals[i] = ((held, add), c, fit);
        }
        vals
    }
    fn put(&self, l: &LoadLimits, ts: &mut [SegTree], w: &WorkerLoad, s: usize, (ov, v): &Snap) {
        let n = self.rule_at.len();
        for lv in 0..l.hold.entries.levels() {
            let ok = has_room(ov & l.queue_rules, lv);
            for (i, &at) in self.rule_at.iter().enumerate() {
                let leaf = ok.then(|| Node::leaf(l, w, (at, lv, s), v[i]));
                ts[lv * n + i].set(s, leaf.unwrap_or(Node::EMPTY));
            }
        }
    }
    fn panics(w: &WorkerLoad, s: &Weak<Since>, was: bool) -> (bool, bool) {
        let p = !was && w.load_panicked.load(SeqCst);
        (p, p && s.upgrade().is_some_and(|s| s.rejudged()))
    }
    fn refresh(&self, lim: &LoadLimits, g: &mut Guard<'_>, slot: usize) -> bool {
        let (levels, mut cl) = (lim.hold.entries.levels(), false);
        loop {
            let m = &mut **g;
            let cur = m.members.get(slot).and_then(Option::as_ref);
            let Some((w, unobs)) = cur else { return cl };
            let (turn, over) = (w.restating.load(SeqCst), w.over.load(SeqCst));
            if turn & 1 != 0 || !(0..levels).any(|lv| has_room(over & lim.queue_rules, lv)) {
                if turn & 1 != 0 && !w.leave_to_restate(turn) {
                    continue;
                }
                m.trees.iter_mut().for_each(|t| t.set(slot, Node::EMPTY));
                m.seq[slot].3 = None;
                if turn & 1 != 0 {
                    self.dirty.mark(u32::try_from(slot).unwrap_or(NO_SLOT));
                    return cl;
                } else if w.restating.load(SeqCst) == turn && w.over.load(SeqCst) == over {
                    (m.seq[slot].0, m.seq[slot].1) = (m.seq[slot].0.wrapping_add(1), turn);
                    return cl;
                }
                continue;
            }
            let (gen, sw, unobs) = (m.seq[slot].0, m.seq[slot].2.clone(), *unobs);
            let (vals, p) = if self.reads_if {
                let (l, was) = (Arc::clone(w), w.load_panicked.load(SeqCst));
                m.busy.push((slot, gen));
                let f = || {
                    (
                        self.read(lim, (&l, turn, &sw, unobs)),
                        Self::panics(&l, &sw, was),
                    )
                };
                let (v, (p, c)) = MutexGuard::unlocked(g, f);
                if let Some(i) = g.busy.iter().rposition(|&x| x == (slot, gen)) {
                    g.busy.swap_remove(i);
                }
                cl |= c;
                (v, p)
            } else {
                (self.read(lim, (w, turn, &sw, unobs)), false)
            };
            let m = &mut **g;
            let Some((w, _)) = m.members[slot].as_ref() else {
                return cl;
            };
            let ok = !p && m.seq[slot].0 == gen && w.restating.load(SeqCst) == turn;
            if !ok || w.over.load(SeqCst) != over {
                continue;
            }
            let snap = (over, vals);
            self.put(lim, &mut m.trees, w, slot, &snap);
            m.seq[slot] = (gen.wrapping_add(1), turn, sw, Some(snap));
            return cl;
        }
    }
    pub(super) fn measure(&self, l: &LoadLimits, at: (usize, usize)) -> Option<(Pair, Pair, f64)> {
        let ti = at.0 * self.rule_at.len() + self.rule_at.iter().position(|&r| r == at.1)?;
        let mut g = self.inner.lock();
        self.drain_dirty(l, &mut g);
        let r = g.trees.get(ti)?.nodes.get(1).copied()?;
        let (rm, mm) = ((r.room, r.request_room), (r.most, r.mark));
        (r.best != NO_SLOT && r.mark.is_finite()).then_some((rm, mm, r.min_cap))
    }
    #[inline(never)]
    fn search(&self, l: &LoadLimits, g: &mut Guard<'_>, q: Query, k: &[Pair; RULES]) -> bool {
        let ((pool, lv, part, rj), n) = (q, self.rule_at.len());
        let (b, mut size, mut stack, mut sp) = (lv * n, g.trees[lv * n].size, [1_usize; 64], 1);
        let ok = |t: &[SegTree], i: usize, f| (0..n).all(|r| t[b + r].nodes[i].can_fit(k[r], f));
        while sp > 0 {
            sp -= 1;
            let idx = stack[sp];
            #[cfg(test)]
            tests::record_probe();
            if idx < size {
                let (lc, rc) = (idx * 2, idx * 2 + 1);
                let hi = g.trees[b].nodes[rc].most > g.trees[b].nodes[lc].most;
                for c in if hi { [lc, rc] } else { [rc, lc] } {
                    if ok(&g.trees, c, false) {
                        (stack[sp], sp) = (c, sp + 1);
                    }
                }
            } else if ok(&g.trees, idx, true) {
                let slot = idx - size;
                let Some((w, unobs)) = g.members.get(slot).and_then(Option::as_ref) else {
                    continue;
                };
                let unobs = *unobs;
                let hit = if self.reads_if {
                    let (w, s, was) = (
                        Arc::clone(w),
                        g.seq[slot].2.clone(),
                        w.load_panicked.load(SeqCst),
                    );
                    let f = || l.takes(&w, pool, (lv, part), rj);
                    let (h, p) = MutexGuard::unlocked(g, || (f(), Self::panics(&w, &s, was).0));
                    if p || (!h && unobs) {
                        let _ = self.refresh(l, g, slot);
                    }
                    h
                } else {
                    l.takes(w, pool, (lv, part), rj)
                };
                if hit {
                    return true;
                }
                if g.trees[b].size != size {
                    (size, stack[0], sp) = (g.trees[b].size, 1, 1);
                }
            }
        }
        false
    }
    pub(super) fn any_member(&self, lim: &LoadLimits, q: Query) -> bool {
        let ((pool, lv, part, _), n) = (q, self.rule_at.len());
        let (mut g, base) = (self.inner.lock(), lv * n);
        self.drain_dirty(lim, &mut g);
        let Some(t0) = g.trees.get(base).filter(|t| t.size != 0) else {
            return false;
        };
        let (size, s) = (t0.size, t0.nodes[1].best as usize);
        let (mut k, c) = ([(0.0_f64, f64::NAN); RULES], lim.counted(pool, part));
        for (l, &at) in self.rule_at.iter().enumerate() {
            let r = &lim.rules[at];
            if r.reads_sends() {
                k[l].0 = r.added(c);
            }
            if r.reads_request() && !lim.counts_nothing(r) {
                k[l].1 = r.request_terms.load_of(part.tokens, part.output);
            }
        }
        let ok = |t: &[SegTree], i: usize, f| (0..n).all(|l| t[base + l].nodes[i].can_fit(k[l], f));
        let same = |(w, _): &(Arc<WorkerLoad>, bool)| {
            w.restating.load(SeqCst) == g.seq[s].1
                && has_room(w.over.load(SeqCst) & lim.queue_rules, lv)
        };
        let hit = !self.reads_if && s != NO_SLOT as usize && ok(&g.trees, size + s, true);
        (hit && g.members[s].as_ref().is_some_and(same))
            || (ok(&g.trees, 1, false) && self.search(lim, &mut g, q, &k))
    }
}

/// Range summary: rooms/fits max, caps min, `(best, most, mark)` argmax `most` (lowest slot on ties; `mark = INF` if any child's mark is infinite).
#[derive(Clone, Copy, Debug, PartialEq)]
struct Node {
    best: u32,
    room: f64,
    request_room: f64,
    most: f64,
    mark: f64,
    min_cap: f64,
    back_cap: f64,
    max_fit: f64,
    fit_req: f64,
    load: f64,
}

impl Node {
    const EMPTY: Self = Self {
        best: NO_SLOT,
        room: -INF,
        request_room: -INF,
        most: -INF,
        mark: 0.0,
        min_cap: INF,
        back_cap: INF,
        max_fit: -INF,
        fit_req: -INF,
        load: INF,
    };
    fn leaf(lim: &LoadLimits, w: &WorkerLoad, (at, lv, s): (usize, usize, usize), v: Leaf) -> Self {
        let (rule, st, ((held, add), cap, fit)) = (&lim.rules[at], &w.stated[at], v);
        let (rr, cf, ci) = (rule.reads_request(), cap.is_finite(), cap.is_infinite());
        let (req, mut n) = (if rr { st.room(lv) } else { INF }, Self::EMPTY);
        (n.best, n.request_room, n.fit_req) = (s as u32, req, req);
        n.min_cap = if cf { cap } else { INF };
        if ci || !rule.reads_sends() {
            let m = lim.hold.entries.ceiling_of(lv, cap);
            let bad = ci || req == INF || !m.is_finite();
            (n.room, n.most, n.mark) = (INF, if ci { INF } else { req }, if bad { INF } else { m });
            (n.max_fit, n.load) = (INF, 0.0);
            return n;
        }
        let (mk, x) = (rule.marks(&lim.hold.entries, lv, cap), held.0 + add);
        let xf = held.0 + fit;
        let (m, mf, bk) = (mk.0, mk.0.is_finite(), lim.is_back(mk, held, fit, 0.0));
        (n.mark, n.back_cap) = (if mf { m } else { 0.0 }, if bk { n.min_cap } else { INF });
        n.fit_req = req.min(if rr { lim.room_of(m, held, fit) } else { INF });
        if x.is_finite() && cf && mf {
            let rm = (m - x).min(if reaches(x, m, 0.0) { 0.0 } else { INF });
            (n.room, n.most, n.max_fit, n.load) = (rm, rm.min(req), (m * SLACK).next_up() - xf, xf);
        }
        n
    }
    #[inline(always)]
    fn merge(a: Self, b: Self) -> Self {
        if a.best == NO_SLOT || b.best == NO_SLOT {
            return if a.best == NO_SLOT { b } else { a };
        }
        let mut n = if b.most > a.most { b } else { a };
        if !(a.mark + b.mark).is_finite() {
            n.mark = INF;
        }
        (n.room, n.request_room) = (a.room.max(b.room), a.request_room.max(b.request_room));
        (n.min_cap, n.back_cap) = (a.min_cap.min(b.min_cap), a.back_cap.min(b.back_cap));
        (n.max_fit, n.fit_req) = (a.max_fit.max(b.max_fit), a.fit_req.max(b.fit_req));
        n
    }
    #[inline(always)]
    fn can_fit(&self, (a, req): Pair, leaf: bool) -> bool {
        let base = !fits(a, self.back_cap, 0.0)
            || (!leaf && a <= self.max_fit)
            || (leaf && fits(a, self.min_cap, 0.0) && fits(self.load + a, self.mark, 0.0));
        self.best != NO_SLOT && (req.is_nan() || req < self.fit_req) && base
    }
}

#[derive(Clone, Debug, Default)]
struct SegTree {
    size: usize,
    nodes: Vec<Node>,
}

impl SegTree {
    #[cold]
    fn grow(&mut self, slot: usize) {
        let (next, old) = ((slot + 1).next_power_of_two(), self.size);
        let mut ns = vec![Node::EMPTY; next * 2];
        ns[next..next + old].copy_from_slice(&self.nodes[old..old * 2]);
        let r = (1..next).rev();
        r.for_each(|i| ns[i] = Node::merge(ns[i * 2], ns[i * 2 + 1]));
        (self.size, self.nodes) = (next, ns);
    }
    fn set(&mut self, slot: usize, leaf: Node) {
        if slot >= self.size {
            self.grow(slot);
        }
        let (mut i, mut v) = (self.size + slot, leaf);
        while i > 0 && self.nodes[i] != v {
            (self.nodes[i], i) = (v, i >> 1);
            v = Node::merge(self.nodes[i * 2], self.nodes[i * 2 + 1]);
        }
    }
}

#[cfg(test)]
#[path = "../../../../tests/unit/engine/framework/admission/sizing/tests.rs"]
pub(crate) mod tests;
