//! Dense recycled-slot member list and lock-free paged dirty bitmask for sized queue admissions.

use std::sync::{
    atomic::{AtomicBool, AtomicU64, Ordering::SeqCst},
    Arc,
};

use arc_swap::ArcSwapOption;
use parking_lot::{Mutex, MutexGuard};

use super::{
    fits, has_room, put_out::RULES, reaches, Hold, LoadLimitRule, LoadLimits, Part, WorkerLoad,
    SLACK,
};

pub(super) const NO_SLOT: u32 = u32::MAX;
const PAGE_SLOTS: usize = 4096;
const INF: f64 = f64::INFINITY;
type Query = (usize, usize, Part, bool);
type Pair = (f64, f64);
type Leaf = ((Pair, f64), f64, bool);
type Triple = (usize, usize, usize);
type Guard<'a> = MutexGuard<'a, Inner>;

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
    seq: Vec<(u32, u32)>,
    trees: Box<[SegTree]>,
    back_share: u64,
}

/// Dense recycled-slot member list with a lock-free paged dirty bitmask.
#[derive(Debug)]
pub(super) struct Sizing {
    rule_at: Box<[usize]>,
    reads_if: bool,
    dirty: Dirty,
    inner: Mutex<Inner>,
}

impl Sizing {
    pub(super) fn of(hold: &Hold, p: usize, rs: &[LoadLimitRule]) -> Box<Self> {
        let on = |&i: &usize| rs[i].pool == p && (rs[i].reads_sends() || rs[i].reads_request());
        let rule_at: Box<[usize]> = (0..rs.len().min(RULES)).filter(on).collect();
        let reads_if = rule_at.iter().any(|&i| rs[i].terms.in_flight != 0.0);
        let inner = Inner {
            trees: vec![SegTree::default(); hold.entries.levels() * rule_at.len()].into(),
            back_share: hold.share.to_bits(),
            ..Inner::default()
        };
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
            g.seq.push((0, 0));
        }
        slot
    }
    pub(super) fn unregister(&self, slot: u32, load: &Arc<WorkerLoad>) {
        let (mut g, idx) = (self.inner.lock(), slot as usize);
        let eq = |(cur, _): &(Arc<WorkerLoad>, bool)| Arc::ptr_eq(cur, load);
        if g.members.get(idx).and_then(Option::as_ref).is_some_and(eq) {
            g.members[idx] = None;
            g.trees.iter_mut().for_each(|t| t.set(idx, Node::EMPTY));
            self.dirty.clear(slot);
            g.free.push(slot);
        }
    }
    /// Callers must mark after writing load or mark state so [`Dirty::drain`] observes it.
    #[inline(always)]
    pub(super) fn mark_dirty(&self, slot: u32) {
        self.dirty.mark(slot);
    }
    pub(super) fn refresh_slot(&self, lim: &LoadLimits, slot: u32) {
        if slot != NO_SLOT {
            self.dirty.clear(slot);
            self.refresh(lim, &mut self.inner.lock(), slot as usize);
        }
    }
    fn read_rules(&self, l: &LoadLimits, w: &WorkerLoad, (t, unobs): (u32, bool)) -> [Leaf; RULES] {
        let mut vals = [(((0.0, 0.0), 0.0), 0.0, false); RULES];
        for (i, &at) in self.rule_at.iter().enumerate() {
            let (r, st) = (&l.rules[at], &w.stated[at]);
            let (held, cap) = st.read();
            vals[i] = if !r.reads_sends() {
                (((0.0, 0.0), 0.0), cap, false)
            } else if !unobs || r.terms.in_flight == 0.0 {
                (r.live(w, t, held, st), cap, false)
            } else {
                // Conservative `in_flight = 0` bound avoids live reads on unobservable updates.
                let (p, (rq, tk, lf)) = (w.load_panicked.load(SeqCst), w.on.read());
                let (fb, live) = (
                    [rq as f64, tk as f64, lf as f64],
                    r.live_units(w, t, held.1),
                );
                let (b, u) = live.map_or((held, fb), |u| ((st.reported(), 0.0), u));
                let a = r.weighed_units([u[0], u[1], u[2], if p { INF } else { 0.0 }]);
                ((b, a), cap, !p)
            };
        }
        vals
    }
    fn refresh(&self, lim: &LoadLimits, g: &mut Guard<'_>, slot: usize) {
        let (n, levels) = (self.rule_at.len(), lim.hold.entries.levels());
        loop {
            let m = &mut **g;
            let Some((w, unobs)) = m.members.get(slot).and_then(Option::as_ref) else {
                return;
            };
            let (turn, over) = (w.restating.load(SeqCst), w.over.load(SeqCst));
            if turn & 1 != 0 || !(0..levels).any(|lv| has_room(over & lim.queue_rules, lv)) {
                if turn & 1 != 0 && !w.leave_to_restate(turn) {
                    continue;
                }
                m.trees.iter_mut().for_each(|t| t.set(slot, Node::EMPTY));
                if turn & 1 != 0 {
                    return self.dirty.mark(u32::try_from(slot).unwrap_or(NO_SLOT));
                } else if w.restating.load(SeqCst) == turn && w.over.load(SeqCst) == over {
                    m.seq[slot] = (m.seq[slot].0.wrapping_add(1), turn);
                    return;
                }
                continue;
            }
            let (gen, unobs, load) = (m.seq[slot].0, *unobs, self.reads_if.then(|| Arc::clone(w)));
            let vals = match &load {
                Some(l) => MutexGuard::unlocked(g, || self.read_rules(lim, l, (turn, unobs))),
                None => self.read_rules(lim, w, (turn, false)),
            };
            let m = &mut **g;
            let cur = m.members[slot].as_ref();
            let Some((w, _)) = cur.filter(|(w, _)| load.is_none_or(|l| Arc::ptr_eq(w, &l))) else {
                return;
            };
            if lim.hold.share < 1.0 && lim.share.load(SeqCst) != m.back_share {
                m.back_share = u64::MAX;
            }
            for lv in 0..levels {
                let ok = has_room(over & lim.queue_rules, lv);
                for (i, &at) in self.rule_at.iter().enumerate() {
                    let leaf = ok.then(|| Node::leaf(lim, w, (at, lv, slot), vals[i]));
                    m.trees[lv * n + i].set(slot, leaf.unwrap_or(Node::EMPTY));
                }
            }
            let same = m.seq[slot].0 == gen && w.restating.load(SeqCst) == turn;
            if same && w.over.load(SeqCst) == over {
                m.seq[slot] = (gen.wrapping_add(1), turn);
                return;
            }
        }
    }
    pub(super) fn measure(&self, l: &LoadLimits, at: (usize, usize)) -> Option<(Pair, Pair, f64)> {
        let ti = at.0 * self.rule_at.len() + self.rule_at.iter().position(|&r| r == at.1)?;
        let mut g = self.inner.lock();
        self.dirty.drain(|s| self.refresh(l, &mut g, s));
        let r = g.trees.get(ti)?.1.get(1).copied()?;
        let (rm, mm) = match (r.0 != NO_SLOT && r.2[1].1.is_finite(), r.1) {
            (false, _) => return None,
            (true, false) => (r.2[0].0, r.2[1]),
            (true, true) => self.unobs_max(l, &mut g, (at.0, at.1, ti))?,
        };
        Some(((rm, r.2[0].1), mm, r.2[2].0))
    }
    #[cold]
    fn unobs_max(&self, l: &LoadLimits, g: &mut Guard<'_>, a: Triple) -> Option<(f64, Pair)> {
        let ((lv, r, ti), mut stack, mut sp, mut best) = (a, [1_usize; 64], 1, None::<(f64, Pair)>);
        let (mut size, rule) = (g.trees[ti].0, &l.rules[r]);
        let (ent, rr) = (&l.hold.entries, rule.reads_request());
        let keep = |b: Option<(f64, Pair)>, x: f64, y: Pair| {
            Some(b.map_or((x, y), |(r, m)| (r.max(x), if y.0 > m.0 { y } else { m })))
        };
        while sp > 0 {
            sp -= 1;
            let (idx, n) = (stack[sp], g.trees[ti].1[stack[sp]]);
            if n.0 == NO_SLOT || best.is_some_and(|(br, bm)| n.2[0].0 <= br && n.2[1].0 <= bm.0) {
                continue;
            } else if !n.1 {
                best = keep(best, n.2[0].0, n.2[1]);
            } else if idx < size {
                let (lc, rc, ns) = (idx * 2, idx * 2 + 1, &g.trees[ti].1);
                let hi = (ns[lc].1, ns[rc].2[1].0) > (ns[rc].1, ns[lc].2[1].0);
                ((stack[sp], stack[sp + 1]), sp) = (if hi { (lc, rc) } else { (rc, lc) }, sp + 2);
            } else if let Some((w, _)) = g.members.get(idx - size).and_then(Option::as_ref) {
                let (w, was) = (Arc::clone(w), w.load_panicked.load(SeqCst));
                let live = MutexGuard::unlocked(g, || {
                    if !has_room(w.over.load(SeqCst) & l.queue_rules, lv) {
                        return Some(None);
                    }
                    let (st, turn) = (&w.stated[r], w.restating.load(SeqCst));
                    let (held, cap) = st.read();
                    let m = cap.is_finite().then(|| ent.ceiling_of(lv, cap))?;
                    let ((u, _), a) = rule.live(&w, turn, held, st);
                    let rm = (m - (u + a)).min(if reaches(u + a, m, 0.0) { 0.0 } else { INF });
                    let q = if rr { st.room(lv) } else { INF };
                    Some(Some((rm, (rm.min(q), m))))
                })?;
                if !was && w.load_panicked.load(SeqCst) {
                    self.refresh(l, g, idx - size);
                }
                best = live.map_or(best, |(rm, mm)| keep(best, rm, mm));
                if g.trees[ti].0 != size {
                    (size, best, stack[0], sp) = (g.trees[ti].0, None, 1, 1);
                }
            }
        }
        best
    }
    #[inline(never)]
    fn search(&self, l: &LoadLimits, g: &mut Guard<'_>, q: Query, k: &[Pair; RULES]) -> bool {
        let ((pool, lv, part, rejudge), n) = (q, self.rule_at.len());
        let (b, mut size, mut stack, mut sp) = (lv * n, g.trees[lv * n].0, [1_usize; 64], 1);
        let ok = |t: &[SegTree], i: usize, f| (0..n).all(|r| t[b + r].1[i].can_fit(k[r], f));
        while sp > 0 {
            sp -= 1;
            let idx = stack[sp];
            #[cfg(test)]
            tests::record_probe();
            if idx < size {
                let (lc, rc) = (idx * 2, idx * 2 + 1);
                let hi = g.trees[b].1[rc].2[1].0 > g.trees[b].1[lc].2[1].0;
                for c in if hi { [lc, rc] } else { [rc, lc] } {
                    if ok(&g.trees, c, false) {
                        (stack[sp], sp) = (c, sp + 1);
                    }
                }
            } else if ok(&g.trees, idx, true) {
                if let Some((w, _)) = g.members.get(idx - size).and_then(Option::as_ref) {
                    let hit = if self.reads_if {
                        let (w, was) = (Arc::clone(w), w.load_panicked.load(SeqCst));
                        let h = MutexGuard::unlocked(g, || l.takes(&w, pool, (lv, part), rejudge));
                        if !was && w.load_panicked.load(SeqCst) {
                            self.refresh(l, g, idx - size);
                        }
                        h
                    } else {
                        l.takes(w, pool, (lv, part), rejudge)
                    };
                    if hit {
                        return true;
                    } else if g.trees[b].0 != size {
                        (size, stack[0], sp) = (g.trees[b].0, 1, 1);
                    }
                }
            }
        }
        false
    }
    pub(super) fn any_member(&self, lim: &LoadLimits, q: Query) -> bool {
        let ((pool, lv, part, _), n) = (q, self.rule_at.len());
        let (mut g, base) = (self.inner.lock(), lv * n);
        self.dirty.drain(|s| self.refresh(lim, &mut g, s));
        if n == 0 || g.trees.get(base).map_or(0, |t| t.0) == 0 {
            return false;
        }
        let (mut k, c) = ([(0.0_f64, f64::NAN); RULES], lim.counted(pool, part));
        for (l, &at) in self.rule_at.iter().enumerate() {
            let r = &lim.rules[at];
            let sa = if r.reads_sends() { r.added(c) } else { 0.0 };
            let q = r.reads_request() && !lim.counts_nothing(r);
            let rt = r.request_terms.load_of(part.tokens, part.output);
            k[l] = (sa, if q { rt } else { f64::NAN });
        }
        let over = |l: usize| !k[l].1.is_nan() || !fits(k[l].0, g.trees[base + l].1[1].2[2].0, 0.0);
        if lim.hold.share < 1.0 && g.back_share != lim.share.load(SeqCst) && (0..n).any(over) {
            g.back_share = lim.share.load(SeqCst);
            (0..g.members.len()).for_each(|s| self.refresh(lim, &mut g, s));
        }
        let (size, s) = (g.trees[base].0, g.trees[base].1[1].0 as usize);
        let ok = |t: &[SegTree], i: usize, f| (0..n).all(|l| t[base + l].1[i].can_fit(k[l], f));
        let same = |(w, _): &(Arc<WorkerLoad>, bool)| {
            w.restating.load(SeqCst) == g.seq[s].1
                && has_room(w.over.load(SeqCst) & lim.queue_rules, lv)
        };
        let hit = !self.reads_if && s != NO_SLOT as usize && ok(&g.trees, size + s, true);
        (hit && g.members[s].as_ref().is_some_and(same))
            || (ok(&g.trees, 1, false) && self.search(lim, &mut g, q, &k))
    }
}

/// `(best_slot, has_unobs, [rooms, tight, caps, fits], load)`.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Node(u32, bool, [Pair; 4], f64);

impl Node {
    const E: [Pair; 4] = [(-INF, -INF), (-INF, 0.0), (INF, INF), (-INF, -INF)];
    const EMPTY: Self = Self(NO_SLOT, false, Self::E, INF);
    fn leaf(lim: &LoadLimits, w: &WorkerLoad, (at, lv, s): Triple, v: Leaf) -> Self {
        let (rule, st, ((held, add), cap, u)) = (&lim.rules[at], &w.stated[at], v);
        let (rr, cf, ci) = (rule.reads_request(), cap.is_finite(), cap.is_infinite());
        let (req, mut n) = (if rr { st.room(lv) } else { INF }, Self::EMPTY);
        (n.0, n.2[0].1, n.2[2].0, n.2[3].1) = (s as u32, req, if cf { cap } else { INF }, req);
        if ci || !rule.reads_sends() {
            let m = lim.hold.entries.ceiling_of(lv, cap);
            let bad = ci || req == INF || !m.is_finite();
            let t = (if ci { INF } else { req }, if bad { INF } else { m });
            (n.2[0].0, n.2[1], n.2[3].0, n.3) = (INF, t, INF, 0.0);
            return n;
        }
        let (mk, x) = (rule.marks(&lim.hold.entries, lv, cap), held.0 + add);
        let (m, mf, bk) = (mk.0, mk.0.is_finite(), lim.is_back(mk, held, add, 0.0));
        (n.2[1].1, n.2[2].1) = (if mf { m } else { 0.0 }, if bk { n.2[2].0 } else { INF });
        n.2[3].1 = req.min(if rr { lim.room_of(m, held, add) } else { INF });
        if x.is_finite() && cf && mf {
            let rm = (m - x).min(if reaches(x, m, 0.0) { 0.0 } else { INF });
            (n.2[0].0, n.2[1].0) = (rm, rm.min(req));
            (n.2[3].0, n.3, n.1) = ((m * SLACK).next_up() - x, x, u);
        }
        n
    }
    #[inline(always)]
    fn merge(a: Self, b: Self) -> Self {
        if a.0 == NO_SLOT || b.0 == NO_SLOT {
            return if a.0 == NO_SLOT { b } else { a };
        }
        let mut n = if b.2[1].0 > a.2[1].0 { b } else { a };
        let mx = |x: Pair, y: Pair| (x.0.max(y.0), x.1.max(y.1));
        let fin = (a.2[1].1 + b.2[1].1).is_finite();
        let mk = if fin { n.2[1].1 } else { INF };
        (n.1, n.2[0], n.2[1].1, n.2[3]) = (a.1 || b.1, mx(a.2[0], b.2[0]), mk, mx(a.2[3], b.2[3]));
        n.2[2] = (a.2[2].0.min(b.2[2].0), a.2[2].1.min(b.2[2].1));
        n
    }
    #[inline(always)]
    fn can_fit(&self, (a, req): Pair, leaf: bool) -> bool {
        let base = !fits(a, self.2[2].1, 0.0)
            || (!leaf && a <= self.2[3].0)
            || (leaf && fits(a, self.2[2].0, 0.0) && fits(self.3 + a, self.2[1].1, 0.0));
        self.0 != NO_SLOT && (req.is_nan() || req < self.2[3].1) && base
    }
}

#[derive(Clone, Debug, Default)]
struct SegTree(usize, Vec<Node>);

impl SegTree {
    #[cold]
    fn grow(&mut self, slot: usize) {
        let next = (slot + 1).next_power_of_two();
        let mut nodes = vec![Node::EMPTY; next * 2];
        if self.0 != 0 {
            nodes[next..next + self.0].copy_from_slice(&self.1[self.0..self.0 * 2]);
            (1..next)
                .rev()
                .for_each(|i| nodes[i] = Node::merge(nodes[i * 2], nodes[i * 2 + 1]));
        }
        (self.0, self.1) = (next, nodes);
    }
    fn set(&mut self, slot: usize, leaf: Node) {
        if slot >= self.0 {
            self.grow(slot);
        }
        let (mut i, mut v) = (self.0 + slot, leaf);
        while i > 0 && self.1[i] != v {
            (self.1[i], i) = (v, i >> 1);
            v = Node::merge(self.1[i * 2], self.1[i * 2 + 1]);
        }
    }
}

#[cfg(test)]
#[path = "../../../../tests/unit/engine/framework/admission/sizing/tests.rs"]
pub(crate) mod tests;
