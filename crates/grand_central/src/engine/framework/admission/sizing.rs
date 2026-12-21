//! Lock-free dirty bitmask and flat segment tree for `first-fit` and `best-fit` queue sizing.

use std::sync::{
    atomic::{AtomicBool, AtomicU64, Ordering::SeqCst},
    Arc,
};

use parking_lot::Mutex;
use rustc_hash::FxHashSet;

use super::{
    fits, has_room, limits::SLACK, put_out::RULES, reaches, Hold, LoadLimitRule, LoadLimits, Part,
    WorkerLoad,
};

pub(super) const NO_SLOT: u32 = u32::MAX;
const INF: f64 = f64::INFINITY;
type Loads = Vec<Option<Arc<WorkerLoad>>>;
type Over = Mutex<FxHashSet<u32>>;
type Query = (usize, usize, Part, bool);
#[derive(Debug)]
struct Dirty(AtomicU64, [AtomicU64; 64], AtomicBool, Over);
/// `(room, mark, min_cap, max_fit, back_cap, present)`; `present == 0` means empty.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Node(f64, f64, f64, f64, f64, u8);
impl Node {
    const EMPTY: Self = Self(-INF, 0.0, INF, -INF, INF, 0);
    fn leaf(lim: &LoadLimits, (at, lv): (usize, usize), v: ((f64, f64), f64, f64)) -> Self {
        let (held, add, cap) = v;
        if cap == INF {
            return Self(INF, INF, INF, INF, INF, 1);
        }
        let marks = lim.rules[at].marks(&lim.hold.entries, lv, cap);
        let (load, mark) = (held.0 + add, marks.0);
        let fin = load.is_finite() && cap.is_finite() && mark.is_finite();
        let (bound, gap) = (mark * SLACK, mark - load);
        let r = gap.min(if reaches(load, mark, 0.0) { 0.0 } else { INF });
        let f = (bound - load) + (bound.abs() + load.abs()) * (2.0 * f64::EPSILON);
        let (r, f) = if fin { (r, f) } else { (-INF, -INF) };
        let m = if mark.is_finite() { mark } else { 0.0 };
        let c = if cap.is_finite() { cap } else { INF };
        let is_b = lim.is_back(marks, held, add, 0.0);
        Self(r, m, c, f, if is_b { c } else { INF }, 1)
    }
    #[inline(always)]
    fn merge(a: Self, b: Self) -> Self {
        let b_gt = b.0 > a.0 || (b.0 == a.0 && b.1 > a.1);
        let best = if b_gt { b } else { a };
        match (a.5, b.5) {
            (0, _) => b,
            (_, 0) => a,
            _ => Self(best.0, best.1, a.2.min(b.2), a.3.max(b.3), a.4.min(b.4), 1),
        }
    }
    #[inline(always)]
    fn can_fit(&self, asked: f64, leaf: bool) -> bool {
        let fits_cap = fits(asked, self.2, 0.0);
        self.5 != 0 && (!fits(asked, self.4, 0.0) || ((!leaf || fits_cap) && asked <= self.3))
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
            for i in (1..next).rev() {
                nodes[i] = Node::merge(nodes[i * 2], nodes[i * 2 + 1]);
            }
        }
        (self.0, self.1) = (next, nodes);
    }
    #[inline(always)]
    fn set(&mut self, slot: usize, leaf: Node) {
        (slot >= self.0).then(|| self.grow(slot));
        let mut i = self.0 + slot;
        if self.1[i] != leaf {
            self.1[i] = leaf;
            while i > 1 {
                i >>= 1;
                let m = Node::merge(self.1[i * 2], self.1[i * 2 + 1]);
                if self.1[i] == m {
                    break;
                }
                self.1[i] = m;
            }
        }
    }
}
fn clear(trees: &mut [SegTree], slot: usize) {
    trees.iter_mut().for_each(|t| t.set(slot, Node::EMPTY));
}
#[derive(Debug)]
struct Inner(Loads, [Vec<u32>; 2], Box<[SegTree]>, u64);
/// Lock-free dirty bitmask (4,096 inline slots + per-slot overflow set) over segment trees.
#[derive(Debug)]
pub(super) struct Sizing(Box<[usize]>, usize, Dirty, Mutex<Inner>);
impl Sizing {
    pub(super) fn of(hold: &Hold, pool: usize, rules: &[LoadLimitRule]) -> Box<Self> {
        let (levels, w) = (hold.entries.levels(), std::array::from_fn(|_| 0.into()));
        let on = |(i, r): (usize, &LoadLimitRule)| (r.pool == pool && r.reads_sends()).then_some(i);
        let rule_at: Box<[usize]> = rules.iter().enumerate().filter_map(on).collect();
        let trees = vec![SegTree::default(); levels * rule_at.len()].into_boxed_slice();
        let dirty = Dirty(0.into(), w, false.into(), Mutex::default());
        let inner = Mutex::new(Inner(vec![], [vec![], vec![]], trees, hold.share.to_bits()));
        Box::new(Self(rule_at, levels, dirty, inner))
    }
    pub(super) fn register(&self, load: &Arc<WorkerLoad>, unobs: bool) -> u32 {
        let mut g = self.3.lock();
        let slot = g.1[0].pop().unwrap_or_else(|| {
            g.0.push(None);
            u32::try_from(g.0.len() - 1).unwrap_or(NO_SLOT)
        });
        g.0[slot as usize] = Some(Arc::clone(load));
        clear(&mut g.2, slot as usize);
        g.1[1].extend(unobs.then_some(slot));
        slot
    }
    pub(super) fn unregister(&self, slot: u32, load: &Arc<WorkerLoad>) {
        let (mut g, idx) = (self.3.lock(), slot as usize);
        let eq = |c: &Arc<WorkerLoad>| Arc::ptr_eq(c, load);
        if g.0.get(idx).and_then(Option::as_ref).is_some_and(eq) {
            g.0[idx] = None;
            clear(&mut g.2, idx);
            g.1[1].retain(|&s| s != slot);
            g.1[0].push(slot);
        }
    }
    #[inline(always)]
    pub(super) fn mark_dirty(&self, slot: u32) {
        let idx = slot as usize;
        if idx >= 4096 {
            return self.mark_overflow(slot);
        }
        let (d, w, bit, wbit) = (&self.2, idx >> 6, 1_u64 << (idx & 63), 1_u64 << (idx >> 6));
        d.1[w].fetch_or(bit, SeqCst);
        (d.0.load(SeqCst) & wbit == 0).then(|| d.0.fetch_or(wbit, SeqCst));
    }
    #[cold]
    fn mark_overflow(&self, slot: u32) {
        if slot != NO_SLOT {
            self.2 .3.lock().insert(slot);
            self.2 .2.store(true, SeqCst);
        }
    }
    pub(super) fn refresh_slot(&self, lim: &LoadLimits, slot: u32) {
        let (d, mut g, idx) = (&self.2, self.3.lock(), slot as usize);
        (idx < 4096).then(|| d.1[idx >> 6].fetch_and(!(1_u64 << (idx & 63)), SeqCst));
        (slot != NO_SLOT).then(|| self.refresh(lim, &mut g, idx));
    }
    fn refresh(&self, lim: &LoadLimits, g: &mut Inner, slot: usize) {
        let Some(load) = g.0.get(slot).and_then(Option::as_deref) else {
            return clear(&mut g.2, slot);
        };
        loop {
            let turn = load.restating.load(SeqCst);
            if turn & 1 != 0 {
                load.rejudge.store(true, SeqCst);
                if load.restating.load(SeqCst) == turn {
                    return;
                }
                continue;
            }
            let over = load.over.load(SeqCst);
            let has = |l| has_room(over & lim.queue_rules, l);
            if (0..self.1).any(has) {
                for (local, &at) in self.0.iter().enumerate() {
                    let (st, (held, cap)) = (&load.stated[at], load.stated[at].read());
                    let (held, add) = lim.rules[at].live(load, turn, held, st);
                    for lv in 0..self.1 {
                        let n = has(lv).then(|| Node::leaf(lim, (at, lv), (held, add, cap)));
                        g.2[lv * self.0.len() + local].set(slot, n.unwrap_or(Node::EMPTY));
                    }
                }
            } else {
                clear(&mut g.2, slot);
            }
            if load.restating.load(SeqCst) == turn && load.over.load(SeqCst) == over {
                return;
            }
        }
    }
    fn drain_dirty(&self, lim: &LoadLimits, g: &mut Inner) {
        let (d, len, share) = (&self.2, g.0.len(), lim.share.load(SeqCst));
        let all = std::mem::replace(&mut g.3, share) != share;
        let mut one = |s: usize| {
            if !all && s < len && !u32::try_from(s).is_ok_and(|x| g.1[1].contains(&x)) {
                self.refresh(lim, g, s);
            }
        };
        if d.0.load(SeqCst) != 0 {
            let mut sm = d.0.swap(0, SeqCst);
            while sm != 0 {
                let w = sm.trailing_zeros() as usize;
                sm &= sm - 1;
                let mut wm = d.1[w].swap(0, SeqCst);
                while wm != 0 {
                    one((w << 6) + wm.trailing_zeros() as usize);
                    wm &= wm - 1;
                }
            }
        }
        if d.2.load(SeqCst) && d.2.swap(false, SeqCst) {
            let v: Vec<_> = d.3.lock().drain().collect();
            v.into_iter().for_each(|s| one(s as usize));
        }
        if all {
            (0..len).for_each(|s| self.refresh(lim, g, s));
        } else {
            (0..g.1[1].len()).for_each(|i| self.refresh(lim, g, g.1[1][i] as usize));
        }
    }
    pub(super) fn measure(&self, lim: &LoadLimits, at: (usize, usize)) -> Option<(f64, f64, f64)> {
        let (local, mut g) = (self.0.iter().position(|&r| r == at.1)?, self.3.lock());
        self.drain_dirty(lim, &mut g);
        let r = g.2.get(at.0 * self.0.len() + local)?.1.get(1).copied()?;
        (r.5 != 0 && r.1.is_finite()).then_some((r.0, r.1, r.2))
    }
    #[cold]
    fn search(&self, lim: &LoadLimits, g: &mut Inner, q: Query, k: &[f64; RULES]) -> bool {
        let (n, (p, lv, part, st)) = (self.0.len(), q);
        let (rules, base, size) = (n.min(RULES), lv * n, g.2[lv * n].0);
        let ok = |a: &[SegTree], i: usize, b| (0..rules).all(|l| a[base + l].1[i].can_fit(k[l], b));
        let (mut stack, mut sp) = ([1_usize; 64], 1_usize);
        while sp > 0 {
            sp -= 1;
            let idx = stack[sp];
            if idx < size {
                let (l, r) = (idx * 2, idx * 2 + 1);
                let hi = g.2[base].1[r].0 > g.2[base].1[l].0;
                for c in if hi { [l, r] } else { [r, l] } {
                    ok(&g.2, c, false).then(|| (stack[sp], sp) = (c, sp + 1));
                }
            } else if ok(&g.2, idx, true) {
                if let Some(load) = g.0.get(idx - size).and_then(Option::as_deref) {
                    let (s, was_p) = (idx - size, load.load_panicked.load(SeqCst));
                    let hit = lim.takes(load, p, (lv, part), st);
                    (!was_p && load.load_panicked.load(SeqCst)).then(|| self.refresh(lim, g, s));
                    if hit {
                        return true;
                    }
                }
            }
        }
        false
    }
    pub(super) fn any_member(&self, lim: &LoadLimits, q: Query) -> bool {
        let ((pool, lv, part, steady), mut g) = (q, self.3.lock());
        self.drain_dirty(lim, &mut g);
        let (n, mut asked) = (self.0.len(), [0.0_f64; RULES]);
        let (rules, base, counted) = (n.min(RULES), lv * n, lim.counted(pool, part));
        if g.2.get(base).map_or(0, |t| t.0) == 0 {
            return false;
        }
        for l in 0..rules {
            asked[l] = lim.rules[self.0[l]].added(counted);
            if !g.2[base + l].1[1].can_fit(asked[l], false) {
                return false;
            }
        }
        let r = g.2[base].1[1];
        let fast = !steady && rules == 1 && lim.rules[self.0[0]].terms.in_flight == 0.0;
        let ok = !fits(asked[0], r.4, 0.0)
            || (r.1.is_finite() && fits(asked[0], r.2, 0.0) && asked[0] <= r.0);
        (fast && ok) || self.search(lim, &mut g, q, &asked)
    }
}
