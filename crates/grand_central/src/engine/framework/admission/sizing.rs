//! Lock-free dirty bitmask and flat segment tree for `first-fit` and `best-fit` queue sizing.

use std::sync::{
    atomic::{AtomicBool, AtomicU64, Ordering::SeqCst},
    Arc,
};

use parking_lot::Mutex;

use super::{has_room, reaches, LoadLimitRule, LoadLimits, WorkerLoad};

pub(super) const NO_SLOT: u32 = u32::MAX;
const BIT_SLOTS: usize = 64 * 64;

/// `(room, mark, min_cap, best_slot)`; `NO_SLOT` means empty.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Node(f64, f64, f64, u32);

impl Node {
    const EMPTY: Self = Self(f64::NEG_INFINITY, 0.0, f64::INFINITY, NO_SLOT);

    fn leaf(limits: &LoadLimits, load: f64, cap: f64, (level, slot): (usize, u32)) -> Self {
        if cap == f64::INFINITY {
            return Self(cap, cap, cap, slot);
        }
        let mark = limits.hold.entries.ceiling_of(level, cap);
        let fin = load.is_finite() && cap.is_finite() && mark.is_finite();
        let room = if !fin {
            f64::NEG_INFINITY
        } else if reaches(load, mark, 0.0) {
            (mark - load).min(0.0)
        } else {
            mark - load
        };
        Self(
            room,
            if mark.is_finite() { mark } else { 0.0 },
            if cap.is_finite() { cap } else { f64::INFINITY },
            slot,
        )
    }

    #[inline(always)]
    fn merge(a: Self, b: Self) -> Self {
        if a.3 == NO_SLOT {
            return b;
        }
        if b.3 == NO_SLOT {
            return a;
        }
        let better = b.0 > a.0 || (b.0 == a.0 && b.1 > a.1);
        let best = if better { b } else { a };
        Self(best.0, best.1, a.2.min(b.2), best.3)
    }
}

#[derive(Clone, Debug, Default)]
struct SegTree(usize, Vec<Node>);

impl SegTree {
    #[cold]
    #[inline(never)]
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
        if slot >= self.0 {
            self.grow(slot);
        }
        let mut i = self.0 + slot;
        if self.1[i] == leaf {
            return;
        }
        self.1[i] = leaf;
        while i > 1 {
            i >>= 1;
            let merged = Node::merge(self.1[i * 2], self.1[i * 2 + 1]);
            if self.1[i] == merged {
                break;
            }
            self.1[i] = merged;
        }
    }
    #[inline(always)]
    fn root(&self) -> Node {
        self.1.get(1).copied().unwrap_or(Node::EMPTY)
    }
}

fn clear(trees: &mut [SegTree], slot: usize) {
    trees.iter_mut().for_each(|t| t.set(slot, Node::EMPTY));
}

type Inner = (Vec<Option<Arc<WorkerLoad>>>, Vec<u32>, Box<[SegTree]>);

/// Lock-free dirty bitmask (4,096 inline slots + overflow) over per-(level, rule) segment trees.
#[derive(Debug)]
pub(super) struct Sizing {
    rule_at: Box<[usize]>,
    levels: usize,
    summary: AtomicU64,
    words: [AtomicU64; 64],
    overflow: AtomicBool,
    inner: Mutex<Inner>,
}

impl Sizing {
    pub(super) fn new(levels: usize, pool: usize, rules: &[LoadLimitRule]) -> Self {
        let rule_at: Box<[usize]> = rules
            .iter()
            .enumerate()
            .filter_map(|(i, r)| (r.pool == pool && r.reads_sends()).then_some(i))
            .collect();
        let trees = vec![SegTree::default(); levels * rule_at.len()].into_boxed_slice();
        Self {
            rule_at,
            levels,
            summary: AtomicU64::new(0),
            words: std::array::from_fn(|_| AtomicU64::new(0)),
            overflow: AtomicBool::new(false),
            inner: Mutex::new((Vec::new(), Vec::new(), trees)),
        }
    }

    pub(super) fn register(&self, load: &Arc<WorkerLoad>) -> u32 {
        let (members, free, trees) = &mut *self.inner.lock();
        let slot = free.pop().unwrap_or_else(|| {
            let s = u32::try_from(members.len()).unwrap_or(NO_SLOT);
            members.push(None);
            s
        });
        members[slot as usize] = Some(Arc::clone(load));
        clear(trees, slot as usize);
        slot
    }

    pub(super) fn unregister(&self, slot: u32, load: &Arc<WorkerLoad>) {
        let (members, free, trees) = &mut *self.inner.lock();
        if members
            .get(slot as usize)
            .and_then(Option::as_ref)
            .is_some_and(|c| Arc::ptr_eq(c, load))
        {
            members[slot as usize] = None;
            clear(trees, slot as usize);
            free.push(slot);
        }
    }

    #[inline(always)]
    pub(super) fn mark_dirty(&self, slot: u32) {
        let slot = slot as usize;
        if slot >= BIT_SLOTS {
            return self.overflow.store(true, SeqCst);
        }
        let (word, bit, wbit) = (slot >> 6, 1_u64 << (slot & 63), 1_u64 << (slot >> 6));
        self.words[word].fetch_or(bit, SeqCst);
        if self.summary.load(SeqCst) & wbit == 0 {
            self.summary.fetch_or(wbit, SeqCst);
        }
    }

    fn refresh(&self, limits: &LoadLimits, (members, _, trees): &mut Inner, slot: usize) {
        let Some(load) = members.get(slot).and_then(Option::as_deref) else {
            return clear(trees, slot);
        };
        let (slot_u32, rules) = (u32::try_from(slot).unwrap_or(NO_SLOT), self.rule_at.len());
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
            let has = |l| has_room(over & limits.queue_rules, l);
            if (0..self.levels).any(has) {
                for (local, &at) in self.rule_at.iter().enumerate() {
                    if let Some(stated) = load.stated.get(at) {
                        let (rule, (held, cap)) = (&limits.rules[at], stated.read());
                        let ((used, _), added) = rule.live(load, turn, held, stated);
                        for level in 0..self.levels {
                            let n = if has(level) {
                                Node::leaf(limits, used + added, cap, (level, slot_u32))
                            } else {
                                Node::EMPTY
                            };
                            trees[level * rules + local].set(slot, n);
                        }
                    }
                }
            } else {
                clear(trees, slot);
            }
            if load.restating.load(SeqCst) == turn && load.over.load(SeqCst) == over {
                return;
            }
        }
    }

    fn drain_dirty(&self, limits: &LoadLimits, inner: &mut Inner) {
        let (len, mut smask) = (inner.0.len(), 0);
        if self.summary.load(SeqCst) != 0 {
            smask = self.summary.swap(0, SeqCst);
        }
        while smask != 0 {
            let word = smask.trailing_zeros() as usize;
            smask &= smask - 1;
            let mut wmask = self.words[word].swap(0, SeqCst);
            while wmask != 0 {
                let slot = word * 64 + wmask.trailing_zeros() as usize;
                wmask &= wmask - 1;
                if slot < len {
                    self.refresh(limits, inner, slot);
                }
            }
        }
        if self.overflow.load(SeqCst) && self.overflow.swap(false, SeqCst) {
            (BIT_SLOTS..len).for_each(|slot| self.refresh(limits, inner, slot));
        }
    }

    pub(super) fn measure(
        &self,
        limits: &LoadLimits,
        at: (usize, usize),
    ) -> Option<(f64, f64, f64)> {
        let local = self.rule_at.iter().position(|&r| r == at.1)?;
        let mut inner = self.inner.lock();
        self.drain_dirty(limits, &mut inner);
        let r = inner.2.get(at.0 * self.rule_at.len() + local)?.root();
        (r.3 != NO_SLOT && r.1.is_finite()).then_some((r.0, r.1, r.2))
    }

    pub(super) fn any_member(
        &self,
        limits: &LoadLimits,
        level: usize,
        mut f: impl FnMut(&WorkerLoad) -> bool,
    ) -> bool {
        let mut inner = self.inner.lock();
        self.drain_dirty(limits, &mut inner);
        let hint = inner
            .2
            .get(level * self.rule_at.len())
            .map_or(NO_SLOT, |t| t.root().3);
        let at = usize::try_from(hint).ok().filter(|_| hint != NO_SLOT);
        if at
            .and_then(|i| inner.0.get(i)?.as_deref())
            .is_some_and(&mut f)
        {
            return true;
        }
        inner
            .0
            .iter()
            .enumerate()
            .any(|(i, m)| Some(i) != at && m.as_deref().is_some_and(&mut f))
    }
}
