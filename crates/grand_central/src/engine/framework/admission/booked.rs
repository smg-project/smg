//! Each waiting ticket reserves a turn on its pools; arrivals take none, and a booking puts the
//! part on the picked workers before any turn is given back.

#[cfg(test)]
use std::sync::atomic::AtomicUsize;
use std::{
    collections::hash_map::{Entry, OccupiedEntry},
    hint::spin_loop,
    mem::{replace, swap},
    sync::{
        atomic::{
            fence, AtomicU64, AtomicU8,
            Ordering::{Acquire, Relaxed, Release, SeqCst},
        },
        Arc, OnceLock, Weak,
    },
};

use arc_swap::{ArcSwapOption, Guard};
use parking_lot::Mutex;
use rustc_hash::FxHashMap;

pub(crate) use self::{DECODE_POOL as DECODES, FIRST_POOL as FIRST};
#[cfg(feature = "controller")]
use super::put_out::OfLease;
use super::{
    crossed_for, fits, has_room,
    limits::{self, Charged},
    member_among,
    put_out::RULES,
    reaches,
    sizing::{Dirty, NO_SLOT},
    worker::one,
    Admitted, BandEntries, DeferredPayloads, Engine, Hold, LoadDefer, LoadLimitRule, LoadLimits,
    Part, RequestTerms, Senders, Since, WorkerLoad, BEFORE_COUNT, RETIRED, REVISION, UNLISTED,
    WAITS,
};
use crate::{
    engine::{
        decision::{Decision, Target},
        decision_engine::HeldDecision,
        view::{Phase, WorkerId},
    },
    tracking::lease::{Lease, Outcome, Side, TransportClass},
};

pub(crate) const ENCODERS: u8 = 1 << LoadLimits::ENCODERS;

/// Shared across the gateway's documents. Zero is available, a room number
/// reserves the pass for a turn, and the maximum marks a request that passed.
#[derive(Clone, Debug, Default)]
pub(crate) struct FirstPass(Arc<AtomicU64>);

impl FirstPass {
    const USED: u64 = u64::MAX;

    #[cold]
    fn take(&self, by: u64) -> bool {
        self.0.compare_exchange(0, by, SeqCst, SeqCst).is_ok()
    }

    pub(crate) fn finish(&self, by: u64, taken: bool) {
        if self.0.load(SeqCst) == by {
            let next = if taken { Self::USED } else { 0 };
            let _ = self.0.compare_exchange(by, next, SeqCst, SeqCst);
        }
    }

    pub(super) fn reserved_by(&self, number: u64) -> bool {
        self.0.load(SeqCst) == number
    }
}

impl LoadLimits {
    pub(crate) const fn hold(&self) -> &Hold {
        &self.hold
    }

    #[inline(always)]
    pub(crate) fn open(&self) -> bool {
        self.passes(REVISION - 1)
    }

    pub(crate) fn open_at(&self, level: usize) -> bool {
        self.passes(WAITS | crossed_for(level) | BEFORE_COUNT)
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn open_for_request(&self, part: Part, pools: u8, level: usize) -> bool {
        self.latch.load(Relaxed) & (WAITS | crossed_for(level)) == 0
            && self.fits_request(Under { part, level }, pools)
            && self.open_at(level)
    }

    #[inline(always)]
    fn passes(&self, mask: u64) -> bool {
        match self.latch.load(Relaxed) & mask {
            0 => true,
            BEFORE_COUNT => self.first.take(FirstPass::USED),
            _ => false,
        }
    }

    pub(crate) fn before_count(&self) -> bool {
        self.hold.follows() && self.latch.load(Relaxed) & BEFORE_COUNT != 0
    }

    pub(super) fn waiting_for_count(&self) -> bool {
        self.before_count() && self.first.0.load(SeqCst) != 0
    }

    pub(crate) fn pass_first(&self) -> bool {
        !self.before_count() || self.first.take(FirstPass::USED)
    }

    pub(crate) fn took_first_turn(&self) {
        if self.hold.follows() {
            self.first.finish(self.number, true);
        }
    }

    /// Says whether a ticket of the admission waits for the model: the
    /// word a request of a held band reads first ([`Self::open`]).
    pub(crate) fn waits(&self, any: bool) {
        if any {
            self.latch.fetch_or(WAITS, SeqCst);
        } else {
            self.latch.fetch_and(!WAITS, SeqCst);
        }
    }

    pub(crate) fn unstaffed(&self) -> bool {
        self.unstaffed_on(FIRST | DECODES)
    }

    pub(crate) fn unstaffed_on(&self, road: u8) -> bool {
        let required = road & self.filtered_pools;
        self.members.iter().enumerate().any(|(pool, members)| {
            required & (1 << pool) != 0 && members.load(Relaxed) & !UNLISTED == 1
        })
    }

    /// Whether no list of a pool the load limits read stands, said once: the
    /// host dropped the list that was asked, and no request was judged
    /// over the next one yet. So it is where no request asked the load limits
    /// at all: a ticket that waits across a pushed document stands on
    /// the later document's load limits, which no request was judged over.
    /// Such a pool's load limits count no worker, and a request alone asks a
    /// list. The word is taken at its read, and the next whole pass of
    /// the load limits says it again while it holds: the file of tickets gives
    /// one ticket its turn by it, whose request has the list asked.
    ///
    /// The word is a pair's two pools': a load limit of the encoders
    /// counts no sends, so their pool says it to nobody.
    pub(crate) fn unlisted(&self) -> bool {
        let mut said = false;
        for (pool, members) in self.members.iter().enumerate() {
            if self.queue_pools & (1 << pool) == 0 {
                continue;
            }
            if members.load(Relaxed) & UNLISTED != 0 {
                said |= members.fetch_and(!UNLISTED, Relaxed) & UNLISTED != 0;
            }
        }
        said
    }

    pub(crate) const fn number(&self) -> u64 {
        self.number
    }

    pub(crate) const fn prices_sends(&self) -> bool {
        self.queue_pools != 0
    }

    /// The turn is counted before it is judged, so two tickets woken together never take the one
    /// worker with room; a failed turn sets the latch from the counts as they stand, never blind.
    pub(crate) fn book(&self, part: impl Booked, pools: u8) -> bool {
        let level = part.level();
        let enforced = self.enforced_queue_pools();
        let on = pools & enforced & (FIRST | DECODES);
        let mut stands = true;
        for (pool, room) in self.pools.iter().enumerate() {
            let bit = 1 << pool;
            if enforced & bit == 0 {
                continue;
            }
            let out = if on & bit == 0 {
                room.turns_out.load(SeqCst)
            } else {
                room.turns_out.fetch_add(1, SeqCst)
            };
            #[cfg(test)]
            super::tests::run_the_set_step();
            let unbooking = self.unbooking_closed();
            let free = room.free.get(level).map_or(0, |free| free.load(SeqCst));
            stands &= !unbooking && i64::from(free) > i64::from(out);
        }
        if stands && self.before_count() {
            stands = self.first.take(self.number);
        }
        for (pool, room) in self.pools.iter().enumerate() {
            if on & (1 << pool) == 0 {
                continue;
            }
            if stands {
                self.close(pool);
            } else {
                room.turns_out.fetch_sub(1, SeqCst);
            }
        }
        if !stands {
            self.latched();
        }
        stands
    }

    #[inline(never)]
    pub(crate) fn candidate(&self, part: impl Booked) -> bool {
        if self.waiting_for_count() {
            return false;
        }
        let level = part.level();
        let enforced = self.enforced_queue_pools();
        self.pools.iter().enumerate().all(|(pool, room)| {
            if enforced & (1 << pool) == 0 {
                return true;
            }
            let out = room.turns_out.load(SeqCst);
            if self.unbooking_closed() {
                return false;
            }
            let free = room.free.get(level).map_or(0, |free| free.load(SeqCst));
            i64::from(free) > i64::from(out)
        })
    }

    /// Ends a turn on the pools of `pools`: the request's placing call
    /// picked its workers, or gave the request up. Where a level stands
    /// closed the latch is set by the counts again ([`Self::latched`]),
    /// and an order that waits is owed a wake ([`Self::owe`]): its next
    /// ticket may take the turn.
    pub(crate) fn unbook(&self, pools: u8) {
        if self.unbook_quiet(pools) {
            self.owe();
        }
    }

    /// [`Self::unbook`] without setting the shared `owes` flag. Returns whether a turn was released.
    pub(crate) fn unbook_quiet(&self, pools: u8) -> bool {
        if self.hold.follows() {
            self.first.finish(self.number, false);
        }
        let on = pools & self.enforced_queue_pools() & (FIRST | DECODES);
        if on == 0 {
            return false;
        }
        for (pool, room) in self.pools.iter().enumerate() {
            if on & (1 << pool) != 0 {
                room.turns_out.fetch_sub(1, SeqCst);
            }
        }
        if self.latch.load(SeqCst) & self.hold.entries.every_level() != 0 {
            self.latched();
        }
        true
    }

    #[inline(always)]
    pub(crate) fn has_waiters(&self) -> bool {
        self.latch.load(SeqCst) & WAITS != 0
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Measure {
    pub(crate) room: f64,
    pub(crate) request_room: f64,
    pub(crate) whole: f64,
    pub(crate) request: f64,
    pub(crate) token: f64,
    pub(crate) uncached: f64,
    pub(crate) request_terms: RequestTerms,
    pub(crate) pool: u8,
}

impl Measure {
    pub(crate) const NONE: Self = Self {
        room: 0.0,
        request_room: f64::INFINITY,
        whole: 0.0,
        request: 0.0,
        token: 0.0,
        uncached: 0.0,
        request_terms: RequestTerms {
            prompt: 0.0,
            output: 0.0,
        },
        pool: 0,
    };

    pub(crate) const FULL: Self = Self {
        pool: u8::MAX,
        ..Self::NONE
    };

    /// What a sum of the judgment may be off by, as a share of the whole ceiling and the part: far
    /// over what its additions round by, far under any part.
    const ROUNDING: f64 = 1e-9;

    #[inline(always)]
    pub(crate) fn full(&self) -> bool {
        self.pool != 0 && (self.room <= 0.0 || self.request_room <= 0.0)
    }

    /// None where the part cannot fit there; a part within a rounding of either bound leaves none
    /// where it fits.
    #[inline(always)]
    pub(crate) fn left_by(&self, part: Part, pools: u8) -> Option<f64> {
        let mut req_left = f64::INFINITY;
        let asked = if pools & self.pool == 0 {
            req_left = self.request_room;
            0.0
        } else {
            let p = Left(part).whole();
            let req = self.request_terms.load_of(part.tokens, p.output);
            if req >= self.request_room {
                return None;
            }
            if self.request_terms.any() {
                req_left = self.request_room - req;
            }
            let whole = self.request + f64::from(p.tokens) * self.token;
            whole + f64::from(p.uncached) * self.uncached
        };
        if self.room.is_infinite() {
            return Some(req_left.min(self.request_room));
        }
        let left = self.room - asked;
        let req_score = self.request_terms.any().then_some(req_left);
        if left >= 0.0 && asked <= self.whole {
            return Some(req_score.unwrap_or(left));
        }
        let rounding = Self::ROUNDING * (self.whole + asked);
        (-left <= rounding || asked > self.whole - rounding).then_some(req_score.unwrap_or(0.0))
    }
}

pub(crate) trait Booked: Copy {
    fn whole(self) -> Part;

    #[inline(always)]
    fn level(self) -> usize {
        0
    }
}

type Row = [f64; RULES];
type Best = (f64, usize, f64, f64);
const FRONTIER_CAP: usize = 8;
const FRONTIER_WORKERS: usize = 64;

#[derive(Debug, Default)]
struct SlotHeap {
    heap: Vec<(u64, u32)>,
    pos: Vec<u32>,
}

impl SlotHeap {
    fn reserve_slot(&mut self, slot: usize) {
        if slot >= self.pos.len() {
            self.pos.resize(slot + 1, NO_SLOT);
        }
        if self.heap.capacity() < self.pos.len() {
            self.heap.reserve(self.pos.len() - self.heap.len());
        }
    }

    fn swap(&mut self, a: usize, b: usize) {
        self.heap.swap(a, b);
        self.pos[self.heap[a].1 as usize] = a as u32;
        self.pos[self.heap[b].1 as usize] = b as u32;
    }

    fn sift_up(&mut self, mut i: usize) {
        while i > 0 && self.heap[i] > self.heap[(i - 1) >> 1] {
            let p = (i - 1) >> 1;
            self.swap(i, p);
            i = p;
        }
    }

    fn sift_down(&mut self, mut i: usize) {
        let n = self.heap.len();
        while (i << 1) + 1 < n {
            let l = (i << 1) + 1;
            let best = if l + 1 < n && self.heap[l + 1] > self.heap[l] {
                l + 1
            } else {
                l
            };
            if self.heap[i] >= self.heap[best] {
                break;
            }
            self.swap(i, best);
            i = best;
        }
    }

    fn set(&mut self, slot: u32, key: u64) {
        let p = self.pos[slot as usize];
        if p == NO_SLOT {
            let at = self.heap.len();
            self.heap.push((key, slot));
            self.pos[slot as usize] = at as u32;
            self.sift_up(at);
        } else {
            let (at, old) = (p as usize, self.heap[p as usize].0);
            self.heap[at].0 = key;
            if key > old {
                self.sift_up(at);
            } else if key < old {
                self.sift_down(at);
            }
        }
    }

    fn remove(&mut self, slot: u32) {
        let Some(entry) = self.pos.get_mut(slot as usize) else {
            return;
        };
        let p = replace(entry, NO_SLOT);
        let Some(last) = (p != NO_SLOT).then(|| self.heap.pop()).flatten() else {
            return;
        };
        let at = p as usize;
        if at < self.heap.len() {
            let old = replace(&mut self.heap[at], last);
            self.pos[last.1 as usize] = p;
            if last > old {
                self.sift_up(at);
            } else if last < old {
                self.sift_down(at);
            }
        }
    }
}

#[inline(always)]
fn dom_key(rq: &Row, slot: u32) -> (u64, u64, u32) {
    (rq[0].to_bits(), rq[1].to_bits(), slot)
}

#[derive(Clone, Copy, Debug)]
struct DomNode {
    left: u32,
    right: u32,
    height: u8,
    present: bool,
    rq: Row,
    sub_max: Row,
}

impl Default for DomNode {
    fn default() -> Self {
        Self {
            left: NO_SLOT,
            right: NO_SLOT,
            height: 0,
            present: false,
            rq: [0.0; RULES],
            sub_max: [0.0; RULES],
        }
    }
}

#[derive(Debug)]
struct DomTree {
    root: u32,
    nodes: Vec<DomNode>,
}

impl Default for DomTree {
    fn default() -> Self {
        Self {
            root: NO_SLOT,
            nodes: Vec::new(),
        }
    }
}

impl DomTree {
    fn reserve_slot(&mut self, slot: usize) {
        if slot >= self.nodes.len() {
            self.nodes.resize(slot + 1, DomNode::default());
        }
    }

    #[inline(always)]
    fn h(&self, n: u32) -> u8 {
        if n == NO_SLOT {
            0
        } else {
            self.nodes[n as usize].height
        }
    }

    fn pull(&mut self, n: u32, rc: usize) {
        let (l, r, mut sm) = {
            let node = &self.nodes[n as usize];
            (node.left, node.right, node.rq)
        };
        let mut lh = 0;
        if l != NO_SLOT {
            let ln = &self.nodes[l as usize];
            lh = ln.height;
            for (dst, &v) in sm.iter_mut().zip(&ln.sub_max).take(rc) {
                if v > *dst {
                    *dst = v;
                }
            }
        }
        let mut rh = 0;
        if r != NO_SLOT {
            let rn = &self.nodes[r as usize];
            rh = rn.height;
            for (dst, &v) in sm.iter_mut().zip(&rn.sub_max).take(rc) {
                if v > *dst {
                    *dst = v;
                }
            }
        }
        let node = &mut self.nodes[n as usize];
        node.height = lh.max(rh) + 1;
        node.sub_max = sm;
    }

    fn rot_left(&mut self, x: u32, rc: usize) -> u32 {
        let y = self.nodes[x as usize].right;
        let mid = self.nodes[y as usize].left;
        self.nodes[y as usize].left = x;
        self.nodes[x as usize].right = mid;
        self.pull(x, rc);
        self.pull(y, rc);
        y
    }

    fn rot_right(&mut self, y: u32, rc: usize) -> u32 {
        let x = self.nodes[y as usize].left;
        let mid = self.nodes[x as usize].right;
        self.nodes[x as usize].right = y;
        self.nodes[y as usize].left = mid;
        self.pull(y, rc);
        self.pull(x, rc);
        x
    }

    fn balance(&mut self, n: u32, rc: usize) -> u32 {
        self.pull(n, rc);
        let (l, r) = (self.nodes[n as usize].left, self.nodes[n as usize].right);
        let bf = i16::from(self.h(l)) - i16::from(self.h(r));
        if bf > 1 {
            let (ll, lr) = (self.nodes[l as usize].left, self.nodes[l as usize].right);
            if self.h(lr) > self.h(ll) {
                let nl = self.rot_left(l, rc);
                self.nodes[n as usize].left = nl;
            }
            return self.rot_right(n, rc);
        }
        if bf < -1 {
            let (rl, rr) = (self.nodes[r as usize].left, self.nodes[r as usize].right);
            if self.h(rl) > self.h(rr) {
                let nr = self.rot_right(r, rc);
                self.nodes[n as usize].right = nr;
            }
            return self.rot_left(n, rc);
        }
        n
    }

    fn insert_at(&mut self, cur: u32, slot: u32, key: (u64, u64, u32), rc: usize) -> u32 {
        if cur == NO_SLOT {
            return slot;
        }
        let cur_key = dom_key(&self.nodes[cur as usize].rq, cur);
        if key < cur_key {
            let nl = self.insert_at(self.nodes[cur as usize].left, slot, key, rc);
            self.nodes[cur as usize].left = nl;
        } else {
            let nr = self.insert_at(self.nodes[cur as usize].right, slot, key, rc);
            self.nodes[cur as usize].right = nr;
        }
        self.balance(cur, rc)
    }

    fn take_min(&mut self, cur: u32, rc: usize) -> (u32, u32) {
        let l = self.nodes[cur as usize].left;
        if l == NO_SLOT {
            let r = self.nodes[cur as usize].right;
            self.nodes[cur as usize].right = NO_SLOT;
            return (cur, r);
        }
        let (min, nl) = self.take_min(l, rc);
        self.nodes[cur as usize].left = nl;
        (min, self.balance(cur, rc))
    }

    fn remove_at(&mut self, cur: u32, key: (u64, u64, u32), rc: usize) -> u32 {
        if cur == NO_SLOT {
            return NO_SLOT;
        }
        let cur_key = dom_key(&self.nodes[cur as usize].rq, cur);
        if key < cur_key {
            let nl = self.remove_at(self.nodes[cur as usize].left, key, rc);
            self.nodes[cur as usize].left = nl;
            return self.balance(cur, rc);
        }
        if key > cur_key {
            let nr = self.remove_at(self.nodes[cur as usize].right, key, rc);
            self.nodes[cur as usize].right = nr;
            return self.balance(cur, rc);
        }
        let (l, r) = (
            self.nodes[cur as usize].left,
            self.nodes[cur as usize].right,
        );
        self.nodes[cur as usize].left = NO_SLOT;
        self.nodes[cur as usize].right = NO_SLOT;
        if l == NO_SLOT {
            return r;
        }
        if r == NO_SLOT {
            return l;
        }
        let (succ, nr) = self.take_min(r, rc);
        self.nodes[succ as usize].left = l;
        self.nodes[succ as usize].right = nr;
        self.balance(succ, rc)
    }

    fn set(&mut self, slot: u32, rq: Row, rc: usize) {
        self.remove(slot, rc);
        let node = &mut self.nodes[slot as usize];
        node.left = NO_SLOT;
        node.right = NO_SLOT;
        node.height = 1;
        node.present = true;
        node.rq = rq;
        node.sub_max = rq;
        self.root = self.insert_at(self.root, slot, dom_key(&rq, slot), rc);
    }

    fn remove(&mut self, slot: u32, rc: usize) {
        let Some(node) = self.nodes.get(slot as usize) else {
            return;
        };
        if !node.present {
            return;
        }
        let key = dom_key(&node.rq, slot);
        self.root = self.remove_at(self.root, key, rc);
        let node = &mut self.nodes[slot as usize];
        node.present = false;
        node.height = 0;
    }

    fn max_x_with_y_gt(&self, min_y: f64) -> Option<Row> {
        let mut cur = self.root;
        while cur != NO_SLOT {
            let n = &self.nodes[cur as usize];
            if n.sub_max[1] <= min_y {
                return None;
            }
            if n.right != NO_SLOT && self.nodes[n.right as usize].sub_max[1] > min_y {
                cur = n.right;
            } else if n.rq[1] > min_y {
                return Some(n.rq);
            } else {
                cur = n.left;
            }
        }
        None
    }

    fn frontier_2d(&self, pts: &mut [Row; FRONTIER_CAP]) -> (usize, bool) {
        let mut len = 0;
        let mut min_y = f64::NEG_INFINITY;
        while let Some(rq) = self.max_x_with_y_gt(min_y) {
            if len == FRONTIER_CAP {
                return (len, false);
            }
            pts[len] = rq;
            len += 1;
            min_y = rq[1];
        }
        (len, true)
    }

    fn fits_2d(&self, a0: f64, a1: f64) -> bool {
        let mut cur = self.root;
        while cur != NO_SLOT {
            let n = &self.nodes[cur as usize];
            if !(a0 < n.sub_max[0] && a1 < n.sub_max[1]) {
                return false;
            }
            if a0 < n.rq[0] {
                if a1 < n.rq[1]
                    || (n.right != NO_SLOT && a1 < self.nodes[n.right as usize].sub_max[1])
                {
                    return true;
                }
                cur = n.left;
            } else {
                cur = n.right;
            }
        }
        false
    }
}

#[derive(Clone, Copy, Debug)]
struct EnvSeg {
    x0: f64,
    x1: f64,
    m: f64,
    c: f64,
    res: f64,
    room: f64,
    /// How far the line of a worker this segment stands for can pass the segment's own line.
    err: f64,
    row_sig: u64,
    slots: [u32; RULES],
    slots_len: u8,
    rule: u8,
    tied: bool,
    overflow: bool,
}

impl EnvSeg {
    #[inline(always)]
    fn single(
        (x0, x1): (f64, f64),
        (m, c, res, room): (f64, f64, f64, f64),
        (slot, rule, tied, row_sig): (u32, u8, bool, u64),
    ) -> Self {
        let mut slots = [NO_SLOT; RULES];
        slots[0] = slot;
        Self {
            x0,
            x1,
            m,
            c,
            res,
            room,
            err: 0.0,
            row_sig,
            slots,
            slots_len: 1,
            rule,
            tied,
            overflow: false,
        }
    }

    #[inline(always)]
    fn witnesses(&self) -> &[u32] {
        &self.slots[..usize::from(self.slots_len)]
    }

    #[inline(always)]
    fn is_ambiguous(&self) -> bool {
        self.tied || self.slots_len > 1 || self.overflow
    }

    #[inline(always)]
    fn same_geometry(&self, other: &Self) -> bool {
        self.m.to_bits() == other.m.to_bits()
            && self.c.to_bits() == other.c.to_bits()
            && self.res.to_bits() == other.res.to_bits()
            && self.room.to_bits() == other.room.to_bits()
            && self.err.to_bits() == other.err.to_bits()
            && self.row_sig == other.row_sig
            && self.rule == other.rule
            && self.tied == other.tied
            && self.overflow == other.overflow
            && self.witnesses() == other.witnesses()
    }

    #[inline(always)]
    fn same(&self, other: &Self) -> bool {
        self.x0.to_bits() == other.x0.to_bits()
            && self.x1.to_bits() == other.x1.to_bits()
            && self.same_geometry(other)
    }
}

#[inline(always)]
fn active_row_sig(rq: &Row, on: u8, rc: usize) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    for (r, &val) in rq.iter().enumerate().take(rc) {
        if on & (1 << r) != 0 {
            h ^= val.to_bits().wrapping_add(r as u64);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

#[inline(always)]
fn row_dom(a: &Row, b: &Row, on: u8, rc: usize) -> bool {
    (0..rc).all(|r| on & (1 << r) == 0 || a[r] >= b[r])
}

#[inline(always)]
fn same_env(a: &[EnvSeg], b: &[EnvSeg]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.same(y))
}

#[inline(always)]
fn pos_div(num: f64, den: f64) -> f64 {
    let q = num / den;
    if q == 0.0 && num > 0.0 {
        f64::from_bits(1)
    } else {
        q
    }
}

#[inline(always)]
fn strict_upper_x(room: f64, a: f64) -> f64 {
    if room <= 0.0 || room.is_nan() {
        return 0.0;
    }
    const LIMIT: u64 = u32::MAX as u64 + 1;
    let q = room / a;
    if !q.is_finite() || q >= (LIMIT as f64) + 2.0 {
        return f64::INFINITY;
    }
    let mut p = if q <= 0.0 {
        0_u64
    } else {
        (q.floor() as u64).min(LIMIT)
    };
    while p > 0 && ((p - 1) as f64) * a >= room {
        p -= 1;
    }
    while p < LIMIT && (p as f64) * a < room {
        p += 1;
    }
    if p == LIMIT {
        f64::INFINITY
    } else {
        p as f64
    }
}

#[inline(always)]
fn eval_hi(x: f64, hi: f64) -> f64 {
    if hi.is_finite() {
        hi
    } else {
        f64::from(u32::MAX).max(x)
    }
}

#[inline(always)]
fn line_tol((c1, m1): (f64, f64), (c2, m2): (f64, f64), x: f64) -> f64 {
    let mag = c1.max(c2) + m1.max(m2) * x;
    (64.0 * f64::EPSILON * mag).max(f64::MIN_POSITIVE)
}

#[inline(always)]
fn env_tol(sa: EnvSeg, sb: EnvSeg, x: f64) -> f64 {
    line_tol((sa.c, sa.m), (sb.c, sb.m), x)
}

fn build_worker_env(
    slot: u32,
    rq: &Row,
    (terms, on, rc): (&[RequestTerms; RULES], u8, usize),
    out: &mut Vec<EnvSeg>,
) {
    out.clear();
    if rq
        .iter()
        .enumerate()
        .take(rc)
        .any(|(r, &room)| on & (1 << r) != 0 && room == 0.0)
    {
        return;
    }
    let mut p_max = f64::INFINITY;
    let mut lines = [(0.0_f64, 0.0_f64, 0.0_f64, 0_u8, 0.0_f64); RULES];
    let mut n = 0_usize;
    for (r, (&term, &room)) in terms.iter().zip(rq).enumerate().take(rc) {
        if on & (1 << r) == 0 || !room.is_finite() {
            continue;
        }
        let (a, b) = (term.prompt, term.output);
        if a > 0.0 {
            p_max = p_max.min(strict_upper_x(room, a));
        }
        if b > 0.0 {
            let c = pos_div(room, b);
            if c.is_finite() {
                let res = (-c).mul_add(b, room) / b;
                lines[n] = (a / b, c, res, r as u8, room);
                n += 1;
            }
        }
    }
    if p_max == 0.0 {
        return;
    }
    if n == 0 {
        out.push(EnvSeg::single(
            (0.0, p_max),
            (0.0, f64::INFINITY, 0.0, f64::INFINITY),
            (slot, u8::MAX, false, 0),
        ));
        return;
    }
    lines[..n].sort_unstable_by(|a, b| {
        a.0.total_cmp(&b.0)
            .then_with(|| a.1.total_cmp(&b.1))
            .then_with(|| a.2.total_cmp(&b.2))
    });
    let mut stack = [(0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, 0_u8, 0.0_f64); RULES];
    let mut top = 0_usize;
    for &(m, c, res, rule, room) in &lines[..n] {
        let mut x = 0.0;
        while top > 0 {
            let (tx, tm, tc, ..) = stack[top - 1];
            if m == tm {
                x = f64::INFINITY;
                break;
            }
            let xi = (c - tc) / (m - tm);
            if xi <= tx {
                top -= 1;
            } else {
                x = xi;
                break;
            }
        }
        if x < p_max {
            stack[top] = (x, m, c, res, rule, room);
            top += 1;
        }
    }
    for (i, &(x0, m, c, res, rule, room)) in stack[..top].iter().enumerate() {
        let x1 = if i + 1 < top { stack[i + 1].0 } else { p_max };
        if x0 < x1 {
            // A prompt is whole: ties count at the segment's first and last whole prompt only.
            let first = x0.ceil();
            let last = (x1.ceil() - 1.0).min(eval_hi(x0, x1)).max(first);
            let tied = lines[..n].iter().any(|&(om, oc, _, orule, _)| {
                let near = |x: f64| (oc - om * x) - (c - m * x) <= line_tol((c, m), (oc, om), x);
                orule != rule && (near(first) || near(last))
            });
            let seg_sig = if tied { active_row_sig(rq, on, rc) } else { 0 };
            out.push(EnvSeg::single(
                (x0, x1),
                (m, c, res, room),
                (slot, rule, tied, seg_sig),
            ));
        }
    }
}

fn push_seg(dst: &mut Vec<EnvSeg>, seg: EnvSeg) {
    if seg.x0 < seg.x1 {
        if let Some(prev) = dst
            .last_mut()
            .filter(|p| p.x1 == seg.x0 && p.same_geometry(&seg))
        {
            prev.x1 = seg.x1;
            return;
        }
        dst.push(seg);
    }
}

fn merge_witnesses(
    mut win: EnvSeg,
    other: EnvSeg,
    rows: &[Option<(u64, Row, Row)>],
    (on, rc): (u8, usize),
) -> EnvSeg {
    win.tied |= other.tied;
    win.overflow |= other.overflow;
    win.err = win.err.max(other.err);
    let row_of = |slot: u32| {
        rows.get(slot as usize)
            .and_then(|r| *r)
            .map(|(_, rq, _)| rq)
    };
    for &s in other.witnesses() {
        let len = usize::from(win.slots_len);
        if win.slots[..len].contains(&s) {
            continue;
        }
        let Some(rq_s) = row_of(s) else {
            continue;
        };
        if win.slots[..len]
            .iter()
            .any(|&w| row_of(w).is_some_and(|rq_w| row_dom(&rq_w, &rq_s, on, rc)))
        {
            continue;
        }
        let mut keep = 0_usize;
        for idx in 0..len {
            let w = win.slots[idx];
            // The first slot owns the segment's line, so it stays where `s` dominates it.
            if idx == 0 || !row_of(w).is_some_and(|rq_w| row_dom(&rq_s, &rq_w, on, rc)) {
                win.slots[keep] = w;
                keep += 1;
            }
        }
        for slot in &mut win.slots[keep..len] {
            *slot = NO_SLOT;
        }
        win.slots_len = keep as u8;
        if keep < RULES {
            win.slots[keep] = s;
            win.slots_len = (keep + 1) as u8;
        } else {
            win.overflow = true;
        }
    }
    win.row_sig = if win.is_ambiguous() {
        let mut sig = 0_u64;
        for &s in win.witnesses() {
            if let Some(rq) = row_of(s) {
                sig = sig.rotate_left(7) ^ active_row_sig(&rq, on, rc);
            }
        }
        sig
    } else {
        0
    };
    win
}

#[inline(always)]
fn pick_parallel_winner(a: EnvSeg, b: EnvSeg) -> (EnvSeg, EnvSeg) {
    let a_wins = if a.c.is_infinite() || b.c.is_infinite() {
        a.c.is_infinite() && (!b.c.is_infinite() || a.x1 >= b.x1)
    } else if a.rule == b.rule && a.rule != u8::MAX && a.room != b.room {
        a.room > b.room
    } else if a.c != b.c {
        a.c > b.c
    } else if a.res != b.res {
        a.res > b.res
    } else if a.tied != b.tied {
        !a.tied
    } else {
        a.x1 >= b.x1
    };
    if a_wins {
        (a, b)
    } else {
        (b, a)
    }
}

#[inline(always)]
fn combine_parallel(
    sa: EnvSeg,
    sb: EnvSeg,
    (x, hi): (f64, f64),
    rows: &[Option<(u64, Row, Row)>],
    cfg: (u8, usize),
) -> EnvSeg {
    if sa.c.is_infinite() || sb.c.is_infinite() {
        return pick_parallel_winner(sa, sb).0;
    }
    let tol = env_tol(sa, sb, eval_hi(x, hi)) + sa.err.max(sb.err);
    let (amb_a, amb_b) = (sa.is_ambiguous(), sb.is_ambiguous());
    if sa.err.max(sb.err) > 0.0 && (sa.c - sb.c).abs() <= 2.0 * tol {
        let (w, other) = pick_parallel_winner(sa, sb);
        return merge_witnesses(w, other, rows, cfg);
    }
    if sa.rule == sb.rule && sa.rule != u8::MAX {
        if sa.room > sb.room {
            return if (!amb_a && !amb_b) || (sa.c - sb.c) > 2.0 * tol {
                sa
            } else {
                merge_witnesses(sa, sb, rows, cfg)
            };
        }
        if sb.room > sa.room {
            return if (!amb_a && !amb_b) || (sb.c - sa.c) > 2.0 * tol {
                sb
            } else {
                merge_witnesses(sb, sa, rows, cfg)
            };
        }
        if !amb_a && !amb_b {
            return if sa.x1 >= sb.x1 { sa } else { sb };
        }
        if !amb_a && sb.tied && sb.slots_len == 1 && !sb.overflow {
            return sa;
        }
        if !amb_b && sa.tied && sa.slots_len == 1 && !sa.overflow {
            return sb;
        }
        let (w, other) = pick_parallel_winner(sa, sb);
        return merge_witnesses(w, other, rows, cfg);
    }
    let t_scale = if amb_a || amb_b { 2.0 } else { 1.0 };
    if sa.c - sb.c > t_scale * tol {
        return sa;
    }
    if sb.c - sa.c > t_scale * tol {
        return sb;
    }
    let (w, other) = pick_parallel_winner(sa, sb);
    merge_witnesses(w, other, rows, cfg)
}

fn merge_env(
    a: &[EnvSeg],
    b: &[EnvSeg],
    dst: &mut Vec<EnvSeg>,
    rows: &[Option<(u64, Row, Row)>],
    cfg: (u8, usize),
) {
    dst.clear();
    if a.is_empty() {
        dst.extend_from_slice(b);
        return;
    }
    if b.is_empty() {
        dst.extend_from_slice(a);
        return;
    }
    let (mut i, mut j, mut x) = (0_usize, 0_usize, 0.0_f64);
    while i < a.len() || j < b.len() {
        while i < a.len() && a[i].x1 <= x {
            i += 1;
        }
        while j < b.len() && b[j].x1 <= x {
            j += 1;
        }
        match (a.get(i).copied(), b.get(j).copied()) {
            (None, None) => break,
            (Some(sa), None) => {
                push_seg(dst, EnvSeg { x0: x, ..sa });
                x = sa.x1;
                i += 1;
            }
            (None, Some(sb)) => {
                push_seg(dst, EnvSeg { x0: x, ..sb });
                x = sb.x1;
                j += 1;
            }
            (Some(sa), Some(sb)) => {
                let hi = sa.x1.min(sb.x1);
                if x < hi {
                    if sa.c.is_infinite() || sb.c.is_infinite() || sa.m == sb.m {
                        let w = combine_parallel(sa, sb, (x, hi), rows, cfg);
                        push_seg(dst, EnvSeg { x0: x, x1: hi, ..w });
                    } else {
                        let hi_e = eval_hi(x, hi);
                        let (ya0, yb0) = (sa.c - sa.m * x, sb.c - sb.m * x);
                        let (ya1, yb1) = (sa.c - sa.m * hi_e, sb.c - sb.m * hi_e);
                        let scale = if sa.is_ambiguous() || sb.is_ambiguous() {
                            2.0
                        } else {
                            1.0
                        };
                        let tol = |p: f64| scale * env_tol(sa, sb, p) + sa.err.max(sb.err);
                        let (t0, t1) = (tol(x), tol(hi_e));
                        // `other`'s line passes `win`'s between `x0` and `x1` by at most `over`.
                        let join = |win: EnvSeg, other: EnvSeg, (x0, x1): (f64, f64)| {
                            let past = |p: f64| {
                                (other.c - other.m * p) - (win.c - win.m * p)
                                    + env_tol(win, other, p)
                            };
                            let over = past(x0).max(past(x1)).max(0.0);
                            let mut seg = merge_witnesses(win, other, rows, cfg);
                            seg.err = seg.err.max(other.err + over);
                            seg
                        };
                        if ya0 - yb0 > t0 && ya1 - yb1 > t1 {
                            push_seg(
                                dst,
                                EnvSeg {
                                    x0: x,
                                    x1: hi,
                                    ..sa
                                },
                            );
                        } else if yb0 - ya0 > t0 && yb1 - ya1 > t1 {
                            push_seg(
                                dst,
                                EnvSeg {
                                    x0: x,
                                    x1: hi,
                                    ..sb
                                },
                            );
                        } else if (ya0 - yb0).abs() <= t0 && (ya1 - yb1).abs() <= t1 {
                            let (w, other) = pick_parallel_winner(sa, sb);
                            let merged = join(w, other, (x, hi_e));
                            push_seg(
                                dst,
                                EnvSeg {
                                    x0: x,
                                    x1: hi,
                                    ..merged
                                },
                            );
                        } else {
                            let xc = (sa.c - sb.c) / (sa.m - sb.m);
                            let (steep, flat) = if sa.m > sb.m { (sa, sb) } else { (sb, sa) };
                            if x < xc && xc < hi {
                                // A whole prompt beside the crossing can go to either line's workers.
                                let near = |p: f64| {
                                    let gap = (steep.c - steep.m * p) - (flat.c - flat.m * p);
                                    gap.abs() <= tol(p)
                                };
                                let sides = [
                                    (x, xc, steep, flat, xc.ceil() - 1.0),
                                    (xc, hi, flat, steep, xc.ceil()),
                                ];
                                for (x0, x1, own, other, at) in sides {
                                    let seg = if x0 <= at && at < x1 && near(at) {
                                        join(own, other, (x0, x1.min(hi_e)))
                                    } else {
                                        own
                                    };
                                    push_seg(dst, EnvSeg { x0, x1, ..seg });
                                }
                            } else if xc <= x {
                                let w = if (ya0 - yb0).abs() <= t0 {
                                    join(flat, steep, (x, hi_e))
                                } else {
                                    flat
                                };
                                push_seg(dst, EnvSeg { x0: x, x1: hi, ..w });
                            } else {
                                let w = if (ya1 - yb1).abs() <= t1 {
                                    join(steep, flat, (x, hi_e))
                                } else {
                                    steep
                                };
                                push_seg(dst, EnvSeg { x0: x, x1: hi, ..w });
                            }
                        }
                    }
                }
                x = hi;
                if sa.x1 <= x {
                    i += 1;
                }
                if sb.x1 <= x {
                    j += 1;
                }
            }
        }
    }
}

fn merge_node(
    nodes: &mut [Vec<EnvSeg>],
    i: usize,
    rows: &[Option<(u64, Row, Row)>],
    cfg: (u8, usize),
) {
    let (parents, children) = nodes.split_at_mut(2 * i);
    merge_env(&children[0], &children[1], &mut parents[i], rows, cfg);
}

#[inline(always)]
fn merge_sub_max(sub_max: &mut [Row], i: usize, rc: usize) {
    for r in 0..rc {
        sub_max[i][r] = sub_max[2 * i][r].max(sub_max[2 * i + 1][r]);
    }
}

#[inline(always)]
fn is_continuous_junction(left: EnvSeg, right: EnvSeg) -> bool {
    if !left.c.is_finite() || !right.c.is_finite() || left.m == right.m {
        return false;
    }
    let x = left.x1;
    ((left.c - left.m * x) - (right.c - right.m * x)).abs() <= 4.0 * env_tol(left, right, x)
}

/// Tournament tree over worker slots maintaining the exact 2D `(prompt, output)` upper envelope
/// of feasible regions for `rc >= 3` request-metric rules.
#[derive(Debug, Default)]
struct EnvTree {
    cap: usize,
    nodes: Vec<Vec<EnvSeg>>,
    sub_max: Vec<Row>,
    leaf_dirty: Vec<bool>,
    node_dirty: Vec<bool>,
    dirty_leaves: Vec<u32>,
    cur: Vec<usize>,
    next: Vec<usize>,
    leaf_scratch: Vec<EnvSeg>,
    merge_scratch: Vec<EnvSeg>,
    #[cfg(test)]
    merge_count: usize,
    #[cfg(test)]
    overflow_checks: AtomicUsize,
}

impl EnvTree {
    fn reserve_slot(&mut self, slot: usize, rows: &[Option<(u64, Row, Row)>], cfg: (u8, usize)) {
        if slot < self.cap {
            return;
        }
        self.flush(rows, cfg);
        let old = self.cap;
        let new_cap = (slot + 1).next_power_of_two();
        self.nodes.resize_with(2 * new_cap, Vec::new);
        self.sub_max.resize(2 * new_cap, [0.0; RULES]);
        for i in 0..old {
            self.nodes.swap(old + i, new_cap + i);
            self.sub_max.swap(old + i, new_cap + i);
        }
        for node in &mut self.nodes[1..new_cap] {
            node.clear();
        }
        for row in &mut self.sub_max[1..new_cap] {
            *row = [0.0; RULES];
        }
        self.cap = new_cap;
        self.leaf_dirty.resize(new_cap, false);
        self.node_dirty.resize(new_cap, false);
        self.dirty_leaves
            .reserve(new_cap.saturating_sub(self.dirty_leaves.len()));
        self.cur.reserve(new_cap.saturating_sub(self.cur.len()));
        self.next.reserve(new_cap.saturating_sub(self.next.len()));
        self.leaf_scratch
            .reserve(RULES.saturating_sub(self.leaf_scratch.len()));
        self.merge_scratch
            .reserve(new_cap.saturating_sub(self.merge_scratch.len()));
        for i in (1..new_cap).rev() {
            merge_node(&mut self.nodes, i, rows, cfg);
            merge_sub_max(&mut self.sub_max, i, cfg.1);
        }
    }

    fn update_sub_max(&mut self, leaf: usize, rc: usize) {
        let mut p = leaf >> 1;
        while p > 0 {
            let mut changed = false;
            for r in 0..rc {
                let next = self.sub_max[2 * p][r].max(self.sub_max[2 * p + 1][r]);
                if next.to_bits() != self.sub_max[p][r].to_bits() {
                    self.sub_max[p][r] = next;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
            p >>= 1;
        }
    }

    fn mark_leaf(&mut self, slot: u32) {
        let idx = slot as usize;
        if !self.leaf_dirty[idx] {
            self.leaf_dirty[idx] = true;
            self.dirty_leaves.push(slot);
        }
    }

    fn set(&mut self, slot: u32, rq: &Row, rule_cfg: (&[RequestTerms; RULES], u8, usize)) {
        let leaf = self.cap + slot as usize;
        self.sub_max[leaf] = *rq;
        self.update_sub_max(leaf, rule_cfg.2);
        build_worker_env(slot, rq, rule_cfg, &mut self.leaf_scratch);
        if same_env(&self.nodes[leaf], &self.leaf_scratch) {
            return;
        }
        self.nodes[leaf].clear();
        self.nodes[leaf].extend_from_slice(&self.leaf_scratch);
        self.mark_leaf(slot);
    }

    fn remove(&mut self, slot: u32, rc: usize) {
        let idx = slot as usize;
        if idx >= self.cap {
            return;
        }
        let leaf = self.cap + idx;
        self.sub_max[leaf] = [0.0; RULES];
        self.update_sub_max(leaf, rc);
        if self.nodes[leaf].is_empty() {
            return;
        }
        self.nodes[leaf].clear();
        self.mark_leaf(slot);
    }

    fn flush(&mut self, rows: &[Option<(u64, Row, Row)>], cfg: (u8, usize)) {
        if self.dirty_leaves.is_empty() {
            return;
        }
        self.cur.clear();
        for slot in self.dirty_leaves.drain(..) {
            let idx = slot as usize;
            self.leaf_dirty[idx] = false;
            let p = (self.cap + idx) >> 1;
            if p > 0 && !self.node_dirty[p] {
                self.node_dirty[p] = true;
                self.cur.push(p);
            }
        }
        while !self.cur.is_empty() {
            self.next.clear();
            for &node in &self.cur {
                self.node_dirty[node] = false;
                merge_env(
                    &self.nodes[2 * node],
                    &self.nodes[2 * node + 1],
                    &mut self.merge_scratch,
                    rows,
                    cfg,
                );
                #[cfg(test)]
                {
                    self.merge_count += 1;
                }
                if same_env(&self.nodes[node], &self.merge_scratch) {
                    continue;
                }
                self.nodes[node].clear();
                self.nodes[node].extend_from_slice(&self.merge_scratch);
                let p = node >> 1;
                if p > 0 && !self.node_dirty[p] {
                    self.node_dirty[p] = true;
                    self.next.push(p);
                }
            }
            swap(&mut self.cur, &mut self.next);
        }
    }

    fn root_env(&self) -> &[EnvSeg] {
        self.nodes.get(1).map_or(&[], Vec::as_slice)
    }

    fn fits(
        &self,
        (p, o): (f64, f64),
        (asked, on, rc): (&Row, u8, usize),
        rows: &[Option<(u64, Row, Row)>],
    ) -> bool {
        if self.cap == 0 || self.root_env().is_empty() {
            return false;
        }
        self.fits_node(1, self.cap.trailing_zeros(), (p, o), (asked, on, rc), rows)
    }

    fn fits_node(
        &self,
        node: usize,
        height: u32,
        (p, o): (f64, f64),
        (asked, on, rc): (&Row, u8, usize),
        rows: &[Option<(u64, Row, Row)>],
    ) -> bool {
        if !(0..rc).all(|r| on & (1 << r) == 0 || asked[r] < self.sub_max[node][r]) {
            return false;
        }
        let env = &self.nodes[node];
        let Some(last) = env.last() else {
            return false;
        };
        if p >= last.x1 {
            return false;
        }
        let k = env.partition_point(|s| s.x0 <= p).saturating_sub(1);
        let p_tol = 64.0 * f64::EPSILON * p.max(1.0);
        let mut lo = k;
        while lo > 0
            && is_continuous_junction(env[lo - 1], env[lo])
            && (p - env[lo - 1].x1 <= p_tol
                || (env[lo - 1].m > env[k].m
                    && env[k].c.is_finite()
                    && ((env[k].c - env[k].m * p) - (env[lo - 1].c - env[lo - 1].m * p)).abs()
                        <= 2.0 * env_tol(env[lo - 1], env[k], p)))
        {
            lo -= 1;
        }
        let mut hi = k;
        while hi + 1 < env.len()
            && is_continuous_junction(env[hi], env[hi + 1])
            && (env[hi + 1].x0 - p <= p_tol
                || (env[k].m > env[hi + 1].m
                    && env[k].c.is_finite()
                    && ((env[k].c - env[k].m * p) - (env[hi + 1].c - env[hi + 1].m * p)).abs()
                        <= 2.0 * env_tol(env[k], env[hi + 1], p)))
        {
            hi += 1;
        }
        let mut need_descend = false;
        for seg in &env[lo..=hi] {
            for &slot in seg.witnesses() {
                #[cfg(test)]
                self.overflow_checks.fetch_add(1, Relaxed);
                if rows
                    .get(slot as usize)
                    .and_then(|r| *r)
                    .is_some_and(|(_, rq, _)| {
                        (0..rc).all(|r| on & (1 << r) == 0 || asked[r] < rq[r])
                    })
                {
                    return true;
                }
            }
            if seg.overflow {
                let under_bound = if seg.c.is_infinite() {
                    true
                } else {
                    let y = seg.c - seg.m * p;
                    let own = line_tol((seg.c, seg.m), (seg.c, seg.m), p);
                    let slack = seg.err + f64::from(2 * height + 4) * own;
                    o <= y + slack
                };
                need_descend |= under_bound;
            }
        }
        need_descend
            && node < self.cap
            && (self.fits_node(2 * node, height - 1, (p, o), (asked, on, rc), rows)
                || self.fits_node(2 * node + 1, height - 1, (p, o), (asked, on, rc), rows))
    }
}

#[derive(Clone, Copy, Debug)]
enum FitRead {
    Decided(bool),
    Overflow,
    MaskMismatch,
}

#[derive(Debug)]
pub(super) struct LevelSnap {
    seq: AtomicU64,
    pub(super) flags: AtomicU64,
    max_rq: [AtomicU64; RULES],
    best: [AtomicU64; 3],
    pts: Option<Box<[[AtomicU64; RULES]; FRONTIER_CAP]>>,
}

impl LevelSnap {
    fn new(rc: usize, init_on: u8) -> Self {
        let zeros = || std::array::from_fn(|_| AtomicU64::new(0));
        Self {
            seq: AtomicU64::new(0),
            flags: AtomicU64::new(
                (1 << 1) | (u64::from(u8::MAX) << 16) | (u64::from(init_on) << 24),
            ),
            max_rq: zeros(),
            best: std::array::from_fn(|_| AtomicU64::new(0)),
            pts: (rc >= 2).then(|| Box::new(std::array::from_fn(|_| zeros()))),
        }
    }

    fn write(
        &self,
        rc: usize,
        (usable, exact, on): (bool, bool, u8),
        max_rq: &Row,
        best: Option<Best>,
        (pts, pts_len): (&[Row; FRONTIER_CAP], usize),
    ) {
        let s = self.seq.load(Relaxed);
        self.seq.store(s.wrapping_add(1), Relaxed);
        fence(Release);
        let flags = u64::from(usable)
            | (u64::from(exact) << 1)
            | ((pts_len as u64) << 8)
            | (u64::from(best.map_or(u8::MAX, |b| b.1 as u8)) << 16)
            | (u64::from(on) << 24);
        self.flags.store(flags, Relaxed);
        for (dst, &val) in self.max_rq.iter().zip(max_rq).take(rc) {
            dst.store(val.to_bits(), Relaxed);
        }
        if let Some((ratio, _, req, whole)) = best {
            for (dst, val) in self.best.iter().zip([ratio, req, whole]) {
                dst.store(val.to_bits(), Relaxed);
            }
        }
        if let Some(dst) = self.pts.as_deref() {
            for (row_dst, row_src) in dst.iter().zip(pts).take(pts_len) {
                for (cell, &val) in row_dst.iter().zip(row_src).take(rc) {
                    cell.store(val.to_bits(), Relaxed);
                }
            }
        }
        self.seq.store(s.wrapping_add(2), Release);
    }

    fn read<T>(&self, f: impl Fn(&Self) -> T) -> T {
        loop {
            let s1 = self.seq.load(Acquire);
            if s1 & 1 != 0 {
                spin_loop();
                continue;
            }
            let out = f(self);
            fence(Acquire);
            if self.seq.load(Relaxed) == s1 {
                return out;
            }
        }
    }

    fn read_fits(&self, rc: usize, asked: &Row, on: u8) -> FitRead {
        let hit = |row: &[AtomicU64; RULES]| {
            (0..rc).all(|r| on & (1 << r) == 0 || asked[r] < f64::from_bits(row[r].load(Relaxed)))
        };
        let multi = on.count_ones() >= 2;
        self.read(|s| {
            let flags = s.flags.load(Relaxed);
            let snap_on = ((flags >> 24) & 0xff) as u8;
            if snap_on != on {
                return FitRead::MaskMismatch;
            }
            let (usable, exact) = (flags & 1 != 0, flags & 2 != 0);
            let len = (((flags >> 8) & 0xff) as usize).min(FRONTIER_CAP);
            if !usable || !hit(&s.max_rq) {
                return FitRead::Decided(false);
            }
            if !multi
                || s.pts
                    .as_deref()
                    .is_none_or(|pts| pts.iter().take(len).any(hit))
            {
                return FitRead::Decided(true);
            }
            if exact {
                FitRead::Decided(false)
            } else {
                FitRead::Overflow
            }
        })
    }

    fn read_measure(&self) -> (bool, Option<Best>) {
        self.read(|s| {
            let flags = s.flags.load(Relaxed);
            let at = ((flags >> 16) & 0xff) as usize;
            let best = (at != usize::from(u8::MAX)).then(|| {
                let [r, q, w] = s.best.each_ref().map(|b| f64::from_bits(b.load(Relaxed)));
                (r, at, q, w)
            });
            (flags & 1 != 0, best)
        })
    }
}

#[derive(Debug, Default)]
struct LevelState {
    rows: Vec<Option<(u64, Row, Row)>>,
    heaps: [SlotHeap; RULES],
    dom: DomTree,
    env: EnvTree,
}

#[derive(Debug)]
pub(super) struct RequestState {
    slots: Vec<Option<(u64, Arc<WorkerLoad>)>>,
    levels: Box<[LevelState]>,
    active_on: u8,
}

/// Per-pool request-room snapshot: published at the end of room-update batches off the arrival
/// path, lock-free dirty marks on pick/send/release, and mask-checked seqlock reads when clean.
#[derive(Debug)]
pub(super) struct RequestPool {
    rule_at: Box<[usize]>,
    rule_terms: [RequestTerms; RULES],
    dirty: Dirty,
    dirty_gen: AtomicU64,
    clean_gen: AtomicU64,
    active_on: AtomicU8,
    pub(super) snaps: Box<[LevelSnap]>,
    pub(super) inner: Mutex<RequestState>,
}

impl RequestPool {
    pub(super) fn new(levels: usize, rule_at: Box<[usize]>, rules: &[LoadLimitRule]) -> Box<Self> {
        let rc = rule_at.len();
        let init_on = if rc == 0 {
            0
        } else {
            ((1_u16 << rc) - 1) as u8
        };
        let mut rule_terms = [RequestTerms::default(); RULES];
        for (dst, &at) in rule_terms.iter_mut().zip(&rule_at) {
            *dst = rules[at].request_terms;
        }
        let st = RequestState {
            slots: Vec::new(),
            levels: (0..levels).map(|_| LevelState::default()).collect(),
            active_on: init_on,
        };
        Box::new(Self {
            rule_at,
            rule_terms,
            dirty: Dirty::new(),
            dirty_gen: AtomicU64::new(0),
            clean_gen: AtomicU64::new(0),
            active_on: AtomicU8::new(init_on),
            snaps: (0..levels).map(|_| LevelSnap::new(rc, init_on)).collect(),
            inner: Mutex::new(st),
        })
    }

    #[cfg(test)]
    pub(super) fn overflow_env_len(&self, level: usize) -> usize {
        self.inner
            .lock()
            .levels
            .get(level)
            .map_or(0, |lvl| lvl.env.root_env().len())
    }

    #[cfg(test)]
    pub(super) fn env_merge_count(&self, level: usize) -> usize {
        self.inner
            .lock()
            .levels
            .get(level)
            .map_or(0, |lvl| lvl.env.merge_count)
    }

    #[cfg(test)]
    pub(super) fn env_overflow_checks(&self, level: usize) -> usize {
        self.inner
            .lock()
            .levels
            .get(level)
            .map_or(0, |lvl| lvl.env.overflow_checks.load(Relaxed))
    }

    #[cfg(test)]
    pub(super) fn env_scratch_capacities(&self, level: usize) -> (usize, usize, usize, usize) {
        self.inner
            .lock()
            .levels
            .get(level)
            .map_or((0, 0, 0, 0), |lvl| {
                (
                    lvl.env.cap,
                    lvl.env.dirty_leaves.capacity(),
                    lvl.env.cur.capacity(),
                    lvl.env.next.capacity(),
                )
            })
    }

    #[cfg(test)]
    pub(super) fn is_clean(&self) -> bool {
        self.clean_gen.load(SeqCst) >= self.dirty_gen.load(SeqCst)
    }

    fn active_mask(&self, lim: &LoadLimits) -> u8 {
        let mut on = 0_u8;
        for (r, &at) in self.rule_at.iter().enumerate() {
            if !lim.counts_nothing(&lim.rules[at]) {
                on |= 1 << r;
            }
        }
        on
    }

    pub(super) fn register(&self, slot: u32, id: u64, load: &Arc<WorkerLoad>) {
        if slot == NO_SLOT {
            return;
        }
        let (idx, rc) = (slot as usize, self.rule_at.len());
        {
            let mut st = self.inner.lock();
            self.dirty.ensure_slot(slot);
            if idx >= st.slots.len() {
                st.slots.resize_with(idx + 1, || None);
            }
            st.slots[idx] = Some((id, Arc::clone(load)));
            let on = st.active_on;
            for lvl in &mut st.levels {
                if idx >= lvl.rows.len() {
                    lvl.rows.resize(idx + 1, None);
                }
                for h in lvl.heaps.iter_mut().take(rc) {
                    h.reserve_slot(idx);
                }
                if rc == 2 {
                    lvl.dom.reserve_slot(idx);
                } else if rc >= 3 {
                    lvl.env.reserve_slot(idx, &lvl.rows, (on, rc));
                }
            }
        }
        self.mark_dirty(slot);
    }

    pub(super) fn unregister(&self, slot: u32, id: u64, lim: &LoadLimits) {
        if slot == NO_SLOT {
            return;
        }
        let mut st = self.inner.lock();
        let idx = slot as usize;
        if !st
            .slots
            .get(idx)
            .and_then(Option::as_ref)
            .is_some_and(|(cur, _)| *cur == id)
        {
            return;
        }
        st.slots[idx] = None;
        self.dirty.clear(slot);
        let changed = self.apply_rows(&mut st, slot, id, [None; BandEntries::LEVELS]);
        if changed != 0 {
            self.publish_levels(&mut st, changed, lim);
        }
    }

    #[inline(always)]
    pub(super) fn mark_dirty(&self, slot: u32) {
        self.dirty.mark(slot);
        self.dirty_gen.fetch_add(1, SeqCst);
    }

    pub(super) fn reconcile(&self, lim: &LoadLimits) {
        let on = self.active_mask(lim);
        let want = self.dirty_gen.load(SeqCst);
        if self.clean_gen.load(SeqCst) >= want && self.active_on.load(SeqCst) == on {
            return;
        }
        let mut st = self.inner.lock();
        self.drain_locked(&mut st, lim);
    }

    fn drain_locked(&self, st: &mut RequestState, lim: &LoadLimits) {
        let target = self.dirty_gen.load(SeqCst);
        let on = self.active_mask(lim);
        let mask_changed = st.active_on != on;
        if !mask_changed && self.clean_gen.load(SeqCst) >= target {
            return;
        }
        let mut changed = 0_u16;
        if mask_changed {
            st.active_on = on;
            let rc = self.rule_at.len();
            for (lvl_idx, lvl) in st.levels.iter_mut().enumerate() {
                if rc >= 3 {
                    for (slot, row) in lvl.rows.iter().enumerate() {
                        if let Some((_, rq, _)) = row {
                            lvl.env.set(slot as u32, rq, (&self.rule_terms, on, rc));
                            lvl.env.mark_leaf(slot as u32);
                        }
                    }
                }
                changed |= 1 << lvl_idx;
            }
        }
        self.dirty.drain(|idx| {
            let Some((id, load)) = st.slots.get(idx).and_then(Option::as_ref) else {
                return;
            };
            let (id, slot) = (*id, idx as u32);
            let rows = self.read_rows(load, id, st.levels.len(), lim);
            changed |= self.apply_rows(st, slot, id, rows);
        });
        if changed != 0 {
            self.publish_levels(st, changed, lim);
        }
        if mask_changed {
            self.active_on.store(on, SeqCst);
        }
        self.clean_gen.store(target, SeqCst);
    }

    fn read_rows(
        &self,
        l: &WorkerLoad,
        id: u64,
        levels: usize,
        lim: &LoadLimits,
    ) -> [Option<(u64, Row, Row)>; BandEntries::LEVELS] {
        loop {
            let (turn, over) = (l.restating.load(SeqCst), l.over.load(SeqCst));
            if over & RETIRED != 0 {
                break [None; BandEntries::LEVELS];
            }
            if turn & 1 != 0 {
                if l.leave_to_restate(turn) {
                    break [None; BandEntries::LEVELS];
                }
                continue;
            }
            let (uw, mut rows) = (lim.usable_word(over), [None; BandEntries::LEVELS]);
            for (lvl, dst) in rows
                .iter_mut()
                .enumerate()
                .take(levels)
                .filter(|(lvl, _)| has_room(uw, *lvl))
            {
                let [mut rq, mut cp] = [[f64::INFINITY; RULES]; 2];
                let ok = self.rule_at.iter().enumerate().all(|(r, &at)| {
                    let (rule, stated) = (&lim.rules[at], &l.stated[at]);
                    if lim.counts_nothing(rule) {
                        return true;
                    }
                    let (c, rm) = (f64::from_bits(stated.cap.load(SeqCst)), stated.room(lvl));
                    if rm != f64::NEG_INFINITY
                        && !c.is_infinite()
                        && (rule.reads_sends() || !rm.is_infinite())
                    {
                        (rq[r], cp[r]) = (if rm > 0.0 { rm } else { 0.0 }, c);
                    }
                    rm != f64::NEG_INFINITY
                });
                *dst = ok.then_some((id, rq, cp));
            }
            if l.restating.load(SeqCst) == turn {
                break rows;
            }
        }
    }

    fn apply_rows(
        &self,
        st: &mut RequestState,
        slot: u32,
        id: u64,
        rows: [Option<(u64, Row, Row)>; BandEntries::LEVELS],
    ) -> u16 {
        let (idx, rc, on, mut changed) = (slot as usize, self.rule_at.len(), st.active_on, 0_u16);
        for (lvl_idx, (lvl, row)) in st.levels.iter_mut().zip(rows).enumerate() {
            let old = lvl.rows.get(idx).copied().flatten();
            if row.is_none() && old.is_none_or(|o| o.0 != id) || old == row {
                continue;
            }
            lvl.rows[idx] = row;
            for r in 0..rc {
                match row {
                    Some(n) => lvl.heaps[r].set(slot, n.1[r].to_bits()),
                    None => lvl.heaps[r].remove(slot),
                }
            }
            if rc == 2 {
                match row {
                    Some(n) => lvl.dom.set(slot, n.1, rc),
                    None => lvl.dom.remove(slot, rc),
                }
            } else if rc >= 3 {
                match row {
                    Some(n) => lvl.env.set(slot, &n.1, (&self.rule_terms, on, rc)),
                    None => lvl.env.remove(slot, rc),
                }
            }
            changed |= 1 << lvl_idx;
        }
        changed
    }

    fn publish_levels(&self, st: &mut RequestState, changed: u16, lim: &LoadLimits) {
        let (rc, on) = (self.rule_at.len(), st.active_on);
        let dom = |a: &Row, b: &Row| (0..rc).all(|r| on & (1 << r) == 0 || a[r] >= b[r]);
        for (lvl_idx, lvl) in st.levels.iter_mut().enumerate() {
            if changed & (1 << lvl_idx) == 0 {
                continue;
            }
            let usable = rc > 0 && !lvl.heaps[0].heap.is_empty();
            let (mut max_rq, mut best): (Row, Option<Best>) = ([0.0; RULES], None);
            for (r, &at) in self.rule_at.iter().enumerate() {
                if on & (1 << r) == 0 {
                    continue;
                }
                if let Some((_, rq, cp)) = lvl.heaps[r]
                    .heap
                    .first()
                    .and_then(|&(_, s)| lvl.rows[s as usize])
                {
                    max_rq[r] = rq[r];
                    if !rq[r].is_infinite() && !cp[r].is_infinite() {
                        let ratio = rq[r] / lim.hold.entries.ceiling_of(lvl_idx, cp[r]);
                        if best.is_none_or(|b| ratio < b.0) {
                            best = Some((ratio, at, rq[r], cp[r]));
                        }
                    }
                }
            }
            let (mut pts, mut pts_len, mut exact) = ([[0.0; RULES]; FRONTIER_CAP], 0_usize, true);
            if rc >= 2 && usable && on.count_ones() >= 2 {
                let root_dom = lvl.heaps[..rc]
                    .iter()
                    .enumerate()
                    .filter(|(r, _)| on & (1 << r) != 0)
                    .find_map(|(_, h)| {
                        let (_, rq, _) = lvl.rows[h.heap.first()?.1 as usize]?;
                        dom(&rq, &max_rq).then_some(rq)
                    });
                if let Some(rq) = root_dom {
                    (pts[0], pts_len) = (rq, 1);
                } else if rc == 2 {
                    (pts_len, exact) = lvl.dom.frontier_2d(&mut pts);
                } else {
                    lvl.env.flush(&lvl.rows, (on, rc));
                    let mut seen = 0_usize;
                    'env: for seg in lvl.env.root_env() {
                        if seg.overflow {
                            exact = false;
                        }
                        for &slot in seg.witnesses() {
                            if seen == FRONTIER_WORKERS {
                                exact = false;
                                break 'env;
                            }
                            seen += 1;
                            let Some((_, rq, _)) = lvl.rows[slot as usize] else {
                                continue;
                            };
                            if pts[..pts_len].iter().any(|p| dom(p, &rq)) {
                                continue;
                            }
                            if pts_len < FRONTIER_CAP {
                                (pts[pts_len], pts_len) = (rq, pts_len + 1);
                            } else {
                                exact = false;
                                break 'env;
                            }
                        }
                    }
                }
            }
            self.snaps[lvl_idx].write(rc, (usable, exact, on), &max_rq, best, (&pts, pts_len));
        }
    }

    fn fits(&self, level: usize, part: Part, lim: &LoadLimits) -> bool {
        let Some(snap) = self.snaps.get(level) else {
            return false;
        };
        let rc = self.rule_at.len();
        loop {
            let (mut asked, mut on) = ([0.0; RULES], 0_u8);
            for (r, &at) in self.rule_at.iter().enumerate() {
                if !lim.counts_nothing(&lim.rules[at]) {
                    asked[r] = lim.rules[at]
                        .request_terms
                        .load_of(part.tokens, part.output);
                    on |= 1 << r;
                }
            }
            if on == 0 {
                return true;
            }
            self.reconcile(lim);
            #[cfg(test)]
            super::tests::run_the_fit_read_step();
            match snap.read_fits(rc, &asked, on) {
                FitRead::Decided(fit) => return fit,
                FitRead::Overflow => {
                    if let Some(fit) = self.fits_overflow((level, part), (&asked, on, rc), lim) {
                        return fit;
                    }
                }
                FitRead::MaskMismatch => {
                    if self.active_mask(lim) == on {
                        let mut st = self.inner.lock();
                        self.drain_locked(&mut st, lim);
                    }
                }
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn fits_overflow(
        &self,
        (level, part): (usize, Part),
        (asked, on, rc): (&Row, u8, usize),
        lim: &LoadLimits,
    ) -> Option<bool> {
        let mut st = self.inner.lock();
        self.drain_locked(&mut st, lim);
        if st.active_on != on {
            return None;
        }
        Some(st.levels.get_mut(level).is_some_and(|lvl| {
            if rc == 2 {
                lvl.dom.fits_2d(asked[0], asked[1])
            } else {
                lvl.env.flush(&lvl.rows, (on, rc));
                lvl.env.fits(
                    (f64::from(part.tokens), f64::from(part.output)),
                    (asked, on, rc),
                    &lvl.rows,
                )
            }
        }))
    }

    fn measure(&self, level: usize, lim: &LoadLimits) -> Option<(bool, Option<Best>)> {
        let snap = self.snaps.get(level)?;
        self.reconcile(lim);
        Some(snap.read_measure())
    }
}

impl LoadLimits {
    /// Checks `part` against `load` on a steady restate turn; where `rejudge`, asks an in-flight
    /// restate to recheck on exit and retries if it already finished.
    fn takes(
        &self,
        load: &WorkerLoad,
        pool: usize,
        (level, part): (usize, Part),
        rejudge: bool,
    ) -> bool {
        let turn = load.restating.load(SeqCst);
        if !has_room(self.usable_word(load.over.load(SeqCst)), level) {
            return false;
        }
        if turn & 1 != 0 {
            return rejudge && self.takes_after_restate(load, pool, (level, part), turn);
        }
        let takes = self.takes_rules(load, pool, (level, part), turn);
        let next = load.restating.load(SeqCst);
        if next == turn {
            return takes;
        }
        rejudge && self.takes_after_restate(load, pool, (level, part), next)
    }

    #[inline(always)]
    fn takes_rules(
        &self,
        load: &WorkerLoad,
        pool: usize,
        (level, part): (usize, Part),
        turn: u32,
    ) -> bool {
        let counted = self.counted(pool, part);
        let mut rules = self.readings(load);
        rules.all(|(rule, stated)| {
            if rule.pool != pool {
                return true;
            }
            let counts_request = rule.reads_request() && !self.counts_nothing(rule);
            if counts_request && !rule.room_for(level, stated, (part.tokens, part.output)) {
                return false;
            }
            if !rule.reads_sends() {
                return true;
            }
            let (held, cap) = stated.read();
            let (held, added) = rule.live(load, turn, held, stated);
            let marks = rule.marks(&self.hold.entries, level, cap);
            if counts_request
                && rule.request_terms.load_of(part.tokens, part.output)
                    >= self.room_of(marks.0, held, added)
            {
                return false;
            }
            let asked = rule.added(counted);
            if fits(asked, cap, 0.0) {
                fits(held.0 + added + asked, marks.0, 0.0)
            } else {
                self.is_back(marks, held, added, 0.0)
            }
        })
    }

    #[cold]
    #[inline(never)]
    fn takes_after_restate(
        &self,
        load: &WorkerLoad,
        pool: usize,
        (level, part): (usize, Part),
        mut turn: u32,
    ) -> bool {
        loop {
            if !has_room(self.usable_word(load.over.load(SeqCst)), level) {
                return false;
            }
            if turn & 1 != 0 {
                if load.leave_to_restate(turn) {
                    return false;
                }
                turn = load.restating.load(SeqCst);
                continue;
            }
            let takes = self.takes_rules(load, pool, (level, part), turn);
            let next = load.restating.load(SeqCst);
            if next == turn {
                return takes;
            }
            turn = next;
        }
    }

    pub(super) fn counted(&self, pool: usize, part: Part) -> (i64, i64, i64) {
        let left = if pool == 0 && self.sized() {
            i64::from(Left(part).whole().uncached)
        } else {
            0
        };
        one(part, left)
    }

    fn room_on(&self, level: usize, at: usize, rule: &LoadLimitRule) -> Option<(f64, Measure)> {
        let members = self.pools.get(rule.pool)?.sizing.as_ref()?.members();
        let mut whole = f64::INFINITY;
        let mut best: Option<(f64, f64, f64, f64)> = None;
        let mut keep = |s: f64, q: f64, m: f64| {
            let t = s.min(q);
            best = Some(best.map_or((s, q, t, m), |(a, b, most, at)| {
                let (most, at) = if t > most { (t, m) } else { (most, at) };
                (a.max(s), b.max(q), most, at)
            }));
        };
        for member in members.iter() {
            if !has_room(self.usable_word(member.over.load(SeqCst)), level) {
                continue;
            }
            let turn = member.restating.load(SeqCst);
            let stated = member.stated.get(at)?;
            let (held, cap) = stated.read();
            if cap.is_infinite() {
                return None;
            }
            let mark = self.hold.entries.ceiling_of(level, cap);
            let req = if rule.reads_request() {
                stated.room(level)
            } else {
                f64::INFINITY
            };
            if !rule.reads_sends() {
                if req == f64::INFINITY {
                    return None;
                }
                whole = whole.min(cap);
                keep(f64::INFINITY, req, mark);
                continue;
            }
            let ((used, _), added) = rule.live(member, turn, held, stated);
            let load = used + added;
            let room = if reaches(load, mark, 0.0) {
                (mark - load).min(0.0)
            } else {
                mark - load
            };
            whole = whole.min(cap);
            keep(room, req, mark);
        }
        let (room, request_room, most, mark) = best?;
        let measure = Measure {
            room,
            request_room,
            whole,
            request: rule.terms.sent_requests + rule.terms.in_flight,
            token: rule.terms.sent_tokens,
            uncached: rule.uncached,
            request_terms: rule.request_terms,
            pool: 1 << rule.pool,
        };
        Some((most / mark, measure))
    }

    #[inline(never)]
    pub(crate) fn measure(&self, level: usize) -> Measure {
        if self.waiting_for_count() || self.closed() & crossed_for(level) != 0 {
            return Measure::FULL;
        }
        let enforced = self.enforced_queue_pools();
        if let Some(m) = self.measure_request(level, enforced) {
            return m;
        }
        let rules = self.rules.iter().enumerate().filter(|(_, rule)| {
            enforced & (1 << rule.pool) != 0
                && !self.counts_nothing(rule)
                && (rule.reads_sends() || rule.reads_request())
        });
        let measures = rules.filter_map(|(at, rule)| self.room_on(level, at, rule));
        let tightest = measures.min_by(|a, b| a.0.total_cmp(&b.0));
        tightest.map_or(Measure::NONE, |(_, measure)| measure)
    }

    fn measure_request(&self, level: usize, enforced: u8) -> Option<Measure> {
        let on = self.request_pools & enforced;
        let (mut any, mut bad, mut best): (bool, bool, Option<Best>) = (false, false, None);
        for (p, pr) in self.pools.iter().enumerate() {
            let active = on & (1 << p) != 0
                && self
                    .rules
                    .iter()
                    .any(|r| r.pool == p && r.reads_request() && !self.counts_nothing(r));
            if !active {
                continue;
            }
            any = true;
            if let Some((ok, m)) = pr.request.as_deref().and_then(|rp| rp.measure(level, self)) {
                bad |= !ok;
                if let Some(m) = m.filter(|m| ok && best.is_none_or(|b| m.0 < b.0)) {
                    best = Some(m);
                }
            }
        }
        any.then(|| {
            if bad {
                return Measure::FULL;
            }
            best.map_or(Measure::NONE, |(_, at, req, whole)| {
                let r = &self.rules[at];
                let room = if !r.reads_sends() || self.hold.share < 1.0 {
                    f64::INFINITY
                } else {
                    req
                };
                Measure {
                    room,
                    request_room: req,
                    whole,
                    request: r.terms.sent_requests + r.terms.in_flight,
                    token: r.terms.sent_tokens,
                    uncached: r.uncached,
                    request_terms: r.request_terms,
                    pool: 1 << r.pool,
                }
            })
        })
    }

    #[inline(never)]
    pub(crate) fn fits(&self, part: impl Booked, pools: u8) -> bool {
        let on = pools & self.enforced_queue_pools();
        self.candidate(part)
            && (0..self.pools.len())
                .filter(|pool| on & (1 << pool) != 0)
                .all(|pool| self.taken_on(pool, (part.level(), part.whole()), true))
    }

    #[inline(never)]
    pub(crate) fn fits_request(&self, part: impl Booked, pools: u8) -> bool {
        let on = pools & self.request_pools & self.enforced_queue_pools();
        on == 0
            || (0..self.pools.len())
                .filter(|pool| on & (1 << pool) != 0)
                .all(|pool| {
                    self.request_pool(pool)
                        .is_none_or(|rp| rp.fits(part.level(), part.whole(), self))
                })
    }

    pub(super) fn taken_on(&self, pool: usize, asked: (usize, Part), rejudge: bool) -> bool {
        let Some(sizing) = self.pools.get(pool).and_then(|room| room.sizing.as_deref()) else {
            return true;
        };
        sizing
            .members()
            .iter()
            .any(|member| self.takes(member, pool, asked, rejudge))
    }
}

impl Booked for Part {
    #[inline(always)]
    fn whole(self) -> Part {
        self
    }
}

/// A part that states zero tokens left to prefill counts at its whole prompt here, as a request
/// with no estimate does.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Left(pub(crate) Part);

impl Booked for Left {
    #[inline(always)]
    fn whole(self) -> Part {
        let mut p = self.0;
        if p.uncached == 0 {
            p.uncached = p.tokens;
        }
        p
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Under<B> {
    pub(crate) part: B,
    pub(crate) level: usize,
}

impl<B: Booked> Booked for Under<B> {
    #[inline(always)]
    fn whole(self) -> Part {
        self.part.whole()
    }

    #[inline(always)]
    fn level(self) -> usize {
        self.level
    }
}

const SHARDS: usize = 16;

/// One request whose part stands on the workers that its placing call
/// picked: the member it stands on in each pool, the pools where it still
/// stands, and whether its decodes' part stands on to the decode's send
/// ([`Admitted::books_to_send`]).
#[derive(Debug)]
struct Booking {
    /// `None` where no load limit counts the picked worker there, and where the part was never put
    /// on that pool.
    on: [Option<Arc<Since>>; 2],
    part: Part,
    /// The tokens of the part left to prefill, as the first pool's member counts them;
    /// the whole prompt under unsized limits, so a later sized document counts the booking.
    left: i64,
    pools: u8,
    to_send: bool,
    /// State of this single booking's `candidate.in_flight` unsent unit once a
    /// primary `Placed::guard` or `Placed::ahead` transfers it to `worker.load()`.
    in_flight: Option<super::UnsentInFlight>,
}

impl Booking {
    const fn left_in(&self, pool: usize) -> i64 {
        if pool == 0 {
            self.left
        } else {
            0
        }
    }

    #[inline(always)]
    fn put(
        &mut self,
        senders: &Senders,
        load_limits: &Arc<LoadLimits>,
        pool: usize,
        named: (WorkerId, u16),
    ) {
        let Some(member) = member_among(senders, load_limits, pool, named) else {
            return;
        };
        member.picked(self.part, self.left_in(pool));
        if let Some(on) = self.on.get_mut(pool) {
            *on = Some(Arc::clone(member));
        }
    }

    fn take_pools(&mut self, pools: u8) -> (u8, bool) {
        let ending = self.pools & pools;
        self.pools &= !pools;
        let release_first_in_flight = ending & FIRST_POOL != 0
            && match self.in_flight.take() {
                None => true,
                Some(super::UnsentInFlight::Taken) => false,
                Some(super::UnsentInFlight::Ahead(state)) => state.finish_booking(true),
            };
        (ending, release_first_in_flight)
    }

    fn ends(&mut self, pools: u8) {
        let (ending, release_first_in_flight) = self.take_pools(pools);
        for (pool, member) in self.on.iter().enumerate() {
            if ending & (1 << pool) != 0 {
                if let Some(member) = member {
                    member.unpicked(
                        self.part,
                        self.left_in(pool),
                        pool == 0 && release_first_in_flight,
                    );
                }
            }
        }
    }

    fn take_ending(&mut self, pools: u8) -> Ending {
        let (ending, release_first_in_flight) = self.take_pools(pools);
        let on = std::array::from_fn(|pool| {
            (ending & (1 << pool) != 0)
                .then(|| {
                    self.on[pool]
                        .as_ref()
                        .map(|member| (Arc::clone(member), self.left_in(pool)))
                })
                .flatten()
        });
        Ending {
            on,
            part: self.part,
            release_first_in_flight,
        }
    }

    fn ends_without_rejudge(&mut self, pools: u8) {
        let (ending, release_first_in_flight) = self.take_pools(pools);
        for (pool, member) in self.on.iter().enumerate() {
            if ending & (1 << pool) != 0 {
                if let Some(member) = member {
                    member.unpicked_without_rejudge(
                        self.part,
                        self.left_in(pool),
                        pool == 0 && release_first_in_flight,
                    );
                }
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn split_pool(&mut self, pool: u8) -> Self {
        let (mut on, at) = ([None, None], usize::from(pool == DECODES));
        let pools = self.pools & pool;
        self.pools &= !pool;
        on[at].clone_from(&self.on[at]);
        let in_flight = self.in_flight.take_if(|_| pools & FIRST_POOL != 0);
        Self {
            on,
            pools,
            part: self.part,
            left: self.left,
            to_send: false,
            in_flight,
        }
    }

    /// Only the original member can convert a booking. On a miss the caller counts
    /// the send on every current member, including a worker that rejoined.
    #[inline(always)]
    fn sent(
        &mut self,
        same_gen: bool,
        pool: u8,
        went: (WorkerId, u16),
        (part, held): (Part, Option<u32>),
        beside: impl FnOnce(&Arc<Since>),
    ) -> bool {
        if self.pools & pool == 0 {
            return false;
        }
        self.pools &= !pool;
        let at = usize::from(pool == DECODES);
        let release_in_flight = if pool == FIRST_POOL {
            match self.in_flight.take() {
                None => true,
                Some(super::UnsentInFlight::Taken) => false,
                Some(super::UnsentInFlight::Ahead(state)) => state.finish_booking(false),
            }
        } else {
            false
        };
        let Some(member) = self.on.get(at).and_then(Option::as_ref) else {
            return false;
        };
        let left = self.left_in(at);
        let memberships = if same_gen {
            member.memberships(went)
        } else {
            0
        };
        if memberships == 0 {
            member.unpicked(self.part, left, release_in_flight);
            return false;
        }
        member.went((self.part, left), (part, member.left_of(part, held)));
        if release_in_flight && member.load.live_worker.is_some() {
            member.load.add_unsent(-1);
            member.rejudged();
        }
        if memberships > 1 {
            beside(member);
        }
        true
    }
}

struct Ending {
    on: [Option<(Arc<Since>, i64)>; 2],
    part: Part,
    release_first_in_flight: bool,
}

impl Ending {
    fn unpick(self) {
        for (pool, entry) in self.on.into_iter().enumerate() {
            if let Some((member, left)) = entry {
                member.unpicked(self.part, left, pool == 0 && self.release_first_in_flight);
            }
        }
    }
}

/// The key a booking is kept under: its request's seed, or the number of
/// its request's lease. The value says which of the two it is. A host
/// states a request's seed and a store mints a lease's number, so one
/// number may be both: a booking kept under the one is never found under
/// the other.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Key {
    Seed(u64),
    Lease(u64),
}

/// A booking as a word names it apart from its lease: the lease's generation, whose document
/// keeps the booking, and the booking's key in that document's table.
pub(crate) type BookingKey = (u64, Key);

/// The pool of a plan's one list, and of a pair's prefills, as a booking
/// on an admission's load limits names its pools: the pool a single's word or a
/// prefill's ends a booking on.
pub(crate) const FIRST_POOL: u8 = 1;
pub(crate) const DECODE_POOL: u8 = 2;

pub(crate) const fn pool_of(side: Side) -> u8 {
    match side {
        Side::Single | Side::Prefill => FIRST_POOL,
        Side::Decode => DECODE_POOL,
        Side::Encode => 0,
    }
}

/// The key a request's booking is kept under, by the `decision` and the
/// `lease` its host lends of it, where the pick bears the word that the
/// request's part stands booked on an admission's load limits. A single
/// request's is its seed: its booking is kept ahead of its lease. A
/// pair's is its lease, which every word of the pair is told under, a
/// decode decided again too, and whose number both sides' leases bear.
///
/// It takes the two by themselves and not the held decision whole: a
/// caller on a cold road that hands that value on by its address has it
/// built in memory on its road in line too.
pub(crate) fn booked(decision: &Decision, lease: &Lease) -> Option<Key> {
    let pick = decision.pick()?;
    pick.targets.booked().then_some(match lease.side {
        Side::Single => Key::Seed(pick.trace.seed),
        Side::Prefill | Side::Decode | Side::Encode => Key::Lease(lease.id.0),
    })
}

pub(crate) fn key(decision: &Decision, lease: &Lease) -> Option<Key> {
    let pick = decision.pick()?;
    Some(match lease.side {
        Side::Single => Key::Seed(pick.trace.seed),
        Side::Prefill | Side::Decode | Side::Encode => Key::Lease(lease.id.0),
    })
}

#[cfg(feature = "controller")]
#[derive(Debug)]
pub(crate) struct KeptOffer(Weak<LoadLimits>, Part, u8, i32);

#[cfg(feature = "controller")]
impl Drop for KeptOffer {
    fn drop(&mut self) {
        if let Some(room) = self.0.upgrade() {
            room.unremember_offer();
        }
    }
}

#[derive(Debug, Default)]
struct Standing {
    booked: FxHashMap<Key, Booking>,
    charged: FxHashMap<Key, Charged>,
    /// A chosen decode awaits issue ([`Admitted::stands_chosen`]). The prefill's end or
    /// release drops the pair's charge only while it is here ([`Admitted::never_went`]).
    chosen: FxHashMap<Key, Charged>,
    asked: FxHashMap<Key, Charged>,
    #[cfg(feature = "controller")]
    outs: FxHashMap<u64, OfLease>,
}

impl Standing {
    /// Keeps under `key` the booking that `made` makes
    /// ([`Admitted::record`]): the answer is whether it is kept. A key
    /// that keeps one already makes none.
    #[inline(always)]
    fn record(&mut self, key: Key, made: impl FnOnce() -> Booking) -> bool {
        match self.booked.entry(key) {
            Entry::Occupied(_) => false,
            Entry::Vacant(free) => {
                free.insert(made());
                true
            }
        }
    }

    /// One lookup lets [`Admitted::unbook`] and [`Bookings::left`] read and remove a booking.
    /// Skip empty maps because a vacant entry can allocate even on the first miss.
    /// A miss in a nonempty map may grow it as the next booking would. Expect misses
    /// on release after dispatch, a second end of the same pool, or a lease with no booking.
    #[inline(always)]
    fn record_of(&mut self, key: Key) -> Option<OccupiedEntry<'_, Key, Booking>> {
        if self.booked.is_empty() {
            return None;
        }
        match self.booked.entry(key) {
            Entry::Occupied(record) => Some(record),
            Entry::Vacant(_) => None,
        }
    }
}

pub(in crate::engine) type KeptBookings = Vec<(u64, Arc<Bookings>)>;

/// Retained booking tables by generation, published whole so readers take no lock.
/// Keeps holding documents' tables before their first booking and orphaned tables while
/// records remain; `None` means no retained tables. Writer: `keep_bookings` under `telling`.
#[derive(Debug, Default)]
pub(crate) struct ActiveBookings {
    documents: ArcSwapOption<KeptBookings>,
}

impl ActiveBookings {
    pub(in crate::engine) fn load(&self) -> Guard<Option<Arc<KeptBookings>>> {
        self.documents.load()
    }

    pub(in crate::engine) fn keep(&self, next: KeptBookings) {
        self.documents
            .store((!next.is_empty()).then(|| Arc::new(next)));
    }

    #[cold]
    #[inline(never)]
    pub(in crate::engine) fn of(&self, generation: u64) -> Option<Arc<Bookings>> {
        #[cfg(test)]
        tests::looked_up();
        let kept = self.documents.load();
        let mut rows = kept.as_deref()?.iter().rev();
        rows.find_map(|(g, t)| (*g == generation).then(|| Arc::clone(t)))
    }
}

/// Allocates `Arc<Bookings>` lazily so spec validation adds no allocation.
#[derive(Debug, Default)]
pub(super) struct LazyBookings(OnceLock<Arc<Bookings>>);

impl LazyBookings {
    #[inline(always)]
    pub(super) fn table(&self) -> &Arc<Bookings> {
        self.0.get_or_init(Arc::default)
    }

    pub(super) fn get(&self) -> Option<&Arc<Bookings>> {
        self.0.get()
    }

    #[inline(always)]
    fn of(&self, key: Key) -> &Mutex<Standing> {
        self.table().of(key)
    }
}

/// Per-document booking table; only [`Admitted`] inserts records, while `&Bookings` only settles
/// or restores existing ones.
#[derive(Debug, Default)]
pub(crate) struct Bookings([Mutex<Standing>; SHARDS]);

impl Bookings {
    fn of(&self, key: Key) -> &Mutex<Standing> {
        // A seed's low bits are drawn, and a lease's number counts up.
        let (Key::Seed(number) | Key::Lease(number)) = key;
        let at = usize::try_from(number % SHARDS as u64).unwrap_or(0);
        &self.0[at % SHARDS]
    }

    pub(in crate::engine) fn has_bookings(&self) -> bool {
        self.0.iter().any(|shard| !shard.lock().booked.is_empty())
    }

    pub(super) fn clear_auxiliary(&self) {
        for shard in &self.0 {
            let _old = {
                let mut s = shard.lock();
                (
                    std::mem::take(&mut s.charged),
                    std::mem::take(&mut s.chosen),
                    std::mem::take(&mut s.asked),
                    #[cfg(feature = "controller")]
                    std::mem::take(&mut s.outs),
                )
            };
        }
    }
}

impl Admitted {
    #[inline(always)]
    pub(crate) const fn holds(&self) -> bool {
        self.keeps
    }

    #[cfg(feature = "follower")]
    pub(crate) fn enforces(&self) -> bool {
        self.admissions.iter().any(|of| of.hold.enforce)
    }

    pub(crate) fn puts_out(&self) -> bool {
        self.admissions.iter().any(|of| of.hold.entries.puts_out())
    }

    #[cfg(feature = "controller")]
    pub(crate) fn keep_out(&self, lease: u64, kept: OfLease) {
        let mut standing = self.bookings.of(Key::Lease(lease)).lock();
        standing.outs.insert(lease, kept);
    }

    #[cfg(feature = "controller")]
    pub(crate) fn kept_offer(&self, lease: u64) -> Option<KeptOffer> {
        let s = self.bookings.of(Key::Lease(lease)).lock();
        let OfLease::Offered {
            room,
            part,
            pools,
            band,
            ..
        } = s.outs.get(&lease)?
        else {
            return None;
        };
        room.remember_offer();
        Some(KeptOffer(Arc::downgrade(room), *part, *pools, *band))
    }

    #[cfg(feature = "controller")]
    pub(crate) fn restore_offer(&self, lease: u64, offer: KeptOffer, ended: Option<Side>) {
        if let Some(room) = offer.0.upgrade() {
            self.keep_out(
                lease,
                OfLease::Offered {
                    room,
                    part: offer.1,
                    pools: offer.2,
                    band: offer.3,
                    ended,
                },
            );
        }
    }

    #[cfg(feature = "controller")]
    pub(crate) fn take_out(&self, lease: u64) -> Option<OfLease> {
        let mut standing = self.bookings.of(Key::Lease(lease)).lock();
        if standing.outs.is_empty() {
            return None;
        }
        standing.outs.remove(&lease)
    }

    #[cfg(feature = "controller")]
    pub(crate) fn ended_side(&self, lease: u64, side: Side) {
        let mut standing = self.bookings.of(Key::Lease(lease)).lock();
        if standing.outs.is_empty() {
            return;
        }
        let Entry::Occupied(mut entry) = standing.outs.entry(lease) else {
            return;
        };
        match entry.get_mut() {
            OfLease::Listed { room, listed } => {
                room.sent_listed(listed, side, None);
            }
            OfLease::Offered { ended, .. } if matches!(side, Side::Prefill | Side::Decode) => {
                if ended.is_some_and(|first| first != side) {
                    entry.remove();
                } else {
                    *ended = Some(side);
                }
            }
            OfLease::Offered { .. } => {}
        }
    }

    #[cfg(feature = "controller")]
    pub(crate) fn counted_decode(&self, lease: u64, placed: &Target, tokens: u32) {
        let mut standing = self.bookings.of(Key::Lease(lease)).lock();
        if let Some(OfLease::Listed { room, listed }) = standing.outs.get_mut(&lease) {
            listed.set_decode(Some(self), room, placed, tokens);
        }
    }

    /// Both ends inclusive; `None` where no admission keeps one.
    pub(crate) fn held_bands(&self) -> Option<(i32, i32)> {
        let holding = self
            .admissions
            .iter()
            .filter(|of| of.bands.0 <= of.bands.1 && of.hold.keeps());
        let bands = holding.map(|of| of.bands);
        bands.reduce(|(least, most), (low, high)| (least.min(low), most.max(high)))
    }

    /// A request's placing call picked its workers: its `part` goes on
    /// the workers that `picked` names in `pools` of `load_limits`, and
    /// stands there under `key`, so that the words of its request's lease
    /// end it ([`Self::unbook`], [`Self::sent_booked`]). The answer is
    /// whether it is kept: no, where a booking stands under the key
    /// already, as under a host that states one seed for two requests.
    /// Nothing is put on a worker then.
    pub(crate) fn record(
        &self,
        key: Key,
        load_limits: &Arc<LoadLimits>,
        part: Part,
        pools: u8,
        picked: &Target,
    ) -> bool {
        if self.reads_in_flight {
            return self.record_deferred(key, load_limits, part, pools, picked);
        }
        let mut standing = self.bookings.of(key).lock();
        standing.record(key, || self.put_on(load_limits, part, pools, picked))
    }

    /// Only admissions with `candidate.in_flight` rules can invoke `Worker::load()` inside `put_on`.
    #[cold]
    #[inline(never)]
    fn record_deferred(
        &self,
        key: Key,
        load_limits: &Arc<LoadLimits>,
        part: Part,
        pools: u8,
        picked: &Target,
    ) -> bool {
        let mut payloads = DeferredPayloads::default();
        let _load_defer = LoadDefer::enter(&mut payloads);
        let mut standing = self.bookings.of(key).lock();
        standing.record(key, || self.put_on(load_limits, part, pools, picked))
    }

    #[inline(always)]
    fn put_on(
        &self,
        load_limits: &Arc<LoadLimits>,
        part: Part,
        pools: u8,
        picked: &Target,
    ) -> Booking {
        let left = if load_limits.sized() {
            i64::from(Left(part).whole().uncached)
        } else {
            i64::from(part.tokens)
        };
        let mut booking = Booking {
            on: [None, None],
            part,
            left,
            pools,
            to_send: false,
            in_flight: None,
        };
        let senders = self.senders.load();
        if pools & FIRST_POOL != 0 {
            booking.put(&senders, load_limits, 0, (picked.id, picked.dp_rank));
        }
        if let Some(pair) = picked.pair.filter(|_| pools & DECODE_POOL != 0) {
            let decode = (pair.decode_id, pair.decode_dp_rank);
            booking.put(&senders, load_limits, 1, decode);
        }
        booking
    }

    pub(super) fn members_of(
        &self,
        load_limits: &Arc<LoadLimits>,
        pools: u8,
        picked: &Target,
    ) -> [Option<Weak<WorkerLoad>>; 2] {
        let senders = self.senders.load();
        let member = |pool, named| {
            member_among(&senders, load_limits, pool, named)
                .map(|member| Arc::downgrade(&member.load))
        };
        let first = if pools & FIRST_POOL == 0 {
            None
        } else {
            member(0, (picked.id, picked.dp_rank))
        };
        let decode = picked.pair.filter(|_| pools & DECODE_POOL != 0);
        let second = decode.and_then(|pair| member(1, (pair.decode_id, pair.decode_dp_rank)));
        [first, second]
    }

    /// Returns whether the part stood on `went`; where it did not, the caller counts the send on
    /// its worker.
    pub(crate) fn sent_booked(
        &self,
        (generation, key): BookingKey,
        pool: u8,
        went: (WorkerId, u16),
        sent: (Part, Option<u32>),
    ) -> bool {
        if pool == 0 {
            return false;
        }
        let same = generation == self.generation;
        let other = (!same).then(|| self.active.get()?.of(generation)).flatten();
        let own = same.then(|| self.bookings.get().map(Arc::as_ref)).flatten();
        let Some(table) = own.or(other.as_deref()) else {
            return false;
        };
        let mut kept = table.of(key).lock();
        let Some(mut record) = kept.record_of(key) else {
            return false;
        };
        let booking = record.get_mut();
        let beside = |member: &Arc<Since>| self.sent_beside(went, sent.0, sent.1, member);
        let mut booking = if booking.pools & !pool == 0 {
            record.remove()
        } else {
            booking.split_pool(pool)
        };
        drop(kept);
        booking.sent(same, pool, went, sent, beside)
    }

    /// The decodes' part of the booking under `key` books on to its
    /// decode's send: the side was issued, with its prefill or by a
    /// decode call, and no count of sends took it there, since its
    /// sessions rule keeps it from the profile. The admissions' own count
    /// takes it at its send, which ends the part ([`Self::unbook`]), as
    /// its release does. Its prefill's end leaves it ([`Bookings::left`]).
    pub(crate) fn books_to_send(&self, key: Key) {
        if let Some(booking) = self.bookings.of(key).lock().booked.get_mut(&key) {
            booking.to_send = true;
        }
    }

    /// Ends the booking under `key` on those of `pools` it still books:
    /// its part leaves their load limits. A pool ends once, whatever word says
    /// it again, and a key that keeps no booking ends nothing: a lease of
    /// another document's engine, or a request that booked none. What
    /// the limits charged the request stands until its own end.
    pub(crate) fn unbook(&self, key: Key, pools: u8) {
        self.bookings().unbook(key, pools);
    }

    #[cfg(feature = "controller")]
    pub(crate) fn rekey(&self, seed: u64, lease: u64) {
        self.bookings().rekey(seed, lease);
    }

    /// Unwind-safe rollback of a newly recorded booking in `Booking::keep` /
    /// `Booking::keep_charged` if `Booking::end` panics before handoff.
    /// Releases local tallies and removes the map entry without calling
    /// `Worker::load()`, avoiding double-panics during unwind.
    pub(crate) fn rollback_unbook(&self, key: Key, pools: u8) {
        let mut kept = self.bookings.of(key).lock();
        let Some(mut record) = kept.record_of(key) else {
            return;
        };
        let booking = record.get_mut();
        booking.ends_without_rejudge(pools);
        if booking.pools == 0 {
            record.remove();
        }
    }
}

impl Bookings {
    /// The record is found once ([`Standing::record_of`]): the entry that
    /// reads it takes it out. Read by one find and removed by a second,
    /// the end of a booking hashed its key and probed the map twice.
    pub(crate) fn unbook(&self, key: Key, pools: u8) {
        let mut kept = self.of(key).lock();
        let Some(mut record) = kept.record_of(key) else {
            return;
        };
        let booking = record.get_mut();
        if booking.pools & !pools == 0 {
            let mut booking = record.remove();
            drop(kept);
            booking.ends(pools);
        } else {
            let ending = booking.take_ending(pools);
            drop(kept);
            ending.unpick();
        }
    }

    /// Moves the booking kept under the seed `seed` to the number `lease`
    /// of its request's lease. A controller keeps a request's booking
    /// under its seed at the decision ([`Admitted::record`]). From the filing
    /// on it keeps it under the lease's number: the words the file tells
    /// of that lease end it there ([`Self::unbook`]). Nothing moves where
    /// no booking stands under the seed.
    ///
    /// Another request's seed that reads as the lease's number is another
    /// key ([`Key`]). Its booking stands where it stood, and the words of
    /// that lease never reach it. A lease whose own number keeps a booking
    /// already takes no second: the moved one ends at once.
    #[cfg(feature = "controller")]
    fn rekey(&self, seed: u64, lease: u64) {
        let (from, to) = (Key::Seed(seed), Key::Lease(lease));
        let Some(mut booking) = self.of(from).lock().booked.remove(&from) else {
            return;
        };
        match self.of(to).lock().booked.entry(to) {
            Entry::Occupied(_) => booking.ends(FIRST | DECODES),
            Entry::Vacant(free) => {
                free.insert(booking);
            }
        }
    }

    /// A decode call issued the decode of the pair booked under `key`. A
    /// count of sends took the side at that issue where its stages hear
    /// of it: its part leaves the decodes' load limits. A side `kept` from the
    /// profile books on to its send ([`Admitted::books_to_send`]).
    pub(in crate::engine) fn asked_by_call(&self, key: Key, kept: bool) {
        if kept {
            if let Some(booking) = self.of(key).lock().booked.get_mut(&key) {
                booking.to_send = true;
            }
        } else {
            self.unbook(key, DECODES);
        }
    }

    #[cold]
    #[inline(never)]
    pub(in crate::engine) fn ended(&self, held: &HeldDecision<'_>, pools: u8) {
        if let Some(key) = booked(held.decision, held.lease) {
            self.unbook(key, pools);
        }
    }

    /// Ends the decodes' part of the booking of the request `held` lends
    /// at its prefill's end, or at the release of a prefill that never
    /// went: a decode that never went leaves with its prefill. A part
    /// that books on to its decode's send stays
    /// ([`Admitted::books_to_send`]): that decode goes at its own later
    /// instant, and the load limits read it until then. Out of line and cold,
    /// as [`Self::ended`] is.
    #[cold]
    #[inline(never)]
    pub(in crate::engine) fn left(&self, held: &HeldDecision<'_>) {
        let Some(key) = booked(held.decision, held.lease) else {
            return;
        };
        // The record's one lock holds the read of a part that stays and
        // the end of one that leaves.
        let mut kept = self.of(key).lock();
        let Some(mut record) = kept.record_of(key) else {
            return;
        };
        let booking = record.get_mut();
        if booking.to_send && booking.pools & DECODES != 0 {
            return;
        }
        if booking.pools & !DECODES == 0 {
            let mut booking = record.remove();
            drop(kept);
            booking.ends(DECODES);
        } else {
            let ending = booking.take_ending(DECODES);
            drop(kept);
            ending.unpick();
        }
    }
}

impl Admitted {
    /// Keeps what the limits charged a request, `charged`, under `key`: a
    /// single request's seed, a pair's lease. The end of the request's
    /// lease takes the word and trues the limits up ([`Self::settled`]),
    /// and a word that gives the request up takes it untrued
    /// ([`Self::given_up`]). A word of no limit is kept nowhere. A
    /// key that keeps a word already keeps its own, as under a host that
    /// states one seed for two requests: the charge that is not kept is
    /// never trued up.
    ///
    /// A controller keeps a single request's word under no seed: the
    /// seed is its gateway's to state, and two requests of one seed may
    /// stand between their decisions and their filings at once. The
    /// word waits with the thread that decided the request, and that
    /// thread's filing keeps it here under the number of the lease that
    /// it files. That lease's words find it there
    /// ([`Self::settled_under`], [`Self::given_up_under`]).
    pub(crate) fn charged(&self, key: Key, charged: Charged) -> bool {
        if charged.any() {
            let mut kept = self.bookings.of(key).lock();
            match kept.charged.entry(key) {
                Entry::Occupied(_) => false,
                Entry::Vacant(free) => {
                    free.insert(charged);
                    true
                }
            }
        } else {
            false
        }
    }

    /// Returns `(booked, charged_stored)`.
    pub(crate) fn record_charged(
        &self,
        key: Key,
        (load_limits, part, pools, picked): (&Arc<LoadLimits>, Part, u8, &Target),
        charged: Charged,
    ) -> (bool, bool) {
        if self.reads_in_flight {
            return self.record_charged_deferred(key, (load_limits, part, pools, picked), charged);
        }
        self.record_charged_locked(key, (load_limits, part, pools, picked), charged)
    }

    #[cold]
    #[inline(never)]
    fn record_charged_deferred(
        &self,
        key: Key,
        (load_limits, part, pools, picked): (&Arc<LoadLimits>, Part, u8, &Target),
        charged: Charged,
    ) -> (bool, bool) {
        let mut payloads = DeferredPayloads::default();
        let _load_defer = LoadDefer::enter(&mut payloads);
        self.record_charged_locked(key, (load_limits, part, pools, picked), charged)
    }

    #[inline(always)]
    fn record_charged_locked(
        &self,
        key: Key,
        (load_limits, part, pools, picked): (&Arc<LoadLimits>, Part, u8, &Target),
        charged: Charged,
    ) -> (bool, bool) {
        let mut kept = self.bookings.of(key).lock();
        let booked = kept.record(key, || self.put_on(load_limits, part, pools, picked));
        let stored = if charged.any() {
            match kept.charged.entry(key) {
                Entry::Occupied(_) => false,
                Entry::Vacant(free) => {
                    free.insert(charged);
                    true
                }
            }
        } else {
            false
        };
        (booked, stored)
    }

    pub(crate) fn stands_chosen(&self, key: Key) {
        let mut kept = self.bookings.of(key).lock();
        if let Some(word) = kept.charged.remove(&key) {
            kept.chosen.entry(key).or_insert(word);
        }
    }

    pub(crate) fn went(&self, key: Key) {
        let mut kept = self.bookings.of(key).lock();
        if let Some(word) = kept.chosen.remove(&key) {
            kept.charged.entry(key).or_insert(word);
        }
    }

    pub(crate) fn asked(&self, key: Key) {
        let mut kept = self.bookings.of(key).lock();
        if let Some(word) = kept.chosen.remove(&key) {
            kept.asked.entry(key).or_insert(word);
        }
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn never_went(&self, held: &HeldDecision<'_>) {
        if let Some(key) = key(held.decision, held.lease) {
            self.never_went_under(key);
        }
    }

    pub(crate) fn never_went_under(&self, key: Key) {
        let mut kept = self.bookings.of(key).lock();
        kept.chosen.remove(&key);
        if let Some(word) = kept.asked.remove(&key) {
            kept.charged.entry(key).or_insert(word);
        }
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn decode_given_up(&self, held: &HeldDecision<'_>) {
        if let Some(key) = key(held.decision, held.lease) {
            self.decode_given_up_under(key);
        }
    }

    pub(crate) fn decode_given_up_under(&self, key: Key) {
        let mut kept = self.bookings.of(key).lock();
        match kept.asked.remove(&key) {
            Some(word) => {
                kept.chosen.entry(key).or_insert(word);
            }
            None => {
                kept.charged.remove(&key);
            }
        }
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn given_up(&self, held: &HeldDecision<'_>, now: impl FnOnce() -> u64) {
        if let Some(key) = key(held.decision, held.lease) {
            self.give_up_key(key, now);
        }
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn give_up_key(&self, key: Key, now: impl FnOnce() -> u64) {
        if let Some(charged) = self.given_up_under(key) {
            self.untrued(charged, now);
        }
    }

    /// The answer is the word that stood with the requests that are out: a single's, which alone
    /// may hold an estimate, and never does at a controller.
    pub(crate) fn given_up_under(&self, key: Key) -> Option<Charged> {
        let mut kept = self.bookings.of(key).lock();
        kept.chosen.remove(&key);
        kept.asked.remove(&key);
        kept.charged.remove(&key)
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn untrued(&self, charged: Charged, now: impl FnOnce() -> u64) {
        let (limits, _) = self.trued_at(charged.admission());
        limits::untrued(limits, charged, now);
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn kept_cached(&self, held: &HeldDecision<'_>) -> Option<u32> {
        let key = key(held.decision, held.lease)?;
        let kept = self.bookings.of(key).lock();
        kept.charged.get(&key).map(Charged::cached)
    }

    /// Reads the engine clock in microseconds only for a charge that moves.
    #[inline(never)]
    pub(crate) fn settled(
        &self,
        held: &HeldDecision<'_>,
        outcome: &Outcome,
        now: impl FnOnce() -> u64,
    ) {
        if held.lease.side != Side::Single && outcome.side != Side::Decode {
            return;
        }
        if let Some(key) = key(held.decision, held.lease) {
            self.settled_under(key, outcome, now);
        }
    }

    #[inline]
    pub(crate) fn settled_under(&self, key: Key, outcome: &Outcome, now: impl FnOnce() -> u64) {
        let taken = {
            let mut kept = self.bookings.of(key).lock();
            let out = kept.charged.remove(&key);
            out.or_else(|| kept.asked.remove(&key))
        };
        match taken {
            Some(charged)
                if outcome.class == TransportClass::Ok
                    || outcome.tokens_in != 0
                    || outcome.tokens_out != 0 =>
            {
                let (limits, by_kind) = self.trued_at(charged.admission());
                let counts = limits::EndCounts {
                    tokens_in: outcome.tokens_in,
                    tokens_out: outcome.tokens_out,
                    tokens_cached: outcome.tokens_cached,
                };
                let unclean = outcome.class != TransportClass::Ok;
                limits::true_up(limits, by_kind, charged, counts, unclean, now);
            }
            Some(charged) => self.untrued(charged, now),
            None => {}
        }
    }

    pub(crate) fn pair_primary_guard<R>(
        &self,
        key: Option<Key>,
        target: Option<(WorkerId, u16)>,
        is_ahead: bool,
        make_guard: impl FnOnce() -> R,
    ) -> (R, Option<super::AheadState>, bool) {
        if !self.reads_in_flight {
            return (make_guard(), None, false);
        }
        if let Some(key) = key {
            let _defer = super::defer_in_flight_observers();
            let mut kept = self.bookings.of(key).lock();
            let paired = kept
                .booked
                .get_mut(&key)
                .filter(|booking| booking.pools & FIRST_POOL != 0)
                .and_then(|booking| {
                    let member = booking.on[0].clone()?;
                    member
                        .load
                        .live_worker
                        .is_some()
                        .then_some((booking, member))
                });
            if let Some((booking, member)) = paired {
                let worker = (member.worker.0, member.worker.1);
                match booking.in_flight.as_ref() {
                    None => {
                        let state = is_ahead.then(|| super::AheadState::new(Arc::clone(&member)));
                        let guard = {
                            let _tx = member.load.begin_in_flight_tx();
                            let guard = make_guard();
                            member.load.unsent_in_flight.fetch_sub(1, SeqCst);
                            guard
                        };
                        booking.in_flight = Some(match &state {
                            Some(state) => super::UnsentInFlight::Ahead(state.clone()),
                            None => super::UnsentInFlight::Taken,
                        });
                        drop(kept);
                        drop(_defer);
                        let reopened = self.judge_in_flight(worker, Some(&member));
                        return (guard, state, reopened);
                    }
                    Some(super::UnsentInFlight::Ahead(state)) => {
                        let (guard, result_state, replace, took_unit) = {
                            let _tx = member.load.begin_in_flight_tx();
                            if is_ahead && state.join() {
                                #[cfg(test)]
                                super::run_the_ahead_join_step();
                                (make_guard(), Some(state.clone()), false, false)
                            } else {
                                let guard = make_guard();
                                let took_unit = state.finish_booking(false);
                                if took_unit {
                                    member.load.unsent_in_flight.fetch_sub(1, SeqCst);
                                }
                                let next =
                                    is_ahead.then(|| super::AheadState::new(Arc::clone(&member)));
                                (guard, next, true, took_unit)
                            }
                        };
                        if replace {
                            booking.in_flight = Some(match &result_state {
                                Some(next) => super::UnsentInFlight::Ahead(next.clone()),
                                None => super::UnsentInFlight::Taken,
                            });
                        }
                        drop(kept);
                        drop(_defer);
                        let reopened = self.judge_in_flight(worker, took_unit.then_some(&member));
                        return (guard, result_state, reopened);
                    }
                    Some(super::UnsentInFlight::Taken) => {}
                }
                drop(kept);
            }
        }
        let guard = make_guard();
        let reopened = target.is_some_and(|worker| self.judge_in_flight(worker, None));
        (guard, None, reopened)
    }

    pub(crate) fn judge_in_flight_for(&self, worker: (WorkerId, u16)) -> bool {
        self.judge_in_flight(worker, None)
    }

    /// Returns whether any stale-cross revalidation cleared an overload mark and owed a wake.
    fn judge_in_flight(&self, worker: (WorkerId, u16), but: Option<&Arc<Since>>) -> bool {
        let mut reopened = false;
        if let Some(members) = self.senders.load().get(&worker) {
            for since in &**members {
                if since.load.live_worker.is_some()
                    && !but.is_some_and(|but| Arc::ptr_eq(but, since))
                {
                    reopened |= since.judged();
                }
            }
        }
        reopened
    }

    /// A member that reopens owes its waiting tickets a wake, which the caller hands on.
    pub(crate) fn rejudge_in_flight(&self, worker: (WorkerId, u16)) {
        if let Some(members) = self.senders.load().get(&worker) {
            for since in &**members {
                if since.load.live_worker.is_some() {
                    since.rejudged();
                }
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn in_flight_of(&self, worker: (WorkerId, u16)) -> Vec<i64> {
        self.senders
            .load()
            .get(&worker)
            .map_or_else(Vec::new, |members| {
                members
                    .iter()
                    .filter(|since| since.load.live_worker.is_some())
                    .map(|since| since.load.in_flight())
                    .collect()
            })
    }

    pub(crate) fn room(
        &self,
        engine: &Engine,
        name: &str,
        model: &str,
        phase: Phase,
    ) -> Option<Arc<LoadLimits>> {
        let (admission, ..) = engine.admission_for(model, phase)?;
        let of = self.admissions.get(admission)?;
        if *of.name != *name || !of.hold.enforce {
            return None;
        }
        self.load_limits(admission, model)
    }
}

#[cfg(test)]
#[path = "../../../../tests/unit/engine/framework/admission/booked/tests.rs"]
pub(crate) mod tests;
