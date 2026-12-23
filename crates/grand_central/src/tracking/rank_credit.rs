//! The credit of the sends to one rank since its last report.

#[cfg(feature = "in-process")]
use std::sync::atomic::fence;
use std::{
    cell::Cell,
    collections::VecDeque,
    sync::atomic::{AtomicI64, AtomicU16, AtomicU32, AtomicU64, AtomicUsize, Ordering},
};

use parking_lot::{Mutex, MutexGuard};

#[cfg(feature = "in-process")]
use crate::load::load_report::OverlapCap;
use crate::{
    engine::view::{tokens_or_text, WorkerId},
    tracking::lease::Lease,
};

mod credits;
mod table;

#[cfg(feature = "in-process")]
pub(crate) use self::credits::RankSend;
pub(crate) use self::{
    credits::Credits,
    table::{RankRows, RankTable},
};

/// Locks go a lane's, then the folds'; a record holds one lane alone, and no lock of the row is
/// taken behind its folds' lock.
#[derive(Debug)]
pub(crate) struct RankCredit {
    /// The held token-work in the high bits and the held requests in the low
    /// [`REQUEST_BITS`]: one word, so a reader never sees a torn pair.
    held: AtomicU64,
    /// Raised behind the held word and lowered ahead of it ([`Self::held_word`]).
    unsized_held: AtomicU16,
    estimated_held: AtomicU64,
    /// The lowest of the lanes' front instants and the folds', `u64::MAX` for none: never above
    /// a lane's front, and at most [`READ_CALLED_FOR`] where a read is called for.
    oldest_micros: AtomicU64,
    /// [`Self::oldest_micros`] by the row's dispatches alone: where a release has work from.
    release_from: AtomicU64,
    /// Newest report's publication number and, in the low [`DONE_BITS`], requests ended behind it.
    done: AtomicU64,
    /// The dispatches the folds hold, for a reader without the folds' lock. Stored under every
    /// lane's lock, so a reader under one finds it as the last settle or release left it.
    folded: AtomicU32,
    folds: Mutex<Folds>,
    lanes: [DispatchLane; DISPATCH_LANES],
}

/// The top bit marks an estimate, so either size is held under 2^31 (a larger one as the largest
/// under it).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SendSize(u32);

impl SendSize {
    const ESTIMATE: u32 = 1 << 31;
    const MOST: u32 = Self::ESTIMATE - 1;

    /// One of no tokens stated no size: it is held as an estimate of none.
    pub(crate) const fn stated(tokens: u32) -> Self {
        match tokens {
            0 => Self(Self::ESTIMATE),
            tokens if tokens > Self::MOST => Self(Self::MOST),
            tokens => Self(tokens),
        }
    }

    pub(crate) const fn estimated(estimate: u32) -> Self {
        let held = if estimate > Self::MOST {
            Self::MOST
        } else {
            estimate
        };
        Self(Self::ESTIMATE | held)
    }

    pub(crate) const fn of(lease: &Lease) -> Self {
        Self::stating(lease.tokens, lease.bytes)
    }

    pub(crate) const fn stating(tokens: u32, bytes: u32) -> Self {
        match tokens {
            0 => Self::estimated(tokens_or_text(0, bytes)),
            tokens => Self::stated(tokens),
        }
    }

    const fn is_unsized(self) -> bool {
        self.0 & Self::ESTIMATE != 0
    }

    pub(crate) const fn tokens(self) -> u32 {
        if self.is_unsized() {
            0
        } else {
            self.0
        }
    }

    pub(crate) const fn estimate(self) -> u32 {
        if self.is_unsized() {
            self.0 & Self::MOST
        } else {
            0
        }
    }

    #[cfg(feature = "in-process")]
    pub(crate) const fn read(self) -> u32 {
        self.0 & Self::MOST
    }
}
#[cfg(feature = "in-process")]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct OverlapRead {
    pub sent: SentCredit,
    pub est: u64,
    pub matched: u64,
    pub matched_reqs: u32,
    pub rem: u64,
    pub ended: u32,
}

#[cfg(all(test, feature = "in-process"))]
pub(crate) use self::overlap::last_steps as last_overlap_steps;
#[cfg(feature = "in-process")]
pub(crate) use self::overlap::OverlapBuf;

#[cfg(feature = "in-process")]
mod overlap {
    #[cfg(test)]
    use std::cell::Cell;
    use std::cmp::Reverse;

    use crate::load::load_report::OverlapCap;

    #[cfg(test)]
    thread_local! {
        static LAST_STEPS: Cell<u32> = const { Cell::new(0) };
    }

    #[cfg(test)]
    pub(crate) fn last_steps() -> u32 {
        LAST_STEPS.with(Cell::get)
    }

    #[derive(Clone, Copy, Default)]
    pub(super) struct BulkFold {
        pub b: u32,
        pub w: u64,
        pub count: u32,
    }

    #[derive(Clone, Copy, Default)]
    pub(super) struct HetFold {
        pub b: u32,
        pub total_w: u64,
        pub min_w: u64,
        pub max_w: u64,
        pub count: u32,
    }

    #[derive(Clone, Copy, Default)]
    struct CapWork {
        used_r: u32,
        tok_sum: u64,
        matched: u64,
    }

    const TOP_K: usize = 3;

    #[derive(Default)]
    pub(crate) struct OverlapBuf {
        pub(super) sends: Vec<(u32, u64)>,
        assign: Vec<u32>,
        top_assign: [Vec<u32>; TOP_K],
        work: Vec<CapWork>,
        order_w: Vec<usize>,
        order_ba: Vec<usize>,
        order_d: Vec<usize>,
        non_depth: Vec<usize>,
        depth_caps: Vec<usize>,
        depth_used: Vec<u32>,
        in_depth: Vec<u8>,
        reps: Vec<usize>,
        rep_off: Vec<usize>,
        cap_seq: Vec<usize>,
        open_w: Vec<usize>,
        bulk_work: Vec<CapWork>,
    }

    impl OverlapBuf {
        pub(crate) const fn new() -> Self {
            Self {
                sends: Vec::new(),
                assign: Vec::new(),
                top_assign: [Vec::new(), Vec::new(), Vec::new()],
                work: Vec::new(),
                order_w: Vec::new(),
                order_ba: Vec::new(),
                order_d: Vec::new(),
                non_depth: Vec::new(),
                depth_caps: Vec::new(),
                depth_used: Vec::new(),
                in_depth: Vec::new(),
                reps: Vec::new(),
                rep_off: Vec::new(),
                cap_seq: Vec::new(),
                open_w: Vec::new(),
                bulk_work: Vec::new(),
            }
        }

        fn prepare(&mut self, n: usize, m: usize) {
            let reserve_to = |v: &mut Vec<usize>, cap: usize| {
                if v.capacity() < cap {
                    v.reserve(cap - v.len());
                }
            };
            if self.assign.capacity() < n {
                self.assign.reserve(n - self.assign.len());
            }
            for top in &mut self.top_assign {
                if top.capacity() < n {
                    top.reserve(n - top.len());
                }
            }
            if self.work.capacity() < m {
                self.work.reserve(m - self.work.len());
            }
            if self.bulk_work.capacity() < m {
                self.bulk_work.reserve(m - self.bulk_work.len());
            }
            reserve_to(&mut self.order_w, n);
            reserve_to(&mut self.order_ba, n);
            reserve_to(&mut self.order_d, n);
            reserve_to(&mut self.non_depth, m);
            reserve_to(&mut self.depth_caps, m);
            if self.depth_used.capacity() < m {
                self.depth_used.reserve(m - self.depth_used.len());
            }
            if self.in_depth.capacity() < n {
                self.in_depth.reserve(n - self.in_depth.len());
            }
            reserve_to(&mut self.reps, 4 * m + 8);
            reserve_to(&mut self.rep_off, m + 2);
            reserve_to(&mut self.cap_seq, m);
            reserve_to(&mut self.open_w, m + 1);
        }
    }

    #[derive(Clone, Copy)]
    pub(super) struct MatchBest {
        pub delta: i128,
        pub matched: u64,
        pub reqs: u64,
        pub rem: u64,
    }

    impl MatchBest {
        #[inline]
        pub(super) fn better(self, other: Self) -> bool {
            (self.delta, Reverse(self.matched), self.reqs)
                < (other.delta, Reverse(other.matched), other.reqs)
        }
    }

    #[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
    struct PotKey {
        delta: i128,
        rev_matched: Reverse<u64>,
        reqs: u64,
        waste: u64,
        rev_uslack: Reverse<u64>,
    }

    struct State {
        m_cnt: u64,
        m_ph: u64,
        m_req: u64,
        waste: u64,
        uslack: u64,
    }

    struct Ctx<'a> {
        caps: &'a [OverlapCap],
        sends: &'a [(u32, u64)],
        bulks: &'a [BulkFold],
        s_req: u64,
        p_tot: u64,
        mean_u: u64,
        unacct: Option<(u32, u64, u32)>,
        has_depth: bool,
        depth_tot: u32,
        max_req0: Option<usize>,
        non_depth: &'a [usize],
        depth_caps: &'a [usize],
        order_w: &'a [usize],
        order_ba: &'a [usize],
        order_d: &'a [usize],
    }

    impl Ctx<'_> {
        #[inline]
        fn score(&self, m_cnt: u64, m_ph: u64, m_req: u64) -> MatchBest {
            let matched = m_cnt + m_ph;
            let ph_left = self.p_tot.saturating_sub(m_ph);
            let rem = self.unacct.map_or(0, |(inf, k, m)| {
                let d = (k + self.s_req).saturating_sub(m_req);
                (u64::from(inf).saturating_sub(d) * u64::from(m)).saturating_sub(ph_left)
            });
            MatchBest {
                delta: i128::from(rem) - i128::from(matched),
                matched,
                reqs: m_req,
                rem,
            }
        }

        #[inline]
        fn cap_pot(&self, j: usize, ur: u32, ts: u64) -> (u64, u64) {
            let c = self.caps[j];
            let waste = ts.saturating_sub(c.cap);
            let uslack = if ts < c.cap && (c.reqs == 0 || ur < c.reqs) {
                c.cap - ts
            } else {
                0
            };
            (waste, uslack)
        }

        #[inline]
        fn init_state(&self, assign: &mut [u32], work: &mut [CapWork]) -> State {
            assign.fill(self.caps.len() as u32);
            work.fill(CapWork::default());
            let uslack = self
                .non_depth
                .iter()
                .fold(0u64, |acc, &j| acc.saturating_add(self.caps[j].cap));
            State {
                m_cnt: 0,
                m_ph: 0,
                m_req: 0,
                waste: 0,
                uslack,
            }
        }

        #[inline]
        fn apply_nd(
            &self,
            st: &mut State,
            assign: &mut [u32],
            work: &mut [CapWork],
            i: usize,
            dst: u32,
        ) {
            let m = self.caps.len() as u32;
            let src = assign[i];
            if src == dst {
                return;
            }
            let w = self.sends[i].1;
            if src != m {
                let s = src as usize;
                let c = self.caps[s];
                let (ow, ous) = self.cap_pot(s, work[s].used_r, work[s].tok_sum);
                if c.reqs > 0 {
                    work[s].used_r -= 1;
                    st.m_req -= 1;
                }
                work[s].tok_sum -= w;
                let nm = work[s].tok_sum.min(c.cap);
                let dm = work[s].matched - nm;
                work[s].matched = nm;
                if c.ph {
                    st.m_ph -= dm;
                } else {
                    st.m_cnt -= dm;
                }
                let (nw, nus) = self.cap_pot(s, work[s].used_r, work[s].tok_sum);
                st.waste = st.waste - ow + nw;
                st.uslack = st.uslack - ous + nus;
            }
            assign[i] = dst;
            if dst != m {
                let d = dst as usize;
                let c = self.caps[d];
                let (ow, ous) = self.cap_pot(d, work[d].used_r, work[d].tok_sum);
                if c.reqs > 0 {
                    work[d].used_r += 1;
                    st.m_req += 1;
                }
                work[d].tok_sum += w;
                let nm = work[d].tok_sum.min(c.cap);
                let dm = nm - work[d].matched;
                work[d].matched = nm;
                if c.ph {
                    st.m_ph += dm;
                } else {
                    st.m_cnt += dm;
                }
                let (nw, nus) = self.cap_pot(d, work[d].used_r, work[d].tok_sum);
                st.waste = st.waste - ow + nw;
                st.uslack = st.uslack - ous + nus;
            }
        }

        fn apply_bulks(
            &self,
            (mut m_cnt, mut m_ph, mut m_req): (u64, u64, u64),
            work: &[CapWork],
            depth_used: &[u32],
            bulk_work: &mut [CapWork],
            steps: &mut u32,
        ) -> MatchBest {
            if self.bulks.is_empty() {
                return self.score(m_cnt, m_ph, m_req);
            }
            bulk_work.copy_from_slice(work);
            for (di, &j) in self.depth_caps.iter().enumerate() {
                bulk_work[j].used_r = depth_used[di];
            }
            let r0 = self.unacct.map_or(u64::MAX, |(inf, k, _)| {
                (k + self.s_req).saturating_sub(u64::from(inf))
            });
            for &bf in self.bulks {
                let mut avail = bf.count;
                if avail == 0 {
                    continue;
                }
                for phase in 0..3u8 {
                    if avail == 0 {
                        break;
                    }
                    for (j, &c) in self.caps.iter().enumerate().skip(bf.b as usize) {
                        if avail == 0 {
                            break;
                        }
                        let match_phase = match phase {
                            0 => c.reqs > 0 && !c.depth,
                            1 => c.reqs == 0 && !c.ph,
                            _ => c.ph || c.depth,
                        };
                        if !match_phase {
                            continue;
                        }
                        *steps = steps.saturating_add(1);
                        if c.depth {
                            let rem_r = c.reqs.saturating_sub(bulk_work[j].used_r);
                            let take = avail.min(rem_r);
                            if take > 0 {
                                bulk_work[j].used_r += take;
                                m_req += u64::from(take);
                                m_cnt += u64::from(take).saturating_mul(bf.w.min(self.mean_u));
                                avail -= take;
                            }
                            continue;
                        }
                        let rem_cap = c.cap.saturating_sub(bulk_work[j].tok_sum);
                        if rem_cap == 0 || bf.w == 0 {
                            continue;
                        }
                        if c.reqs == 0 {
                            let need = rem_cap.div_ceil(bf.w).min(u64::from(u32::MAX)) as u32;
                            let take = avail.min(need);
                            let dm = (u64::from(take).saturating_mul(bf.w)).min(rem_cap);
                            bulk_work[j].tok_sum += u64::from(take).saturating_mul(bf.w);
                            bulk_work[j].matched += dm;
                            if c.ph {
                                m_ph += dm;
                            } else {
                                m_cnt += dm;
                            }
                            avail -= take;
                        } else {
                            let rem_r = c.reqs.saturating_sub(bulk_work[j].used_r);
                            if rem_r == 0 {
                                continue;
                            }
                            let max_k = avail
                                .min(rem_r)
                                .min(rem_cap.div_ceil(bf.w).min(u64::from(u32::MAX)) as u32);
                            let k_floor = (rem_cap / bf.w).min(u64::from(max_k)) as u32;
                            let k_r0 = r0.saturating_sub(m_req).min(u64::from(max_k)) as u32;
                            let mut best_k = 0u32;
                            let mut best_sc = self.score(m_cnt, m_ph, m_req);
                            for k in [k_r0, k_floor, max_k] {
                                if k == 0 {
                                    continue;
                                }
                                let dm = (u64::from(k).saturating_mul(bf.w)).min(rem_cap);
                                let sc = self.score(m_cnt + dm, m_ph, m_req + u64::from(k));
                                if sc.better(best_sc) {
                                    best_sc = sc;
                                    best_k = k;
                                }
                            }
                            if best_k > 0 {
                                let dm = (u64::from(best_k).saturating_mul(bf.w)).min(rem_cap);
                                bulk_work[j].used_r += best_k;
                                bulk_work[j].tok_sum += u64::from(best_k).saturating_mul(bf.w);
                                bulk_work[j].matched += dm;
                                m_cnt += dm;
                                m_req += u64::from(best_k);
                                avail -= best_k;
                            }
                        }
                    }
                }
            }
            self.score(m_cnt, m_ph, m_req)
        }

        fn depth_eval(
            &self,
            st: &State,
            (assign, work): (&[u32], &[CapWork]),
            depth_used: &mut [u32],
            bulk_work: &mut [CapWork],
            drain_mode: u8,
            steps: &mut u32,
        ) -> (MatchBest, u64, u32) {
            let m = self.caps.len() as u32;
            let max_r0 = self.max_req0.map_or(u32::MAX, |j| j as u32);
            let du = &mut depth_used[..self.depth_caps.len()];
            du.fill(0);
            let (mut dm_cnt, mut dm_req) = (0u64, 0u32);
            for &i in self.order_d {
                if assign[i] != m {
                    continue;
                }
                let (b, w) = self.sends[i];
                if drain_mode == 1 && b <= max_r0 && w < self.mean_u {
                    continue;
                }
                if drain_mode == 2 && b <= max_r0 {
                    continue;
                }
                for (di, &j) in self.depth_caps.iter().enumerate() {
                    *steps = steps.saturating_add(1);
                    if j as u32 >= b && du[di] < self.caps[j].reqs {
                        du[di] += 1;
                        dm_req += 1;
                        dm_cnt += w.min(self.mean_u);
                        break;
                    }
                }
                if dm_req >= self.depth_tot {
                    break;
                }
            }
            let sc = self.apply_bulks(
                (st.m_cnt + dm_cnt, st.m_ph, st.m_req + u64::from(dm_req)),
                work,
                du,
                bulk_work,
                steps,
            );
            (sc, dm_cnt, dm_req)
        }

        fn eval_key(
            &self,
            st: &State,
            assign: &[u32],
            work: &[CapWork],
            depth_used: &mut [u32],
            bulk_work: &mut [CapWork],
            steps: &mut u32,
        ) -> (PotKey, MatchBest) {
            let sc = if self.has_depth {
                let (mut best, dm_cnt, dm_req) =
                    self.depth_eval(st, (assign, work), depth_used, bulk_work, 0, steps);
                if self.max_req0.is_some() && self.unacct.is_some() {
                    if dm_req < self.depth_tot || dm_cnt < u64::from(dm_req) * self.mean_u {
                        let (sc1, _, _) =
                            self.depth_eval(st, (assign, work), depth_used, bulk_work, 1, steps);
                        if sc1.better(best) {
                            best = sc1;
                        }
                    }
                    let (sc2, _, _) =
                        self.depth_eval(st, (assign, work), depth_used, bulk_work, 2, steps);
                    if sc2.better(best) {
                        best = sc2;
                    }
                }
                best
            } else {
                self.apply_bulks((st.m_cnt, st.m_ph, st.m_req), work, &[], bulk_work, steps)
            };
            let key = PotKey {
                delta: sc.delta,
                rev_matched: Reverse(sc.matched),
                reqs: sc.reqs,
                waste: st.waste,
                rev_uslack: Reverse(st.uslack),
            };
            (key, sc)
        }

        fn start_depth_first(
            &self,
            ph_w: u64,
            assign: &mut [u32],
            work: &mut [CapWork],
            (depth_used, in_depth, bulk_work): (&mut [u32], &mut [u8], &mut [CapWork]),
            steps: &mut u32,
        ) -> (PotKey, MatchBest, State) {
            let mut st = self.init_state(assign, work);
            let m = self.caps.len() as u32;
            in_depth.fill(0);
            let du = &mut depth_used[..self.depth_caps.len()];
            du.fill(0);
            let (mut dm_cnt, mut dm_req) = (0u64, 0u32);
            for &i in self.order_d {
                let (b, w) = self.sends[i];
                for (di, &j) in self.depth_caps.iter().enumerate() {
                    *steps = steps.saturating_add(1);
                    if j as u32 >= b && du[di] < self.caps[j].reqs {
                        du[di] += 1;
                        dm_req += 1;
                        dm_cnt += w.min(self.mean_u);
                        in_depth[i] = 1;
                        break;
                    }
                }
                if dm_req >= self.depth_tot {
                    break;
                }
            }
            for &idx in self.order_w {
                if in_depth[idx] != 0 {
                    continue;
                }
                let (b, w) = self.sends[idx];
                let cur = self.score(st.m_cnt + dm_cnt, st.m_ph, st.m_req + u64::from(dm_req));
                let mut best_k = (
                    cur.delta,
                    Reverse(cur.matched),
                    ph_w * st.m_ph,
                    cur.reqs,
                    u64::MAX,
                    9u8,
                    u32::MAX,
                    Reverse(0u64),
                    usize::MAX,
                );
                let mut best_j = m;
                for &j in self.non_depth {
                    let c = self.caps[j];
                    if (j as u32) < b || (c.reqs > 0 && work[j].used_r >= c.reqs) {
                        continue;
                    }
                    *steps = steps.saturating_add(1);
                    let dm = (work[j].tok_sum + w).min(c.cap) - work[j].matched;
                    let (nc, np, nr) = if c.ph {
                        (
                            st.m_cnt + dm_cnt,
                            st.m_ph + dm,
                            st.m_req + u64::from(dm_req),
                        )
                    } else {
                        (
                            st.m_cnt + dm_cnt + dm,
                            st.m_ph,
                            st.m_req + u64::from(dm_req) + u64::from(c.reqs > 0),
                        )
                    };
                    let cs = self.score(nc, np, nr);
                    let ck = (
                        cs.delta,
                        Reverse(cs.matched),
                        ph_w * np,
                        cs.reqs,
                        w.saturating_sub(dm),
                        u8::from(c.reqs == 0),
                        c.reqs,
                        Reverse(c.cap),
                        j,
                    );
                    if ck < best_k {
                        best_k = ck;
                        best_j = j as u32;
                    }
                }
                if best_j != m {
                    self.apply_nd(&mut st, assign, work, idx, best_j);
                }
            }
            let (k, sc) = self.eval_key(&st, assign, work, depth_used, bulk_work, steps);
            (k, sc, st)
        }

        fn start_send(
            &self,
            (order, regime, best_fit): (Option<&[usize]>, u8, bool),
            assign: &mut [u32],
            work: &mut [CapWork],
            depth_used: &mut [u32],
            bulk_work: &mut [CapWork],
            steps: &mut u32,
        ) -> (PotKey, MatchBest, State) {
            let mut st = self.init_state(assign, work);
            let m = self.caps.len() as u32;
            let n = self.sends.len();
            let at = |pos: usize| order.map_or(pos, |o| o[pos]);
            let cap_key = |cap: u64| if best_fit { cap } else { u64::MAX - cap };
            match regime {
                2 | 3 => {
                    let lam = self
                        .unacct
                        .filter(|_| regime == 2)
                        .map_or(0i128, |(_, _, mu)| i128::from(mu));
                    for pos in 0..n {
                        let idx = at(pos);
                        let (b, w) = self.sends[idx];
                        let mut best_k = None;
                        let mut best_j = m;
                        for &j in self.non_depth {
                            let c = self.caps[j];
                            if (j as u32) < b || c.ph || (c.reqs > 0 && work[j].used_r >= c.reqs) {
                                continue;
                            }
                            *steps = steps.saturating_add(1);
                            let dm = (work[j].tok_sum + w).min(c.cap) - work[j].matched;
                            let net = i128::from(dm) - if c.reqs > 0 { lam } else { 0 };
                            if net > 0 || (net == 0 && dm > 0 && regime == 3) {
                                let cand = (
                                    Reverse(net),
                                    Reverse(dm),
                                    w.saturating_sub(dm),
                                    u8::from(c.reqs == 0),
                                    c.reqs,
                                    cap_key(c.cap),
                                    j,
                                );
                                if best_k.is_none_or(|bk| cand < bk) {
                                    best_k = Some(cand);
                                    best_j = j as u32;
                                }
                            }
                        }
                        if best_j != m {
                            self.apply_nd(&mut st, assign, work, idx, best_j);
                        }
                    }
                    for &idx in self.order_w {
                        if assign[idx] != m {
                            continue;
                        }
                        let (b, w) = self.sends[idx];
                        let mut best_k = None;
                        let mut best_j = m;
                        for &j in self.non_depth {
                            let c = self.caps[j];
                            if (j as u32) < b || !c.ph {
                                continue;
                            }
                            *steps = steps.saturating_add(1);
                            let dm = (work[j].tok_sum + w).min(c.cap) - work[j].matched;
                            if dm > 0 {
                                let cand = (Reverse(dm), w.saturating_sub(dm), cap_key(c.cap), j);
                                if best_k.is_none_or(|bk| cand < bk) {
                                    best_k = Some(cand);
                                    best_j = j as u32;
                                }
                            }
                        }
                        if best_j != m {
                            self.apply_nd(&mut st, assign, work, idx, best_j);
                        }
                    }
                }
                4 => {
                    depth_used[..self.caps.len()].fill(0);
                    let (mut d_mc, mut d_mr) = (0u64, 0u64);
                    for pos in 0..n {
                        let idx = at(pos);
                        let (b, w) = self.sends[idx];
                        let cur = self.score(st.m_cnt + d_mc, st.m_ph, st.m_req + d_mr);
                        let mut best_k = (
                            cur.delta,
                            Reverse(cur.matched),
                            st.m_ph,
                            cur.reqs,
                            u64::MAX,
                            9u8,
                            u32::MAX,
                            u64::MAX,
                            usize::MAX,
                        );
                        let mut best_j = m;
                        for (j, &c) in self.caps.iter().enumerate().skip(b as usize) {
                            *steps = steps.saturating_add(1);
                            let ck = if c.depth {
                                if depth_used[j] >= c.reqs {
                                    continue;
                                }
                                let dm = w.min(self.mean_u);
                                let cs =
                                    self.score(st.m_cnt + d_mc + dm, st.m_ph, st.m_req + d_mr + 1);
                                (
                                    cs.delta,
                                    Reverse(cs.matched),
                                    st.m_ph,
                                    cs.reqs,
                                    w.saturating_sub(dm),
                                    0u8,
                                    c.reqs,
                                    cap_key(c.cap),
                                    j,
                                )
                            } else {
                                if c.reqs > 0 && work[j].used_r >= c.reqs {
                                    continue;
                                }
                                let dm = (work[j].tok_sum + w).min(c.cap) - work[j].matched;
                                let (nc, np, nr) = if c.ph {
                                    (st.m_cnt + d_mc, st.m_ph + dm, st.m_req + d_mr)
                                } else {
                                    (
                                        st.m_cnt + d_mc + dm,
                                        st.m_ph,
                                        st.m_req + d_mr + u64::from(c.reqs > 0),
                                    )
                                };
                                let cs = self.score(nc, np, nr);
                                (
                                    cs.delta,
                                    Reverse(cs.matched),
                                    np,
                                    cs.reqs,
                                    w.saturating_sub(dm),
                                    u8::from(c.reqs == 0),
                                    c.reqs,
                                    cap_key(c.cap),
                                    j,
                                )
                            };
                            if ck < best_k {
                                best_k = ck;
                                best_j = j as u32;
                            }
                        }
                        if best_j != m {
                            let j = best_j as usize;
                            if self.caps[j].depth {
                                depth_used[j] += 1;
                                d_mr += 1;
                                d_mc += w.min(self.mean_u);
                            } else {
                                self.apply_nd(&mut st, assign, work, idx, best_j);
                            }
                        }
                    }
                }
                _ => {
                    let ph_w = u64::from(regime == 0 && self.unacct.is_some());
                    for pos in 0..n {
                        let idx = at(pos);
                        let (b, w) = self.sends[idx];
                        let cur = self.score(st.m_cnt, st.m_ph, st.m_req);
                        let mut best_k = (
                            cur.delta,
                            Reverse(cur.matched),
                            ph_w * st.m_ph,
                            cur.reqs,
                            u64::MAX,
                            9u8,
                            u32::MAX,
                            u64::MAX,
                            usize::MAX,
                        );
                        let mut best_j = m;
                        for &j in self.non_depth {
                            let c = self.caps[j];
                            if (j as u32) < b || (c.reqs > 0 && work[j].used_r >= c.reqs) {
                                continue;
                            }
                            *steps = steps.saturating_add(1);
                            let dm = (work[j].tok_sum + w).min(c.cap) - work[j].matched;
                            let (nc, np, nr) = if c.ph {
                                (st.m_cnt, st.m_ph + dm, st.m_req)
                            } else {
                                (st.m_cnt + dm, st.m_ph, st.m_req + u64::from(c.reqs > 0))
                            };
                            let cs = self.score(nc, np, nr);
                            let ck = (
                                cs.delta,
                                Reverse(cs.matched),
                                ph_w * np,
                                cs.reqs,
                                w.saturating_sub(dm),
                                u8::from(c.reqs == 0),
                                c.reqs,
                                cap_key(c.cap),
                                j,
                            );
                            if ck < best_k {
                                best_k = ck;
                                best_j = j as u32;
                            }
                        }
                        if best_j != m {
                            self.apply_nd(&mut st, assign, work, idx, best_j);
                        }
                    }
                }
            }
            let (k, sc) = self.eval_key(&st, assign, work, depth_used, bulk_work, steps);
            (k, sc, st)
        }

        #[expect(
            clippy::too_many_arguments,
            reason = "borrows pre-reserved scratch buffers"
        )]
        fn start_edf(
            &self,
            req_lam: Option<u64>,
            by_cut_first: bool,
            send_order: &[usize],
            cap_seq: &mut Vec<usize>,
            assign: &mut [u32],
            work: &mut [CapWork],
            depth_used: &mut [u32],
            bulk_work: &mut [CapWork],
            steps: &mut u32,
        ) -> (PotKey, MatchBest, State) {
            let mut st = self.init_state(assign, work);
            let m = self.caps.len() as u32;
            cap_seq.clear();
            if by_cut_first {
                cap_seq.extend_from_slice(self.non_depth);
            } else {
                cap_seq.extend(
                    self.non_depth
                        .iter()
                        .copied()
                        .filter(|&j| self.caps[j].reqs > 0),
                );
                cap_seq.extend(
                    self.non_depth
                        .iter()
                        .copied()
                        .filter(|&j| self.caps[j].reqs == 0 && !self.caps[j].ph),
                );
                cap_seq.extend(self.non_depth.iter().copied().filter(|&j| self.caps[j].ph));
            }
            for &j in &*cap_seq {
                let c = self.caps[j];
                let req_lim = if c.reqs > 0 { c.reqs } else { u32::MAX };
                for &i in send_order {
                    if work[j].used_r >= req_lim || work[j].tok_sum >= c.cap {
                        break;
                    }
                    if assign[i] != m || self.sends[i].0 > j as u32 {
                        continue;
                    }
                    *steps = steps.saturating_add(1);
                    let w = self.sends[i].1;
                    let dm = w.min(c.cap - work[j].tok_sum);
                    if let Some(lam) = req_lam {
                        let cost = if c.reqs > 0 { lam } else { 0 };
                        if dm <= cost && (lam > 0 || dm == 0) {
                            continue;
                        }
                    } else {
                        let cur = self.score(st.m_cnt, st.m_ph, st.m_req);
                        let (nc, np, nr) = if c.ph {
                            (st.m_cnt, st.m_ph + dm, st.m_req)
                        } else {
                            (st.m_cnt + dm, st.m_ph, st.m_req + u64::from(c.reqs > 0))
                        };
                        if !self.score(nc, np, nr).better(cur) {
                            continue;
                        }
                    }
                    self.apply_nd(&mut st, assign, work, i, j as u32);
                }
            }
            let (k, sc) = self.eval_key(&st, assign, work, depth_used, bulk_work, steps);
            (k, sc, st)
        }

        fn build_reps(
            &self,
            assign: &[u32],
            depth_used: &mut [u32],
            in_depth: &mut [u8],
            reps: &mut Vec<usize>,
            rep_off: &mut Vec<usize>,
        ) {
            let m = self.caps.len();
            let n = self.sends.len();
            if self.has_depth {
                in_depth.fill(0);
                let du = &mut depth_used[..self.depth_caps.len()];
                du.fill(0);
                let mut dm_req = 0u32;
                for &i in self.order_d {
                    if assign[i] as usize != m {
                        continue;
                    }
                    let b = self.sends[i].0;
                    for (di, &j) in self.depth_caps.iter().enumerate() {
                        if j as u32 >= b && du[di] < self.caps[j].reqs {
                            du[di] += 1;
                            dm_req += 1;
                            in_depth[i] = 1;
                            break;
                        }
                    }
                    if dm_req >= self.depth_tot {
                        break;
                    }
                }
            }
            reps.clear();
            rep_off.clear();
            for g in 0..=m {
                rep_off.push(reps.len());
                if g < m && self.caps[g].depth {
                    continue;
                }
                let sub_count = if g == m && self.has_depth { 2usize } else { 1 };
                for sub in 0..sub_count {
                    let mut extrem = [usize::MAX; 4];
                    for i in 0..n {
                        if assign[i] as usize != g {
                            continue;
                        }
                        if g == m && self.has_depth && usize::from(in_depth[i]) != sub {
                            continue;
                        }
                        let (b, w) = self.sends[i];
                        if extrem[0] == usize::MAX {
                            extrem = [i; 4];
                        } else {
                            if w < self.sends[extrem[0]].1 {
                                extrem[0] = i;
                            }
                            if w > self.sends[extrem[1]].1 {
                                extrem[1] = i;
                            }
                            if (b, w) < self.sends[extrem[2]] {
                                extrem[2] = i;
                            }
                            let (eb, ew) = self.sends[extrem[3]];
                            if (b, Reverse(w)) < (eb, Reverse(ew)) {
                                extrem[3] = i;
                            }
                        }
                    }
                    if extrem[0] != usize::MAX {
                        let start = reps.len();
                        for idx in extrem {
                            if !reps[start..].contains(&idx) {
                                reps.push(idx);
                            }
                        }
                    }
                }
            }
            rep_off.push(reps.len());
        }

        #[expect(
            clippy::too_many_arguments,
            reason = "borrows pre-reserved scratch buffers"
        )]
        fn local_improve(
            &self,
            assign: &mut [u32],
            work: &mut [CapWork],
            depth_used: &mut [u32],
            in_depth: &mut [u8],
            reps: &mut Vec<usize>,
            rep_off: &mut Vec<usize>,
            open_w: &mut Vec<usize>,
            bulk_work: &mut [CapWork],
            steps: &mut u32,
        ) -> MatchBest {
            let m = self.caps.len();
            let m_u32 = m as u32;
            let n = self.sends.len();
            work.fill(CapWork::default());
            let mut st = State {
                m_cnt: 0,
                m_ph: 0,
                m_req: 0,
                waste: 0,
                uslack: 0,
            };
            for (i, &dst) in assign.iter().enumerate() {
                if dst != m_u32 {
                    let j = dst as usize;
                    let c = self.caps[j];
                    if c.reqs > 0 {
                        work[j].used_r += 1;
                    }
                    work[j].tok_sum += self.sends[i].1;
                }
            }
            for &j in self.non_depth {
                let c = self.caps[j];
                let mj = work[j].tok_sum.min(c.cap);
                work[j].matched = mj;
                if c.ph {
                    st.m_ph += mj;
                } else {
                    st.m_cnt += mj;
                }
                if c.reqs > 0 {
                    st.m_req += u64::from(work[j].used_r);
                }
                let (w, us) = self.cap_pot(j, work[j].used_r, work[j].tok_sum);
                st.waste += w;
                st.uslack += us;
            }
            let (mut cur_k, mut cur_sc) =
                self.eval_key(&st, assign, work, depth_used, bulk_work, steps);
            let max_rounds = (m + 2).min(8);
            for _ in 0..max_rounds {
                let mut improved = false;
                if n <= 32 {
                    for i in 0..n {
                        let b = self.sends[i].0;
                        let src = assign[i];
                        let (mut best_dst, mut best_k, mut best_sc) = (src, cur_k, cur_sc);
                        if src != m_u32 {
                            self.apply_nd(&mut st, assign, work, i, m_u32);
                            *steps = steps.saturating_add(1);
                            let (k0, sc0) =
                                self.eval_key(&st, assign, work, depth_used, bulk_work, steps);
                            if k0 < best_k {
                                (best_k, best_sc, best_dst) = (k0, sc0, m_u32);
                            }
                            self.apply_nd(&mut st, assign, work, i, src);
                        }
                        for &dst in self.non_depth {
                            let d32 = dst as u32;
                            let c = self.caps[dst];
                            if d32 < b || d32 == src || (c.reqs > 0 && work[dst].used_r >= c.reqs) {
                                continue;
                            }
                            self.apply_nd(&mut st, assign, work, i, d32);
                            *steps = steps.saturating_add(1);
                            let (k1, sc1) =
                                self.eval_key(&st, assign, work, depth_used, bulk_work, steps);
                            if k1 < best_k {
                                (best_k, best_sc, best_dst) = (k1, sc1, d32);
                            }
                            self.apply_nd(&mut st, assign, work, i, src);
                        }
                        if best_dst != src {
                            self.apply_nd(&mut st, assign, work, i, best_dst);
                            (cur_k, cur_sc) = (best_k, best_sc);
                            improved = true;
                        }
                    }
                } else {
                    self.build_reps(assign, depth_used, in_depth, reps, rep_off);
                    for &i in &*reps {
                        let b = self.sends[i].0;
                        let src = assign[i];
                        let (mut best_dst, mut best_k, mut best_sc) = (src, cur_k, cur_sc);
                        if src != m_u32 {
                            self.apply_nd(&mut st, assign, work, i, m_u32);
                            *steps = steps.saturating_add(1);
                            let (k0, sc0) =
                                self.eval_key(&st, assign, work, depth_used, bulk_work, steps);
                            if k0 < best_k {
                                (best_k, best_sc, best_dst) = (k0, sc0, m_u32);
                            }
                            self.apply_nd(&mut st, assign, work, i, src);
                        }
                        for &dst in self.non_depth {
                            let d32 = dst as u32;
                            let c = self.caps[dst];
                            if d32 < b || d32 == src || (c.reqs > 0 && work[dst].used_r >= c.reqs) {
                                continue;
                            }
                            self.apply_nd(&mut st, assign, work, i, d32);
                            *steps = steps.saturating_add(1);
                            let (k1, sc1) =
                                self.eval_key(&st, assign, work, depth_used, bulk_work, steps);
                            if k1 < best_k {
                                (best_k, best_sc, best_dst) = (k1, sc1, d32);
                            }
                            self.apply_nd(&mut st, assign, work, i, src);
                        }
                        if best_dst != src {
                            self.apply_nd(&mut st, assign, work, i, best_dst);
                            (cur_k, cur_sc) = (best_k, best_sc);
                            improved = true;
                        }
                    }
                }
                if improved {
                    continue;
                }

                self.build_reps(assign, depth_used, in_depth, reps, rep_off);
                let (mut best_k, mut best_sc) = (cur_k, cur_sc);
                let mut best_swap = None;
                for (iu, &u) in self.non_depth.iter().enumerate() {
                    let ru = rep_off[u]..rep_off[u + 1];
                    if ru.is_empty() {
                        continue;
                    }
                    let u32_u = u as u32;
                    for iv in (iu + 1)..=self.non_depth.len() {
                        let v = if iv == self.non_depth.len() {
                            m
                        } else {
                            self.non_depth[iv]
                        };
                        let rv = rep_off[v]..rep_off[v + 1];
                        if rv.is_empty() {
                            continue;
                        }
                        let v32 = v as u32;
                        for r1 in ru.clone() {
                            let i1 = reps[r1];
                            if v != m && self.sends[i1].0 > v32 {
                                continue;
                            }
                            for r2 in rv.clone() {
                                let i2 = reps[r2];
                                if self.sends[i2].0 > u32_u
                                    || (v != m && self.sends[i1].1 == self.sends[i2].1)
                                {
                                    continue;
                                }
                                *steps = steps.saturating_add(1);
                                self.apply_nd(&mut st, assign, work, i1, m_u32);
                                self.apply_nd(&mut st, assign, work, i2, u32_u);
                                if v != m {
                                    self.apply_nd(&mut st, assign, work, i1, v32);
                                }
                                let (kw, scw) =
                                    self.eval_key(&st, assign, work, depth_used, bulk_work, steps);
                                if kw < best_k {
                                    (best_k, best_sc, best_swap) =
                                        (kw, scw, Some((i1, u32_u, i2, v32)));
                                }
                                if v != m {
                                    self.apply_nd(&mut st, assign, work, i1, m_u32);
                                }
                                self.apply_nd(&mut st, assign, work, i2, v32);
                                self.apply_nd(&mut st, assign, work, i1, u32_u);
                            }
                        }
                    }
                }
                if let Some((i1, u32_u, i2, v32)) = best_swap {
                    self.apply_nd(&mut st, assign, work, i1, m_u32);
                    self.apply_nd(&mut st, assign, work, i2, u32_u);
                    if v32 != m_u32 {
                        self.apply_nd(&mut st, assign, work, i1, v32);
                    }
                    (cur_k, cur_sc) = (best_k, best_sc);
                    if n > 32 {
                        for &i in self.order_w {
                            if assign[i] != m_u32 {
                                continue;
                            }
                            let b = self.sends[i].0;
                            for dst in [u32_u, v32] {
                                if dst == m_u32 || dst < b {
                                    continue;
                                }
                                let d = dst as usize;
                                let c = self.caps[d];
                                if (c.reqs > 0 && work[d].used_r >= c.reqs)
                                    || work[d].tok_sum >= c.cap
                                {
                                    continue;
                                }
                                self.apply_nd(&mut st, assign, work, i, dst);
                                let (kr, scr) =
                                    self.eval_key(&st, assign, work, depth_used, bulk_work, steps);
                                if kr < cur_k {
                                    (cur_k, cur_sc) = (kr, scr);
                                    break;
                                }
                                self.apply_nd(&mut st, assign, work, i, m_u32);
                            }
                        }
                    }
                    continue;
                }

                open_w.clear();
                for &w in self.non_depth {
                    let c = self.caps[w];
                    if work[w].tok_sum < c.cap && (c.reqs == 0 || work[w].used_r < c.reqs) {
                        open_w.push(w);
                        if open_w.len() >= 4 {
                            break;
                        }
                    }
                }
                open_w.push(m);

                let mut best_mv: Option<(u8, usize, u32, usize, u32, u32)> = None;
                let rm = rep_off[m]..rep_off[m + 1];
                for &u in self.non_depth {
                    let ru = rep_off[u]..rep_off[u + 1];
                    if ru.is_empty() {
                        continue;
                    }
                    let u32_u = u as u32;
                    for &v in self.non_depth {
                        if v == u {
                            continue;
                        }
                        let v32 = v as u32;
                        let cv = self.caps[v];
                        let v_room = cv.reqs == 0 || work[v].used_r < cv.reqs;
                        let rv = rep_off[v]..rep_off[v + 1];
                        for r1 in ru.clone() {
                            let i1 = reps[r1];
                            if v_room {
                                for r2 in rm.clone() {
                                    let i2 = reps[r2];
                                    if self.sends[i2].0 <= v32 {
                                        *steps = steps.saturating_add(1);
                                        self.apply_nd(&mut st, assign, work, i1, m_u32);
                                        self.apply_nd(&mut st, assign, work, i2, v32);
                                        let (k2, sc2) = self.eval_key(
                                            &st, assign, work, depth_used, bulk_work, steps,
                                        );
                                        if k2 < best_k {
                                            (best_k, best_sc, best_mv) =
                                                (k2, sc2, Some((0, i1, u32_u, i2, v32, m_u32)));
                                        }
                                        self.apply_nd(&mut st, assign, work, i2, m_u32);
                                        self.apply_nd(&mut st, assign, work, i1, u32_u);
                                    }
                                    if self.sends[i1].0 <= v32 && self.sends[i2].0 <= u32_u {
                                        *steps = steps.saturating_add(1);
                                        self.apply_nd(&mut st, assign, work, i1, v32);
                                        self.apply_nd(&mut st, assign, work, i2, u32_u);
                                        let (k2, sc2) = self.eval_key(
                                            &st, assign, work, depth_used, bulk_work, steps,
                                        );
                                        if k2 < best_k {
                                            (best_k, best_sc, best_mv) =
                                                (k2, sc2, Some((1, i1, u32_u, i2, v32, m_u32)));
                                        }
                                        self.apply_nd(&mut st, assign, work, i2, m_u32);
                                        self.apply_nd(&mut st, assign, work, i1, u32_u);
                                    }
                                }
                            }
                            if self.sends[i1].0 <= v32 && !rv.is_empty() {
                                for r2 in rv.clone() {
                                    let i2 = reps[r2];
                                    for &w in &*open_w {
                                        if w == u || w == v {
                                            continue;
                                        }
                                        let w32 = w as u32;
                                        if w != m && self.sends[i2].0 > w32 {
                                            continue;
                                        }
                                        *steps = steps.saturating_add(1);
                                        self.apply_nd(&mut st, assign, work, i2, w32);
                                        self.apply_nd(&mut st, assign, work, i1, v32);
                                        let (k2, sc2) = self.eval_key(
                                            &st, assign, work, depth_used, bulk_work, steps,
                                        );
                                        if k2 < best_k {
                                            (best_k, best_sc, best_mv) =
                                                (k2, sc2, Some((2, i1, u32_u, i2, v32, w32)));
                                        }
                                        self.apply_nd(&mut st, assign, work, i1, u32_u);
                                        self.apply_nd(&mut st, assign, work, i2, v32);
                                    }
                                }
                            }
                        }
                    }
                }
                if let Some((kind, i1, u32_u, i2, v32, w32)) = best_mv {
                    match kind {
                        0 => {
                            self.apply_nd(&mut st, assign, work, i1, m_u32);
                            self.apply_nd(&mut st, assign, work, i2, v32);
                        }
                        1 => {
                            self.apply_nd(&mut st, assign, work, i1, v32);
                            self.apply_nd(&mut st, assign, work, i2, u32_u);
                        }
                        _ => {
                            self.apply_nd(&mut st, assign, work, i2, w32);
                            self.apply_nd(&mut st, assign, work, i1, v32);
                        }
                    }
                    (cur_k, cur_sc) = (best_k, best_sc);
                    continue;
                }
                break;
            }
            cur_sc
        }
    }

    fn match_single_cap(
        c: OverlapCap,
        sends: &[(u32, u64)],
        bulks: &[BulkFold],
        (s_req, p_tot, mean_u): (u64, u64, u64),
        unacct: Option<(u32, u64, u32)>,
        steps: &mut u32,
    ) -> MatchBest {
        let score = |m_cnt: u64, m_ph: u64, m_req: u64| {
            let matched = m_cnt + m_ph;
            let ph_left = p_tot.saturating_sub(m_ph);
            let rem = unacct.map_or(0, |(inf, k, m)| {
                let d = (k + s_req).saturating_sub(m_req);
                (u64::from(inf).saturating_sub(d) * u64::from(m)).saturating_sub(ph_left)
            });
            MatchBest {
                delta: i128::from(rem) - i128::from(matched),
                matched,
                reqs: m_req,
                rem,
            }
        };
        if c.reqs == 0 {
            let mut tot = sends
                .iter()
                .fold(0u64, |acc, &(_, w)| acc.saturating_add(w));
            for &bf in bulks {
                tot = tot.saturating_add(bf.w.saturating_mul(u64::from(bf.count)));
            }
            *steps = steps.saturating_add((sends.len() + bulks.len()) as u32);
            let mj = tot.min(c.cap);
            return if c.ph {
                score(0, mj, 0)
            } else {
                score(mj, 0, 0)
            };
        }
        // Merge sends (sorted w descending) with up to 2 bulks (sorted w descending).
        let mut b_ord = [BulkFold::default(); 2];
        let nb = bulks.len().min(2);
        b_ord[..nb].copy_from_slice(&bulks[..nb]);
        if nb == 2 && b_ord[1].w > b_ord[0].w {
            b_ord.swap(0, 1);
        }
        let mut si = 0usize;
        let mut bi = 0usize;
        let mut b_rem = if nb > 0 { b_ord[0].count } else { 0 };
        if c.depth {
            let mut rem_r = c.reqs;
            let (mut matched, mut reqs) = (0u64, 0u64);
            while rem_r > 0 && (si < sends.len() || bi < nb) {
                *steps = steps.saturating_add(1);
                let take_bulk = bi < nb && (si >= sends.len() || b_ord[bi].w >= sends[si].1);
                if take_bulk {
                    let tk = rem_r.min(b_rem);
                    matched += u64::from(tk).saturating_mul(b_ord[bi].w.min(mean_u));
                    reqs += u64::from(tk);
                    rem_r -= tk;
                    b_rem -= tk;
                    if b_rem == 0 {
                        bi += 1;
                        b_rem = if bi < nb { b_ord[bi].count } else { 0 };
                    }
                } else {
                    matched += sends[si].1.min(mean_u);
                    reqs += 1;
                    rem_r -= 1;
                    si += 1;
                }
            }
            return score(matched, 0, reqs);
        }
        let r0 = unacct.map_or(u64::MAX, |(inf, k, _)| {
            (k + s_req).saturating_sub(u64::from(inf))
        });
        let mut best = score(0, 0, 0);
        let (mut tok, mut r) = (0u64, 0u64);
        let lim = u64::from(c.reqs);
        while r < lim && tok < c.cap && (si < sends.len() || bi < nb) {
            *steps = steps.saturating_add(1);
            let take_bulk = bi < nb && (si >= sends.len() || b_ord[bi].w >= sends[si].1);
            if take_bulk {
                let w = b_ord[bi].w;
                let max_k = (lim - r).min(u64::from(b_rem));
                if w == 0 {
                    bi += 1;
                    b_rem = if bi < nb { b_ord[bi].count } else { 0 };
                    continue;
                }
                let rem_cap = c.cap - tok;
                let k_ceil = rem_cap.div_ceil(w).min(max_k);
                let k_floor = (rem_cap / w).min(max_k);
                let k_r0 = r0.saturating_sub(r).min(k_ceil);
                for k in [k_r0, k_floor, k_ceil] {
                    if k > 0 {
                        let nt = tok.saturating_add(k.saturating_mul(w));
                        let sc = score(nt.min(c.cap), 0, r + k);
                        if sc.better(best) {
                            best = sc;
                        }
                    }
                }
                tok = tok.saturating_add(k_ceil.saturating_mul(w));
                r += k_ceil;
                b_rem = b_rem.saturating_sub(k_ceil as u32);
                if b_rem == 0 {
                    bi += 1;
                    b_rem = if bi < nb { b_ord[bi].count } else { 0 };
                }
            } else {
                tok = tok.saturating_add(sends[si].1);
                r += 1;
                si += 1;
                let sc = score(tok.min(c.cap), 0, r);
                if sc.better(best) {
                    best = sc;
                }
            }
        }
        best
    }

    pub(super) fn match_overlap(
        caps: &[OverlapCap],
        buf: &mut OverlapBuf,
        (bulks, het_folds): (&[BulkFold], &[HetFold]),
        (s_req, p_tot, mean): (u64, u64, Option<u32>),
        unacct: Option<(u32, u64, u32)>,
    ) -> MatchBest {
        let mean_u = u64::from(mean.unwrap_or(0));
        let mut steps = 0u32;
        let mut best = MatchBest {
            delta: i128::MAX,
            matched: 0,
            reqs: u64::MAX,
            rem: 0,
        };
        if !het_folds.is_empty() && caps.iter().any(|c| c.reqs == 0) {
            let mut work_caps = [OverlapCap {
                cutoff: 0,
                cap: 0,
                reqs: 0,
                ph: false,
                depth: false,
            }; 32];
            if caps.len() <= work_caps.len() {
                if het_folds.len() == 1 {
                    let hf = het_folds[0];
                    for (j, &c) in caps.iter().enumerate().skip(hf.b as usize) {
                        if c.reqs != 0 {
                            continue;
                        }
                        work_caps[..caps.len()].copy_from_slice(caps);
                        let add = hf.total_w.min(c.cap);
                        work_caps[j].cap -= add;
                        let p_sub = if c.ph {
                            p_tot.saturating_sub(add)
                        } else {
                            p_tot
                        };
                        let sub = match_core(
                            &work_caps[..caps.len()],
                            buf,
                            bulks,
                            (s_req, p_sub, mean_u),
                            unacct,
                            &mut steps,
                        );
                        let m_tot = sub.matched + add;
                        let cand = MatchBest {
                            delta: i128::from(sub.rem) - i128::from(m_tot),
                            matched: m_tot,
                            reqs: sub.reqs,
                            rem: sub.rem,
                        };
                        if cand.better(best) {
                            best = cand;
                        }
                    }
                } else {
                    let (hf0, hf1) = (het_folds[0], het_folds[1]);
                    for (j0, &c0) in caps.iter().enumerate().skip(hf0.b as usize) {
                        if c0.reqs != 0 {
                            continue;
                        }
                        for (j1, &c1) in caps.iter().enumerate().skip(hf1.b as usize) {
                            if c1.reqs != 0 {
                                continue;
                            }
                            work_caps[..caps.len()].copy_from_slice(caps);
                            let add0 = hf0.total_w.min(work_caps[j0].cap);
                            work_caps[j0].cap -= add0;
                            let add1 = hf1.total_w.min(work_caps[j1].cap);
                            work_caps[j1].cap -= add1;
                            let ph_add = u64::from(c0.ph) * add0 + u64::from(c1.ph) * add1;
                            let sub = match_core(
                                &work_caps[..caps.len()],
                                buf,
                                bulks,
                                (s_req, p_tot.saturating_sub(ph_add), mean_u),
                                unacct,
                                &mut steps,
                            );
                            let m_tot = sub.matched + add0 + add1;
                            let cand = MatchBest {
                                delta: i128::from(sub.rem) - i128::from(m_tot),
                                matched: m_tot,
                                reqs: sub.reqs,
                                rem: sub.rem,
                            };
                            if cand.better(best) {
                                best = cand;
                            }
                        }
                    }
                }
            }
        }
        let mut all_bulks = [BulkFold::default(); 4];
        let mut n_bulks = bulks.len();
        all_bulks[..n_bulks].copy_from_slice(bulks);
        for &hf in het_folds {
            buf.sends.push((hf.b, hf.max_w));
            all_bulks[n_bulks] = BulkFold {
                b: hf.b,
                w: hf.min_w,
                count: hf.count - 1,
            };
            n_bulks += 1;
        }
        let cons = match_core(
            caps,
            buf,
            &all_bulks[..n_bulks],
            (s_req, p_tot, mean_u),
            unacct,
            &mut steps,
        );
        if cons.better(best) {
            best = cons;
        }
        #[cfg(test)]
        LAST_STEPS.with(|c| c.set(steps));
        best
    }

    fn match_core(
        caps: &[OverlapCap],
        buf: &mut OverlapBuf,
        bulks: &[BulkFold],
        (s_req, p_tot, mean_u): (u64, u64, u64),
        unacct: Option<(u32, u64, u32)>,
        steps: &mut u32,
    ) -> MatchBest {
        let m = caps.len();
        buf.sends
            .sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
        let n = buf.sends.len();
        buf.prepare(n, m);
        if m == 0 || (n == 0 && bulks.is_empty()) {
            let rem = unacct.map_or(0, |(inf, k, mu)| {
                let d = k + s_req;
                (u64::from(inf).saturating_sub(d) * u64::from(mu)).saturating_sub(p_tot)
            });
            return MatchBest {
                delta: i128::from(rem),
                matched: 0,
                reqs: 0,
                rem,
            };
        }
        if m == 1 {
            return match_single_cap(
                caps[0],
                &buf.sends,
                bulks,
                (s_req, p_tot, mean_u),
                unacct,
                steps,
            );
        }

        buf.assign.resize(n, m as u32);
        buf.work.resize(m, CapWork::default());
        buf.bulk_work.resize(m, CapWork::default());
        buf.depth_used.resize(m, 0);
        buf.in_depth.resize(n, 0);

        buf.non_depth.clear();
        buf.depth_caps.clear();
        let mut depth_tot = 0u32;
        let mut max_req0 = None;
        for (j, c) in caps.iter().enumerate() {
            if c.depth {
                buf.depth_caps.push(j);
                depth_tot = depth_tot.saturating_add(c.reqs);
            } else {
                buf.non_depth.push(j);
                if c.reqs == 0 {
                    max_req0 = Some(j);
                }
            }
        }
        let has_depth = !buf.depth_caps.is_empty();

        buf.order_w.clear();
        buf.order_w.extend(0..n);
        buf.order_w.sort_unstable_by(|&a, &b| {
            buf.sends[b]
                .1
                .cmp(&buf.sends[a].1)
                .then_with(|| buf.sends[b].0.cmp(&buf.sends[a].0))
        });

        buf.order_ba.clear();
        buf.order_ba.extend(0..n);
        buf.order_ba.sort_unstable_by(|&a, &b| {
            buf.sends[a]
                .0
                .cmp(&buf.sends[b].0)
                .then_with(|| buf.sends[b].1.cmp(&buf.sends[a].1))
        });

        buf.order_d.clear();
        if has_depth {
            buf.order_d.extend(0..n);
            buf.order_d.sort_unstable_by(|&a, &b| {
                buf.sends[b]
                    .1
                    .min(mean_u)
                    .cmp(&buf.sends[a].1.min(mean_u))
                    .then_with(|| buf.sends[a].1.cmp(&buf.sends[b].1))
                    .then_with(|| buf.sends[a].0.cmp(&buf.sends[b].0))
            });
        }

        let ctx = Ctx {
            caps,
            sends: &buf.sends,
            bulks,
            s_req,
            p_tot,
            mean_u,
            unacct,
            has_depth,
            depth_tot,
            max_req0,
            non_depth: &buf.non_depth,
            depth_caps: &buf.depth_caps,
            order_w: &buf.order_w,
            order_ba: &buf.order_ba,
            order_d: &buf.order_d,
        };

        let mut top_keys: [Option<PotKey>; TOP_K] = [None; TOP_K];
        let mut best = MatchBest {
            delta: i128::MAX,
            matched: 0,
            reqs: u64::MAX,
            rem: 0,
        };

        let record_start = |key: PotKey,
                            sc: MatchBest,
                            assign: &[u32],
                            top_keys: &mut [Option<PotKey>; TOP_K],
                            top_assign: &mut [Vec<u32>; TOP_K],
                            best: &mut MatchBest| {
            if sc.better(*best) {
                *best = sc;
            }
            for (s, tk) in top_keys.iter().enumerate() {
                if tk.is_some() && top_assign[s].as_slice() == assign {
                    return;
                }
            }
            let mut slot = None;
            for (s, tk) in top_keys.iter().enumerate() {
                match *tk {
                    None => {
                        slot = Some(s);
                        break;
                    }
                    Some(tk) if key < tk => {
                        slot = Some(s);
                        break;
                    }
                    _ => {}
                }
            }
            if let Some(pos) = slot {
                for s in (pos + 1..TOP_K).rev() {
                    top_keys[s] = top_keys[s - 1];
                    let (lo, hi) = top_assign.split_at_mut(s);
                    hi[0].clear();
                    hi[0].extend_from_slice(&lo[s - 1]);
                }
                top_keys[pos] = Some(key);
                top_assign[pos].clear();
                top_assign[pos].extend_from_slice(assign);
            }
        };

        if n == 0 {
            let st = ctx.init_state(&mut buf.assign, &mut buf.work);
            let (_, sc) = ctx.eval_key(
                &st,
                &buf.assign,
                &buf.work,
                &mut buf.depth_used,
                &mut buf.bulk_work,
                steps,
            );
            return sc;
        }

        for (req_lam, by_cut, use_ba) in [
            (None, false, false),
            (None, true, true),
            (unacct.map(|(_, _, mu)| u64::from(mu)), false, false),
            (unacct.map(|(_, _, mu)| u64::from(mu)), true, true),
        ] {
            let send_order = if use_ba { ctx.order_ba } else { ctx.order_w };
            let (k, sc, _) = ctx.start_edf(
                req_lam,
                by_cut,
                send_order,
                &mut buf.cap_seq,
                &mut buf.assign,
                &mut buf.work,
                &mut buf.depth_used,
                &mut buf.bulk_work,
                steps,
            );
            record_start(
                k,
                sc,
                &buf.assign,
                &mut top_keys,
                &mut buf.top_assign,
                &mut best,
            );
            if unacct.is_none() && by_cut {
                break;
            }
        }

        if has_depth {
            for ph_w in [0u64, 1u64] {
                let (k, sc, _) = ctx.start_depth_first(
                    ph_w,
                    &mut buf.assign,
                    &mut buf.work,
                    (&mut buf.depth_used, &mut buf.in_depth, &mut buf.bulk_work),
                    steps,
                );
                record_start(
                    k,
                    sc,
                    &buf.assign,
                    &mut top_keys,
                    &mut buf.top_assign,
                    &mut best,
                );
            }
        }

        let regimes: &[u8] = match (unacct.is_some(), has_depth) {
            (true, true) => &[0, 1, 2, 3, 4],
            (true, false) => &[0, 1, 2, 3],
            (false, true) => &[0, 4],
            (false, false) => &[0],
        };
        for (order, best_fit) in [
            (Some(ctx.order_w), false),
            (None, true),
            (Some(ctx.order_ba), false),
        ] {
            for &reg in regimes {
                let (k, sc, _) = ctx.start_send(
                    (order, reg, best_fit),
                    &mut buf.assign,
                    &mut buf.work,
                    &mut buf.depth_used,
                    &mut buf.bulk_work,
                    steps,
                );
                record_start(
                    k,
                    sc,
                    &buf.assign,
                    &mut top_keys,
                    &mut buf.top_assign,
                    &mut best,
                );
            }
        }

        for (s, tk) in top_keys.iter().enumerate() {
            if tk.is_none() {
                break;
            }
            buf.assign.clear();
            buf.assign.extend_from_slice(&buf.top_assign[s]);
            let res = ctx.local_improve(
                &mut buf.assign,
                &mut buf.work,
                &mut buf.depth_used,
                &mut buf.in_depth,
                &mut buf.reps,
                &mut buf.rep_off,
                &mut buf.open_w,
                &mut buf.bulk_work,
                steps,
            );
            if res.better(best) {
                best = res;
            }
        }
        best
    }
}

#[derive(Debug, Default)]
struct Dispatches(VecDeque<(u64, SendSize)>);

impl Dispatches {
    /// A dispatch dated before the newest held is inserted at its instant's place, since a release
    /// and a settle read a lane from its oldest.
    #[inline(always)]
    fn hold(&mut self, at_micros: u64, size: SendSize) {
        let newest = self.0.back().map(|&(held_at, _)| held_at);
        if newest.is_some_and(|newest| newest > at_micros) {
            let at = self.0.partition_point(|&(held_at, _)| held_at <= at_micros);
            self.0.insert(at, (at_micros, size));
        } else {
            self.0.push_back((at_micros, size));
        }
    }

    fn oldest(&self) -> Option<u64> {
        self.0.front().map(|&(at, _)| at)
    }

    fn newest(&self) -> Option<u64> {
        self.0.back().map(|&(at, _)| at)
    }

    fn let_go(&mut self, through_micros: u64) -> Option<(u64, SendSize)> {
        let &(at, size) = self.0.front()?;
        if at > through_micros {
            return None;
        }
        self.0.pop_front();
        Some((at, size))
    }

    fn len(&self) -> usize {
        self.0.len()
    }
}

/// One lane of a row's dispatches, on its own cache line. Spare 24 bytes (`ended`) hold, in lanes
/// 0..7: ended sends ([`Ended`]), what the far bound let go ([`RankCredit::gone`]), copy mark
/// (`RankCredit::copied`), [`RankCredit::released_through`], ended-request test words
/// (`RankCredit::told`), told delay/gen (`RankCredit::told_delay`), and fold size bounds (lanes
/// 6..=7). A send/end reads `copied` after `copy_told`.
#[derive(Debug, Default)]
#[repr(align(64))]
struct DispatchLane {
    dispatches: Mutex<Dispatches>,
    ended: Ended,
}

#[derive(Debug, Default)]
struct Ended {
    since: AtomicU64,
    sends: [AtomicI64; 2],
}

/// Lanes per rank row. A deciding thread keeps the lane it drew first; a
/// host with more deciding threads than lanes shares them.
const DISPATCH_LANES: usize = 8;

const DONE_BITS: u32 = 16;
const DONE_MASK: u64 = (1 << DONE_BITS) - 1;

/// Entries a row keeps between reports: a dispatch in a lane, or a fold ([`Folds`]). Counted at
/// a settle: between settles the dispatches past it wait in their lanes ([`SETTLE_BATCH`]).
pub(crate) const RANK_CREDIT_KEPT: u64 = 8_192;

const REQUEST_BITS: u32 = 16;
const REQUEST_MASK: u64 = (1 << REQUEST_BITS) - 1;

const LANES_MOST: u64 = 1 << 14;

const FOLDED_MOST: u64 = (1 << REQUEST_BITS) - LANES_MOST;

const SETTLE_BATCH: u64 = 256;

const WAITING_MOST: u64 = 4 * SETTLE_BATCH;

/// A row's oldest instant where a read is called for: the lowest above instant zero, since a read
/// of no sample releases through zero.
const READ_CALLED_FOR: u64 = 1;

const _: () = assert!(REQUEST_BITS + 31 <= u64::BITS - REQUEST_BITS);
const _: () = assert!(RANK_CREDIT_KEPT + WAITING_MOST < LANES_MOST);

#[derive(Clone, Copy, Debug, Default)]
struct Fold {
    newest_micros: u64,
    tokens: u64,
    estimates: u64,
    sends: u32,
    unsized_sends: u16,
}

impl Fold {
    const fn stands(&self) -> bool {
        self.sends != 0
    }

    fn take(&mut self, at_micros: u64, size: SendSize) {
        self.newest_micros = self.newest_micros.max(at_micros);
        self.tokens += u64::from(size.tokens());
        self.estimates += u64::from(size.estimate());
        self.sends += 1;
        self.unsized_sends = self
            .unsized_sends
            .wrapping_add(u16::from(size.is_unsized()));
    }
}

#[cfg(feature = "in-process")]
#[derive(Clone, Copy, Debug, Default)]
struct FoldBounds {
    min_s: u32,
    max_s: u32,
    min_e: u32,
    max_e: u32,
}

#[cfg(not(feature = "in-process"))]
#[derive(Clone, Copy, Debug, Default)]
struct FoldBounds;

impl FoldBounds {
    #[cfg(feature = "in-process")]
    fn take(&mut self, prev_sends: u32, prev_unsized: u16, size: SendSize) {
        if size.is_unsized() {
            let est = size.estimate();
            if prev_unsized == 0 {
                (self.min_e, self.max_e) = (est, est);
            } else {
                self.min_e = self.min_e.min(est);
                self.max_e = self.max_e.max(est);
            }
        } else {
            let tok = size.tokens();
            if prev_sends == u32::from(prev_unsized) {
                (self.min_s, self.max_s) = (tok, tok);
            } else {
                self.min_s = self.min_s.min(tok);
                self.max_s = self.max_s.max(tok);
            }
        }
    }

    #[cfg(not(feature = "in-process"))]
    #[expect(clippy::unused_self, reason = "no-op without in-process")]
    fn take(&mut self, _prev_sends: u32, _prev_unsized: u16, _size: SendSize) {}

    #[cfg(feature = "in-process")]
    fn pack(lo: u32, hi: u32) -> u64 {
        (u64::from(lo) << 32) | u64::from(hi)
    }

    #[cfg(feature = "in-process")]
    const fn unpack(word: u64) -> (u32, u32) {
        ((word >> 32) as u32, word as u32)
    }

    #[cfg(feature = "in-process")]
    fn summary(self, fold: Fold, mean: Option<u32>) -> (u64, u64, u64) {
        let n_u = u32::from(fold.unsized_sends);
        let n_s = fold.sends.saturating_sub(n_u);
        let total = fold.tokens + mean.map_or(fold.estimates, |m| u64::from(n_u) * u64::from(m));
        let (u_min, u_max) = mean.map_or((self.min_e, self.max_e), |m| (m, m));
        let (min_w, max_w) = match (n_s > 0, n_u > 0) {
            (true, true) => (self.min_s.min(u_min), self.max_s.max(u_max)),
            (true, false) => (self.min_s, self.max_s),
            (false, true) => (u_min, u_max),
            (false, false) => (0, 0),
        };
        (total, u64::from(min_w), u64::from(max_w))
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct Folds {
    first: Fold,
    second: Fold,
    sealed: bool,
}

impl Folds {
    fn past(&self, singles: u64) -> u64 {
        let standing = u64::from(self.first.stands()) + u64::from(self.second.stands());
        (singles + standing).saturating_sub(RANK_CREDIT_KEPT)
    }

    const fn sends(&self) -> u32 {
        self.first.sends + self.second.sends
    }

    fn room(&self) -> u64 {
        FOLDED_MOST.saturating_sub(u64::from(self.sends()))
    }

    fn open(&mut self) -> &mut Fold {
        if self.sealed {
            &mut self.second
        } else {
            &mut self.first
        }
    }

    fn oldest(&self) -> u64 {
        if !self.first.stands() {
            u64::MAX
        } else if self.sealed {
            self.first.newest_micros
        } else {
            self.first.newest_micros.min(READ_CALLED_FOR)
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct HeldCredit {
    pub(crate) tokens: u64,
    pub(crate) requests: u64,
}

impl HeldCredit {
    pub(crate) const NONE: Self = Self {
        tokens: 0,
        requests: 0,
    };
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct SentCredit {
    pub(crate) requests: u32,
    pub(crate) tokens: u64,
    pub(crate) unsized_requests: u32,
}

/// The pair is closed: a further number goes to
/// [`CreditedDispatches`](crate::tracking::CreditedDispatches).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[expect(clippy::exhaustive_structs, reason = "the pair is closed: see its doc")]
pub struct DispatchCounts {
    pub requests: u32,
    /// The sends' prompt tokens, summed: each one's stated count or, where it stated none, its
    /// text's bytes over four, each held under 2^31.
    pub tokens: u64,
}

thread_local! {
    static LANE: Cell<Option<usize>> = const { Cell::new(None) };
}

static NEXT_LANE: AtomicUsize = AtomicUsize::new(0);

fn lane_of_this_thread() -> usize {
    LANE.with(|lane| {
        lane.get().unwrap_or_else(|| {
            let drawn = NEXT_LANE.fetch_add(1, Ordering::Relaxed) % DISPATCH_LANES;
            lane.set(Some(drawn));
            drawn
        })
    })
}

impl Default for RankCredit {
    fn default() -> Self {
        Self {
            held: AtomicU64::new(0),
            unsized_held: AtomicU16::new(0),
            estimated_held: AtomicU64::new(0),
            oldest_micros: AtomicU64::new(u64::MAX),
            release_from: AtomicU64::new(u64::MAX),
            done: AtomicU64::new(0),
            folded: AtomicU32::new(0),
            folds: Mutex::default(),
            lanes: Default::default(),
        }
    }
}

/// The held word's step takes the value, so the dispatch leaves that word behind its price.
#[must_use = "the held word still counts the dispatch"]
struct Unpriced(SendSize);

struct HeldWord(u64);

impl RankCredit {
    fn weight(tokens: u32) -> u64 {
        u64::from(tokens) << REQUEST_BITS | 1
    }

    pub(crate) fn record(&self, at_micros: u64, size: SendSize) {
        self.record_with(at_micros, size, |_| {});
    }

    #[cfg(feature = "controller")]
    #[inline(always)]
    pub(crate) fn record_ahead(
        &self,
        at_micros: u64,
        size: SendSize,
        ended: impl FnOnce() -> bool,
    ) {
        self.record_with(at_micros, size, |row| {
            if ended() && at_micros > row.ended().since.load(Ordering::SeqCst) {
                row.end(1, i64::from(size.read()));
            }
        });
    }

    #[cfg(feature = "in-process")]
    #[inline(always)]
    pub(crate) fn record_told(
        &self,
        at_micros: u64,
        size: SendSize,
        ended: impl FnOnce() -> bool,
        marked: &AtomicU64,
    ) -> u64 {
        let mut copied = 0;
        self.record_with(at_micros, size, |row| {
            if ended() && at_micros > row.ended().since.load(Ordering::SeqCst) {
                row.end(1, i64::from(size.read()));
            }
            if marked.load(Ordering::Relaxed) != 0 {
                copied = row.copied().load(Ordering::Relaxed);
            }
        });
        copied
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn record_marked(&self, at_micros: u64, size: SendSize, marked: &AtomicU64) -> u64 {
        self.record_told(at_micros, size, || false, marked)
    }

    #[inline(always)]
    fn record_with(&self, at_micros: u64, size: SendSize, held_too: impl FnOnce(&Self)) {
        let at = lane_of_this_thread();
        let mut dispatches = self.lanes[at].dispatches.lock();
        dispatches.hold(at_micros, size);
        // `SeqCst`: a load limit reads this word behind its store of its table of senders, and a
        // send reads that table behind this add, so one side finds the other's write.
        let held = self
            .held
            .fetch_add(Self::weight(size.tokens()), Ordering::SeqCst);
        if size.is_unsized() {
            self.unsized_held.fetch_add(1, Ordering::Relaxed);
            self.estimated_held
                .fetch_add(u64::from(size.estimate()), Ordering::Relaxed);
        }
        // Under the lane's lock: a release, which holds every lane, never
        // recomputes the row's oldest past this dispatch. Dispatch instants
        // mostly rise, so this is a read.
        if at_micros < self.release_from.load(Ordering::Acquire) {
            self.lower_oldest(at_micros);
        }
        held_too(self);
        if held & REQUEST_MASK >= RANK_CREDIT_KEPT {
            self.past_bound(held, dispatches);
        } else {
            drop(dispatches);
        }
    }

    #[cold]
    #[inline(never)]
    fn past_bound(&self, held: u64, lane: MutexGuard<'_, Dispatches>) {
        let sends = held & REQUEST_MASK;
        let folded = u64::from(self.folded.load(Ordering::Relaxed));
        if sends == RANK_CREDIT_KEPT && folded == 0 {
            self.lower_oldest(READ_CALLED_FOR);
        }
        drop(lane);
        let waiting = (sends + 1).saturating_sub(folded + RANK_CREDIT_KEPT);
        if waiting != 0 && (waiting.is_multiple_of(SETTLE_BATCH) || waiting >= WAITING_MOST) {
            self.settle();
        }
    }

    #[cold]
    #[inline(never)]
    fn settle(&self) {
        let mut held_lanes = self.lock_lanes();
        let mut folds = self.folds.lock();
        self.settle_held(&mut held_lanes, &mut folds);
    }

    #[cfg(feature = "in-process")]
    fn load_fold_bounds(&self) -> [FoldBounds; 2] {
        let l7 = &self.lanes[7].ended;
        let (min_s0, max_s0) = FoldBounds::unpack(l7.since.load(Ordering::Relaxed));
        let (min_e0, max_e0) = FoldBounds::unpack(l7.sends[0].load(Ordering::Relaxed) as u64);
        let (min_s1, max_s1) = FoldBounds::unpack(l7.sends[1].load(Ordering::Relaxed) as u64);
        let (min_e1, max_e1) =
            FoldBounds::unpack(self.lanes[6].ended.sends[0].load(Ordering::Relaxed) as u64);
        [
            FoldBounds {
                min_s: min_s0,
                max_s: max_s0,
                min_e: min_e0,
                max_e: max_e0,
            },
            FoldBounds {
                min_s: min_s1,
                max_s: max_s1,
                min_e: min_e1,
                max_e: max_e1,
            },
        ]
    }

    #[cfg(not(feature = "in-process"))]
    #[expect(clippy::unused_self, reason = "no-op without in-process")]
    fn load_fold_bounds(&self) -> [FoldBounds; 2] {
        [FoldBounds, FoldBounds]
    }

    #[cfg(feature = "in-process")]
    fn store_fold_bounds(&self, [b0, b1]: [FoldBounds; 2]) {
        let l7 = &self.lanes[7].ended;
        l7.since
            .store(FoldBounds::pack(b0.min_s, b0.max_s), Ordering::Relaxed);
        l7.sends[0].store(
            FoldBounds::pack(b0.min_e, b0.max_e) as i64,
            Ordering::Relaxed,
        );
        l7.sends[1].store(
            FoldBounds::pack(b1.min_s, b1.max_s) as i64,
            Ordering::Relaxed,
        );
        self.lanes[6].ended.sends[0].store(
            FoldBounds::pack(b1.min_e, b1.max_e) as i64,
            Ordering::Relaxed,
        );
    }

    #[cfg(not(feature = "in-process"))]
    #[expect(clippy::unused_self, reason = "no-op without in-process")]
    fn store_fold_bounds(&self, _bounds: [FoldBounds; 2]) {}

    fn settle_held(
        &self,
        held_lanes: &mut [MutexGuard<'_, Dispatches>; DISPATCH_LANES],
        folds: &mut Folds,
    ) {
        let mut fb = self.load_fold_bounds();
        let singles: usize = held_lanes.iter().map(|lane| lane.len()).sum();
        let mut singles = singles as u64;
        let (mut past, mut room) = (folds.past(singles), folds.room());
        if folds.sealed && past != 0 && room != 0 {
            let newest = folds.first.newest_micros;
            let fronts = held_lanes.iter().filter_map(|lane| lane.oldest());
            if fronts.min().is_some_and(|oldest| oldest < newest) {
                let count = past.min(room);
                let joined = Self::take_oldest(
                    held_lanes,
                    count,
                    newest - 1,
                    &mut folds.first,
                    Some(&mut fb[0]),
                );
                (singles, past, room) = (singles - joined, past - joined, room - joined);
            }
        }
        if past != 0 && room != 0 {
            let born = u64::from(!folds.open().stands());
            let count = (past + born).min(room);
            let slot = usize::from(folds.sealed);
            singles -= Self::take_oldest(
                held_lanes,
                count,
                u64::MAX,
                folds.open(),
                Some(&mut fb[slot]),
            );
        }
        let over = singles.saturating_sub(RANK_CREDIT_KEPT);
        if over != 0 && folds.room() == 0 {
            let since = self.ended().since.load(Ordering::Relaxed);
            let mut stated = Fold::default();
            let over = over - Self::take_oldest(held_lanes, over, since, &mut stated, None);
            if stated.stands() {
                self.take_fold_out(stated);
            }
            let mut gone = Fold::default();
            if Self::take_oldest(held_lanes, over, u64::MAX, &mut gone, None) != 0 {
                let tokens = gone.tokens.saturating_add(gone.estimates);
                let tokens = i64::try_from(tokens).unwrap_or(i64::MAX);
                self.end(-i64::from(gone.sends), -tokens);
                self.let_go(i64::from(gone.sends), tokens, gone.newest_micros);
                self.take_fold_out(gone);
            }
        }
        self.store_fold_bounds(fb);
        self.publish_folds(folds);
    }

    fn take_oldest(
        held_lanes: &mut [MutexGuard<'_, Dispatches>; DISPATCH_LANES],
        count: u64,
        through_micros: u64,
        fold: &mut Fold,
        mut bounds: Option<&mut FoldBounds>,
    ) -> u64 {
        let mut fronts: [Option<u64>; DISPATCH_LANES] =
            std::array::from_fn(|at| held_lanes[at].oldest());
        let mut sum = *fold;
        let mut left = count;
        while left != 0 {
            let Some((at, run_through)) = Self::oldest_run(&fronts) else {
                break;
            };
            let lane = &mut held_lanes[at];
            let run_through = run_through.min(through_micros);
            let before = left;
            while left != 0 {
                let Some((at_micros, size)) = lane.let_go(run_through) else {
                    break;
                };
                if let Some(fb) = bounds.as_deref_mut() {
                    fb.take(sum.sends, sum.unsized_sends, size);
                }
                sum.take(at_micros, size);
                left -= 1;
            }
            if left == before {
                break;
            }
            fronts[at] = lane.oldest();
        }
        *fold = sum;
        count - left
    }

    fn oldest_run(fronts: &[Option<u64>; DISPATCH_LANES]) -> Option<(usize, u64)> {
        let fronts = fronts.iter().enumerate();
        let mut fronts = fronts.filter_map(|(at, &front)| Some((front?, at)));
        let mut oldest = fronts.next()?;
        let mut next = None;
        for front in fronts {
            if front < oldest {
                next = Some(oldest);
                oldest = front;
            } else if next.is_none_or(|next| front < next) {
                next = Some(front);
            }
        }
        let through_micros = match next {
            None => u64::MAX,
            Some((next_micros, lane)) if oldest.1 < lane => next_micros,
            Some((next_micros, _)) => next_micros - 1,
        };
        Some((oldest.1, through_micros))
    }

    fn publish_folds(&self, folds: &Folds) {
        let sends = folds.sends();
        if self.folded.load(Ordering::Relaxed) != sends {
            self.folded.store(sends, Ordering::Relaxed);
        }
    }

    /// Read under every lane's lock, where both words stand still.
    #[inline(always)]
    fn folds_idle(&self) -> bool {
        self.folded.load(Ordering::Relaxed) == 0
            && self.held.load(Ordering::Relaxed) & REQUEST_MASK <= RANK_CREDIT_KEPT
    }

    fn settle_under(&self, held_lanes: &mut [MutexGuard<'_, Dispatches>; DISPATCH_LANES]) -> Folds {
        if self.folds_idle() {
            return Folds::default();
        }
        let mut folds = self.folds.lock();
        self.settle_held(held_lanes, &mut folds);
        *folds
    }

    #[inline(always)]
    fn unprice(&self, size: SendSize) -> Unpriced {
        if size.is_unsized() {
            self.estimated_held
                .fetch_sub(u64::from(size.estimate()), Ordering::Relaxed);
            self.unsized_held.fetch_sub(1, Ordering::Relaxed);
        }
        Unpriced(size)
    }

    #[inline(always)]
    fn unpriced_stated(size: SendSize) -> Unpriced {
        debug_assert!(!size.is_unsized(), "the dispatch stated its size");
        Unpriced(size)
    }

    #[inline(always)]
    fn take_out(&self, gone: Unpriced) {
        let Unpriced(size) = gone;
        self.held
            .fetch_sub(Self::weight(size.tokens()), Ordering::Release);
    }

    /// Taken in lane order: the one order of every hold of them.
    fn lock_lanes(&self) -> [MutexGuard<'_, Dispatches>; DISPATCH_LANES] {
        #[cfg(test)]
        tests::pause_before_lock_lanes();
        std::array::from_fn(|i| self.lanes[i].dispatches.lock())
    }

    #[inline(always)]
    pub(crate) fn counts_through(&self, through_micros: u64) -> DispatchCounts {
        if self.reaches(through_micros) {
            self.release_through(through_micros);
        }
        let held = self.held_word();
        self.counts_behind(&held)
    }

    #[inline(always)]
    pub(crate) fn sent_through(&self, through_micros: u64) -> SentCredit {
        if self.reaches(through_micros) {
            self.release_through(through_micros);
        }
        let held = self.held_word();
        self.sent_behind(&held)
    }

    #[inline(always)]
    pub(crate) fn credited_through(&self, through_micros: u64) -> (SentCredit, u64) {
        if self.reaches(through_micros) {
            self.release_through(through_micros);
        }
        let held = self.held_word();
        (self.sent_behind(&held), self.estimated_behind(&held))
    }
    #[cfg(feature = "in-process")]
    #[cold]
    pub(crate) fn read_overlap(
        &self,
        (rel, mean): (u64, Option<u32>),
        (caps, buf): (&mut Vec<OverlapCap>, &mut OverlapBuf),
        unacct: Option<(u32, u64, u32)>,
        ec: Option<(u64, u64)>,
    ) -> OverlapRead {
        let from = caps.partition_point(|c| c.cutoff <= rel);
        let win = from < caps.len();
        let read_ended = || {
            ec.map_or(0, |(p, d)| {
                let td = self.told_delay();
                let ok = td.load(Ordering::Acquire) >= d;
                let dn = self.done.load(Ordering::Acquire);
                let ok = ok && dn >> DONE_BITS == p && td.load(Ordering::Acquire) >= d;
                u32::from(ok) * (dn & DONE_MASK) as u32
            })
        };
        let mut out = OverlapRead::default();
        let (mut lanes, mut empty) = (None, false);
        if win && !self.reaches(rel) && self.held_word().0 == 0 {
            #[cfg(test)]
            tests::pause_after_overlap_fast_check();
            out.ended = read_ended();
            empty = self.held_word().0 == 0 && !self.reaches(rel);
        }
        if !empty {
            if win {
                caps[from..].sort_unstable_by_key(|c| (c.cutoff, c.ph, c.depth, c.cap, c.reqs));
                buf.sends.clear();
                let mut need = ((self.held_word().0 & REQUEST_MASK) as usize) + 16;
                let l = loop {
                    if buf.sends.capacity() < need {
                        buf.sends.reserve(need - buf.sends.len());
                    }
                    let mut l = self.lock_lanes();
                    if self.release_from.load(Ordering::Acquire) <= rel {
                        self.released_through().fetch_max(rel, Ordering::SeqCst);
                        self.release_held(&mut l, rel);
                    }
                    let singles: usize = l.iter().map(|lane| lane.len()).sum();
                    if buf.sends.capacity() >= singles {
                        break l;
                    }
                    drop(l);
                    need = singles;
                };
                lanes = Some(l);
            } else if self.reaches(rel) {
                self.release_through(rel);
            }
            out.ended = read_ended();
            let h = self.held_word();
            (out.sent, out.est) = (self.sent_behind(&h), self.estimated_behind(&h));
        }
        let p_tot: u64 = caps
            .iter()
            .filter(|c| c.ph)
            .fold(0u64, |acc, c| acc.saturating_add(c.cap));
        if let Some(lanes) = lanes.filter(|_| out.sent.requests > 0) {
            let active = &caps[from..];
            let hi = active[active.len() - 1].cutoff;
            let folds = (self.folded.load(Ordering::Relaxed) != 0)
                .then(|| (*self.folds.lock(), self.load_fold_bounds()));
            for &(at, sz) in lanes.iter().flat_map(|l| &l.0).filter(|&&(at, _)| at <= hi) {
                let b = active.partition_point(|c| c.cutoff < at) as u32;
                let u = mean.filter(|_| sz.is_unsized());
                debug_assert!(buf.sends.len() < buf.sends.capacity());
                buf.sends
                    .push((b, u64::from(u.unwrap_or_else(|| sz.read()))));
            }
            drop(lanes);
            let mut bulks = [overlap::BulkFold::default(); 2];
            let mut n_bulks = 0usize;
            let mut het_folds = [overlap::HetFold::default(); 2];
            let mut n_het = 0usize;
            if let Some((g, [fb0, fb1])) = folds {
                for (f, fb) in [(g.first, fb0), (g.second, fb1)] {
                    if f.stands() && f.newest_micros <= hi && f.sends > 0 {
                        let b = active.partition_point(|c| c.cutoff < f.newest_micros) as u32;
                        let (total_w, min_w, max_w) = fb.summary(f, mean);
                        match f.sends {
                            1 => buf.sends.push((b, total_w)),
                            2 => {
                                buf.sends.push((b, max_w));
                                buf.sends.push((b, min_w));
                            }
                            3 => {
                                let mid = total_w.saturating_sub(max_w).saturating_sub(min_w);
                                buf.sends.push((b, max_w));
                                buf.sends.push((b, mid));
                                buf.sends.push((b, min_w));
                            }
                            count if min_w == max_w => {
                                bulks[n_bulks] = overlap::BulkFold { b, w: min_w, count };
                                n_bulks += 1;
                            }
                            count => {
                                het_folds[n_het] = overlap::HetFold {
                                    b,
                                    total_w,
                                    min_w,
                                    max_w,
                                    count,
                                };
                                n_het += 1;
                            }
                        }
                    }
                }
            }
            if !buf.sends.is_empty() || n_bulks > 0 || n_het > 0 {
                let best = overlap::match_overlap(
                    active,
                    buf,
                    (&bulks[..n_bulks], &het_folds[..n_het]),
                    (u64::from(out.sent.requests), p_tot, mean),
                    unacct,
                );
                out.matched = best.matched;
                out.matched_reqs = best.reqs as u32;
                out.rem = best.rem;
                return out;
            }
        }
        out.rem = unacct.map_or(0, |(inf, k, m)| {
            let d = k + u64::from(out.sent.requests);
            (u64::from(inf).saturating_sub(d) * u64::from(m)).saturating_sub(p_tot)
        });
        out
    }

    /// Loaded with `SeqCst`; a record raises the other two words behind it and a release lowers
    /// them ahead of its `Release` subtraction, so they never count a dispatch it does not.
    #[inline(always)]
    fn held_word(&self) -> HeldWord {
        HeldWord(self.held.load(Ordering::SeqCst))
    }

    #[inline(always)]
    fn counts_behind(&self, held: &HeldWord) -> DispatchCounts {
        DispatchCounts {
            requests: (held.0 & REQUEST_MASK) as u32,
            tokens: (held.0 >> REQUEST_BITS) + self.estimated_behind(held),
        }
    }

    #[inline(always)]
    fn sent_behind(&self, held: &HeldWord) -> SentCredit {
        SentCredit {
            requests: (held.0 & REQUEST_MASK) as u32,
            tokens: held.0 >> REQUEST_BITS,
            unsized_requests: u32::from(self.unsized_held.load(Ordering::Relaxed)),
        }
    }

    #[inline(always)]
    fn estimated_behind(&self, _held: &HeldWord) -> u64 {
        self.estimated_held.load(Ordering::Relaxed)
    }

    pub(crate) fn each_through(&self, through_micros: u64, mut each: impl FnMut(u64, u32)) {
        let mut held_lanes = self.lock_lanes();
        if self.release_from.load(Ordering::Acquire) <= through_micros {
            self.released_through()
                .fetch_max(through_micros, Ordering::SeqCst);
            self.release_held(&mut held_lanes, through_micros);
        } else {
            self.settle_under(&mut held_lanes);
        }
        for &(at_micros, size) in held_lanes.iter().flat_map(|dispatches| &dispatches.0) {
            each(at_micros, size.tokens());
        }
    }

    /// The settle runs whatever the held word counts: that word's [`REQUEST_BITS`]-wide count can
    /// wrap and read as a row with no work for its folds.
    fn held_sends(&self) -> HeldSends {
        self.read_held(|held| held)
    }

    fn read_held<R>(&self, then: impl FnOnce(HeldSends) -> R) -> R {
        let mut held_lanes = self.lock_lanes();
        let mut folds = self.folds.lock();
        self.settle_held(&mut held_lanes, &mut folds);
        let lanes = std::array::from_fn(|at| held_lanes[at].0.iter().copied().collect());
        let words = |of: &Ended| {
            let sends = [0, 1].map(|at| of.sends[at].load(Ordering::SeqCst));
            (sends, of.since.load(Ordering::SeqCst))
        };
        then((*folds, lanes, [words(self.ended()), words(self.gone())]))
    }

    #[inline(always)]
    fn released_through(&self) -> &AtomicU64 {
        &self.lanes[3].ended.since
    }

    /// The row's mark, in the third lane's spare room: the generation of the newest engine whose
    /// count took a told copy of the row, zero for none. Stored under every lane's lock, and read
    /// by a send or an end under a lane's lock, so each is in the copy or finds the mark.
    #[cfg(feature = "in-process")]
    #[inline(always)]
    fn copied(&self) -> &AtomicU64 {
        &self.lanes[2].ended.since
    }

    #[cfg(feature = "in-process")]
    fn copy_marked(&self, generation: u64, copy: &Self) {
        self.read_held(|held| {
            copy.hold(&held);
            copy.store_fold_bounds(self.load_fold_bounds());
            self.copied().store(generation, Ordering::Relaxed);
        });
    }

    fn hold(&self, (folds, lanes, ended): &HeldSends) {
        self.hold_folds(*folds);
        for (at, sends) in lanes.iter().enumerate() {
            self.hold_lane(at, sends);
        }
        self.hold_ended(*ended);
    }

    #[inline(always)]
    fn ended(&self) -> &Ended {
        &self.lanes[0].ended
    }

    #[inline(always)]
    fn gone(&self) -> &Ended {
        &self.lanes[1].ended
    }

    /// Fifth lane's spare room: `since` is the newest report's release cutoff, `sends[0]` is
    /// when it was told, and `sends[1]` is the instant the row stands behind (its membership
    /// note, or for a copy the source's `ended().since`). A copy carries no count.
    #[inline(always)]
    fn told(&self) -> &Ended {
        &self.lanes[4].ended
    }

    #[inline(always)]
    fn told_delay(&self) -> &AtomicU64 {
        &self.lanes[5].ended.since
    }

    /// Starts or refreshes the ended-request count behind `publication`, evaluating `sampled`
    /// before taking any lane lock and re-checking under all lane locks. A reload changing
    /// `delay_micros` refreshes the cutoff for the same publication (shrinking it resets count).
    /// An older generation keeps `told_delay` and `told_gen`, advancing only newer publications.
    #[cfg(feature = "controller")]
    pub(crate) fn count_behind(
        &self,
        publication: u64,
        sampled: impl FnOnce() -> u64,
        (generation, delay_micros): (u64, u64),
        told_micros: u64,
    ) {
        // Seventh lane's spare room: newest told generation; older callers never replace it or delay.
        let told_gen = &self.lanes[6].ended.since;
        let unchanged = || {
            let current = self.done.load(Ordering::Acquire) >> DONE_BITS;
            let seen = told_gen.load(Ordering::Acquire);
            publication == 0
                || current > publication
                || (current == publication
                    && (generation < seen
                        || (generation == seen
                            && self.told_delay().load(Ordering::Acquire) == delay_micros)))
        };
        if unchanged() {
            return;
        }
        let sampled_at = sampled();
        let _held_lanes = self.lock_lanes();
        if unchanged() {
            return;
        }
        let current = self.done.load(Ordering::Relaxed) >> DONE_BITS;
        let seen = told_gen.load(Ordering::Relaxed);
        let delay = if generation < seen {
            self.told_delay().load(Ordering::Relaxed)
        } else {
            delay_micros
        };
        let through = sampled_at.saturating_sub(delay);
        let told = self.told();
        let prev_through = told.since.swap(through, Ordering::Relaxed);
        if current < publication {
            told.sends[0].store(told_micros as i64, Ordering::Relaxed);
            self.done.store(publication << DONE_BITS, Ordering::Release);
            let oldest = self.release_from.load(Ordering::Relaxed);
            self.oldest_micros.store(oldest, Ordering::Release);
        } else if through < prev_through {
            self.done.store(publication << DONE_BITS, Ordering::Release);
            let oldest = self.release_from.load(Ordering::Relaxed);
            self.oldest_micros.store(oldest, Ordering::Release);
        }
        if generation >= seen {
            self.told_delay().store(delay_micros, Ordering::Release);
            told_gen.store(generation, Ordering::Release);
        }
    }

    /// Counts a completed request when the newest report reflects its send and was told ahead of
    /// its end, after the instant the row stands behind (`told().sends[1]`).
    #[cfg(feature = "controller")]
    pub(crate) fn completed(&self, sent_micros: u64, ended_micros: u64) {
        let _first = self.lanes[0].dispatches.lock();
        let told = self.told();
        let through = told.since.load(Ordering::Relaxed);
        let [at, note] = [0, 1].map(|sum| told.sends[sum].load(Ordering::Relaxed) as u64);
        let counts = note < sent_micros && sent_micros <= through && at < ended_micros;
        if counts && self.done.load(Ordering::Relaxed) & DONE_MASK != DONE_MASK {
            self.done.fetch_add(1, Ordering::Release);
            self.oldest_micros
                .fetch_min(READ_CALLED_FOR, Ordering::AcqRel);
        }
    }

    /// `0` while the row was last told under a delay below `delay`. `count_behind` stores
    /// `told_delay` after `done` and this loads it on both sides of `done`, so a delay change
    /// mid-read can't pair the new delay with counts made under the old cutoff.
    #[cold]
    #[inline(never)]
    pub(crate) fn release_counting(&self, through: u64, publication: u64, delay: u64) -> u32 {
        self.release_through(through);
        let before = self.told_delay().load(Ordering::Acquire);
        let done = self.done.load(Ordering::Acquire);
        if done >> DONE_BITS != publication {
            return 0;
        }
        if before < delay || self.told_delay().load(Ordering::Acquire) < delay {
            return 0;
        }
        (done & DONE_MASK) as u32
    }

    #[inline(always)]
    pub(crate) fn sent_now(&self) -> SentCredit {
        self.sent_behind(&self.held_word())
    }

    /// Keeps `requests` and `tokens`, what the far bound just took out
    /// of the row and of its ended sends ([`Self::settle_held`]), for
    /// the row's next starts ([`Self::gone_behind`]): sends the newest
    /// of which was made at `newest_micros`.
    fn let_go(&self, requests: i64, tokens: i64, newest_micros: u64) {
        let gone = self.gone();
        gone.sends[0].fetch_add(requests, Ordering::Relaxed);
        gone.sends[1].fetch_add(tokens, Ordering::Relaxed);
        gone.since.fetch_max(newest_micros, Ordering::Relaxed);
    }

    fn gone_behind(&self, through_micros: u64) -> (i64, i64) {
        let gone = self.gone();
        let newest = gone.since.load(Ordering::Relaxed);
        if newest > through_micros {
            let sends = |at: usize| gone.sends[at].load(Ordering::Relaxed);
            return (sends(0), sends(1));
        }
        if newest != 0 {
            gone.since.store(0, Ordering::Relaxed);
            gone.sends[0].store(0, Ordering::Relaxed);
            gone.sends[1].store(0, Ordering::Relaxed);
        }
        (0, 0)
    }

    fn hold_ended(&self, held: [EndedSends; 2]) {
        for (room, (sends, since)) in [self.ended(), self.gone()].into_iter().zip(held) {
            for (word, sends) in room.sends.iter().zip(sends) {
                word.store(sends, Ordering::SeqCst);
            }
            room.since.store(since, Ordering::SeqCst);
        }
        self.told().sends[1].store(held[0].1 as i64, Ordering::Relaxed);
    }

    /// Reads every send the row holds as ended, for a row whose sends took no end until now
    /// ([`Credits::end_held`]): a load limit then reads the row's sends from here on. Under
    /// every lane's lock, so the sums are the sends held and no more. The sends a release through
    /// the row's instant lets go leave first, having no part ([`Ended`]); where that instant is a
    /// membership note, they were made ahead of the change, and no reader counts them more.
    #[cfg(feature = "in-process")]
    fn end_held(&self) {
        let mut held_lanes = self.lock_lanes();
        let since = self.ended().since.load(Ordering::Relaxed);
        if self.release_from.load(Ordering::Acquire) <= since {
            self.release_held(&mut held_lanes, since);
        }
        self.gone_behind(u64::MAX);
        let counts = self.counts_behind(&self.held_word());
        let ended = self.ended();
        ended.sends[0].store(i64::from(counts.requests), Ordering::SeqCst);
        let tokens = i64::try_from(counts.tokens).unwrap_or(i64::MAX);
        ended.sends[1].store(tokens, Ordering::SeqCst);
    }

    fn newest_held(&self) -> u64 {
        let held_lanes = self.lock_lanes();
        let folds = self.folds.lock();
        let newest = held_lanes.iter().filter_map(|lane| lane.newest());
        let folded = folds.first.newest_micros.max(folds.second.newest_micros);
        newest.max().unwrap_or(0).max(folded)
    }

    fn dropped_at(&self) -> u64 {
        let since = self.ended().since.load(Ordering::SeqCst);
        self.newest_held().max(since)
    }

    fn behind(since: u64) -> Self {
        let row = Self::default();
        row.ended().since.store(since, Ordering::SeqCst);
        row.told().sends[1].store(since as i64, Ordering::Relaxed);
        row
    }

    /// The end reads the instant, `takes` and the mark and adds its part under the first lane's
    /// lock, which a release and a load limit's read hold too.
    #[cfg(feature = "in-process")]
    pub(crate) fn send_ended(
        &self,
        tokens: u32,
        sent_micros: u64,
        takes: impl FnOnce() -> bool,
        marked: &AtomicU64,
    ) -> u64 {
        let _first = self.lanes[0].dispatches.lock();
        if takes() && sent_micros > self.ended().since.load(Ordering::SeqCst) {
            self.end(1, i64::from(tokens));
        }
        if marked.load(Ordering::Relaxed) == 0 {
            return 0;
        }
        self.copied().load(Ordering::Relaxed)
    }

    fn end(&self, requests: i64, tokens: i64) {
        let ended = self.ended();
        ended.sends[0].fetch_add(requests, Ordering::SeqCst);
        ended.sends[1].fetch_add(tokens, Ordering::SeqCst);
    }

    #[cfg(feature = "in-process")]
    #[inline]
    pub(crate) fn ended_so_far(&self) -> (i64, i64) {
        let ended = self.ended();
        let sends = |at: usize| ended.sends[at].load(Ordering::SeqCst);
        (sends(0), sends(1))
    }

    /// The ended sends are read ahead of the sends and behind them and the lower is handed back,
    /// since a send born ended lands under its own lane's lock and may cross the read.
    #[cfg(feature = "in-process")]
    pub(crate) fn flying_through(&self, through_micros: u64) -> (DispatchCounts, (i64, i64)) {
        if self.reaches(through_micros) {
            self.release_through(through_micros);
        }
        let _first = self.lanes[0].dispatches.lock();
        let ahead = self.ended_so_far();
        let counts = self.counts_behind(&self.held_word());
        let behind = self.ended_so_far();
        (counts, (ahead.0.min(behind.0), ahead.1.min(behind.1)))
    }

    /// Lock-free live sends: `min(ahead, behind)` absorbs concurrent ends and born-ended sends.
    /// Report release callers (`release_through`, `each_through`) must `fetch_max` `released_through`
    /// (`SeqCst`) before `release_held` resets `ended` and lowers `held`, so releases past `max_since`
    /// return `None` (and `<= max_since` cannot undercount). `end_held` skips raising it because it
    /// immediately marks the whole held balance ended.
    #[cfg(feature = "in-process")]
    pub(crate) fn flying_live(&self, max_since: u64) -> Option<(u32, u64)> {
        let e = self.ended();
        let a_tok = e.sends[1].load(Ordering::SeqCst);
        let a_req = e.sends[0].load(Ordering::SeqCst);
        #[cfg(test)]
        tests::ended::run_the_live_read_step(0);
        let c = self.counts_behind(&self.held_word());
        #[cfg(test)]
        tests::ended::run_the_live_read_step(1);
        fence(Ordering::SeqCst);
        let (b_req, b_tok) = self.ended_so_far();
        let reqs = (i128::from(c.requests) - i128::from(a_req.min(b_req))).max(0);
        let toks = (i128::from(c.tokens) - i128::from(a_tok.min(b_tok))).max(0);
        (self.released_through().load(Ordering::SeqCst) <= max_since)
            .then_some((reqs.min(i128::from(u32::MAX)) as u32, toks as u64))
    }
    #[cold]
    #[inline(never)]
    fn start_ended(&self, through_micros: u64) {
        let ended = self.ended();
        ended.since.store(through_micros, Ordering::SeqCst);
        let (requests, tokens) = self.gone_behind(through_micros);
        ended.sends[0].store(-requests, Ordering::SeqCst);
        ended.sends[1].store(-tokens, Ordering::SeqCst);
    }

    fn hold_lane(&self, at: usize, sends: &[(u64, SendSize)]) {
        let Some(&(oldest_micros, _)) = sends.first() else {
            return;
        };
        let mut dispatches = self.lanes[at].dispatches.lock();
        let (mut held, mut unsized_sends, mut estimates) = (0, 0, 0);
        for &(at_micros, size) in sends {
            dispatches.hold(at_micros, size);
            held += Self::weight(size.tokens());
            unsized_sends += u16::from(size.is_unsized());
            estimates += u64::from(size.estimate());
        }
        self.held.fetch_add(held, Ordering::Relaxed);
        self.unsized_held
            .fetch_add(unsized_sends, Ordering::Relaxed);
        self.estimated_held.fetch_add(estimates, Ordering::Relaxed);
        self.lower_oldest(oldest_micros);
    }

    fn hold_folds(&self, held: Folds) {
        if !held.first.stands() {
            return;
        }
        let _held_lanes = self.lock_lanes();
        let mut folds = self.folds.lock();
        let tokens = held.first.tokens + held.second.tokens;
        self.held.fetch_add(
            tokens << REQUEST_BITS | u64::from(held.sends()),
            Ordering::Relaxed,
        );
        self.unsized_held.fetch_add(
            held.first.unsized_sends + held.second.unsized_sends,
            Ordering::Relaxed,
        );
        self.estimated_held.fetch_add(
            held.first.estimates + held.second.estimates,
            Ordering::Relaxed,
        );
        *folds = held;
        self.publish_folds(&folds);
        self.lower_oldest(held.oldest());
    }

    #[inline(always)]
    pub(crate) fn reaches(&self, sampled_at_micros: u64) -> bool {
        self.oldest_micros.load(Ordering::Acquire) <= sampled_at_micros
    }

    #[inline(always)]
    fn lower_oldest(&self, to_micros: u64) {
        // Lower `oldest_micros` first so a writer skipping after reading `release_from` knows
        // readers' `reaches` checks already see `<= to_micros`.
        self.oldest_micros.fetch_min(to_micros, Ordering::AcqRel);
        #[cfg(test)]
        tests::pause_between_oldest_updates();
        self.release_from.fetch_min(to_micros, Ordering::AcqRel);
    }

    /// The held token-work and requests, as the word stands.
    #[inline(always)]
    pub(crate) fn held_credit(&self) -> HeldCredit {
        Self::credit_of(self.held.load(Ordering::Relaxed))
    }

    #[inline(always)]
    pub(crate) const fn credit_of(held: u64) -> HeldCredit {
        HeldCredit {
            tokens: held >> REQUEST_BITS,
            requests: held & REQUEST_MASK,
        }
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn release_through(&self, sampled_at_micros: u64) -> u64 {
        if self.release_from.load(Ordering::Acquire) > sampled_at_micros {
            return self.held.load(Ordering::Relaxed);
        }
        let mut held_lanes = self.lock_lanes();
        self.released_through()
            .fetch_max(sampled_at_micros, Ordering::SeqCst);
        self.release_held(&mut held_lanes, sampled_at_micros);
        // Loaded behind the locks, as a reader's own load is: under them
        // the value would be carried across the unlocking.
        drop(held_lanes);
        self.held.load(Ordering::Relaxed)
    }

    #[inline(always)]
    fn release_held(
        &self,
        held_lanes: &mut [MutexGuard<'_, Dispatches>; DISPATCH_LANES],
        sampled_at_micros: u64,
    ) {
        // A release through a newer instant starts the row's ended sends anew, ahead of its own
        // steps ([`Self::start_ended`]).
        if sampled_at_micros > self.ended().since.load(Ordering::Relaxed) {
            self.start_ended(sampled_at_micros);
        }
        let folds_oldest = if self.folds_idle() {
            u64::MAX
        } else {
            self.release_folds(held_lanes, sampled_at_micros)
        };
        // At zero each held dispatch stated its size, unless the count wrapped, which needs the
        // held word's count to overflow first.
        if self.unsized_held.load(Ordering::Relaxed) != 0 {
            self.release_marked(held_lanes, sampled_at_micros);
        } else {
            for dispatches in held_lanes.iter_mut() {
                while let Some((_, size)) = dispatches.let_go(sampled_at_micros) {
                    self.take_out(Self::unpriced_stated(size));
                }
            }
        }
        let fronts = held_lanes.iter().filter_map(|lane| lane.oldest());
        let oldest = fronts.min().unwrap_or(u64::MAX).min(folds_oldest);
        self.release_from.store(oldest, Ordering::Release);
        let counts = self.done.load(Ordering::Relaxed) & DONE_MASK != 0;
        let read_from = if counts { READ_CALLED_FOR } else { u64::MAX };
        self.oldest_micros
            .store(oldest.min(read_from), Ordering::Release);
    }

    #[cold]
    #[inline(never)]
    fn release_folds(
        &self,
        held_lanes: &mut [MutexGuard<'_, Dispatches>; DISPATCH_LANES],
        sampled_at_micros: u64,
    ) -> u64 {
        let mut folds = self.folds.lock();
        self.settle_held(held_lanes, &mut folds);
        let mut fb = self.load_fold_bounds();
        let mut shifted = false;
        while folds.first.stands() && folds.first.newest_micros <= sampled_at_micros {
            self.take_fold_out(folds.first);
            folds.first = std::mem::take(&mut folds.second);
            fb[0] = std::mem::take(&mut fb[1]);
            shifted = true;
            folds.sealed = false;
        }
        if shifted {
            self.store_fold_bounds(fb);
        }
        if folds.first.stands() && sampled_at_micros != 0 {
            folds.sealed = true;
        }
        self.publish_folds(&folds);
        folds.oldest()
    }

    /// The held word is one sum modulo 2^64, a count past [`REQUEST_BITS`] carrying into the
    /// token-work, so the fold's count is added wrapping as the word does.
    fn take_fold_out(&self, fold: Fold) {
        if fold.unsized_sends != 0 || fold.estimates != 0 {
            self.estimated_held
                .fetch_sub(fold.estimates, Ordering::Relaxed);
            self.unsized_held
                .fetch_sub(fold.unsized_sends, Ordering::Relaxed);
        }
        self.held.fetch_sub(
            (fold.tokens << REQUEST_BITS).wrapping_add(u64::from(fold.sends)),
            Ordering::Release,
        );
    }

    #[cold]
    #[inline(never)]
    fn release_marked(
        &self,
        held_lanes: &mut [MutexGuard<'_, Dispatches>; DISPATCH_LANES],
        sampled_at_micros: u64,
    ) {
        for dispatches in held_lanes.iter_mut() {
            while let Some((_, size)) = dispatches.let_go(sampled_at_micros) {
                let gone = self.unprice(size);
                self.take_out(gone);
            }
        }
    }

    fn sends(&self) -> usize {
        (self.held.load(Ordering::Relaxed) & REQUEST_MASK) as usize
    }
}

type HeldSends = (
    Folds,
    [Vec<(u64, SendSize)>; DISPATCH_LANES],
    [EndedSends; 2],
);

type EndedSends = ([i64; 2], u64);

type RankKey = (WorkerId, u16);

#[cfg(test)]
#[path = "../../tests/unit/tracking/rank_credit/tests.rs"]
pub(crate) mod tests;
