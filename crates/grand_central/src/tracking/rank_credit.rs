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

#[cfg(feature = "in-process")]
pub(crate) use self::overlap::OverlapBuf;

#[cfg(feature = "in-process")]
mod overlap {
    use std::cmp::Reverse;

    use crate::load::load_report::OverlapCap;

    #[derive(Clone, Copy, Default)]
    struct CapWork {
        used_r: u32,
        tok_sum: u64,
        matched: u64,
        pool: u32,
    }

    #[derive(Default)]
    pub(crate) struct OverlapBuf {
        pub(super) sends: Vec<(u32, u64)>,
        assign: Vec<u32>,
        work: Vec<CapWork>,
        order: Vec<usize>,
        pool: Vec<usize>,
        suf: Vec<u64>,
    }

    impl OverlapBuf {
        pub(crate) const fn new() -> Self {
            Self {
                sends: Vec::new(),
                assign: Vec::new(),
                work: Vec::new(),
                order: Vec::new(),
                pool: Vec::new(),
                suf: Vec::new(),
            }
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
        fn better(self, other: Self) -> bool {
            (self.delta, Reverse(self.matched), self.reqs)
                < (other.delta, Reverse(other.matched), other.reqs)
        }
    }

    struct Ctx<'a> {
        caps: &'a [OverlapCap],
        sends: &'a [(u32, u64)],
        s_req: u64,
        p_tot: u64,
        mean_u: u64,
        unacct: Option<(u32, u64, u32)>,
        has_depth: bool,
        cap_all: u64,
        cap_cnt: u64,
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

        fn greedy(
            &self,
            order: &[usize],
            prefer_non_ph: bool,
            assign: &mut [u32],
            work: &mut [CapWork],
            pool: &mut Vec<usize>,
        ) -> MatchBest {
            let none = self.caps.len() as u32;
            assign.fill(none);
            work.fill(CapWork::default());
            let (mut m_cnt, mut m_ph, mut m_req) = (0u64, 0u64, 0u64);
            let ph_w = u64::from(prefer_non_ph);
            for &idx in order {
                let (b, w) = self.sends[idx];
                let cur = self.score(m_cnt, m_ph, m_req);
                let mut best_k = (cur.delta, Reverse(cur.matched), ph_w * m_ph, cur.reqs);
                let mut best_j = none;
                for (j, &c) in self.caps.iter().enumerate().skip(b as usize) {
                    if c.reqs > 0 && work[j].used_r >= c.reqs {
                        continue;
                    }
                    let dm = if c.depth {
                        w.min(self.mean_u)
                    } else {
                        (work[j].tok_sum + w).min(c.cap) - work[j].matched
                    };
                    let (nc, np, nr) = if c.ph {
                        (m_cnt, m_ph + dm, m_req)
                    } else {
                        (m_cnt + dm, m_ph, m_req + u64::from(c.reqs > 0))
                    };
                    let cs = self.score(nc, np, nr);
                    let ck = (cs.delta, Reverse(cs.matched), ph_w * np, cs.reqs);
                    if ck < best_k {
                        best_k = ck;
                        best_j = j as u32;
                    }
                }
                if best_j != none {
                    let j = best_j as usize;
                    let c = self.caps[j];
                    assign[idx] = best_j;
                    if c.reqs > 0 {
                        work[j].used_r += 1;
                        m_req += 1;
                    }
                    let dm = if c.depth {
                        w.min(self.mean_u)
                    } else {
                        work[j].tok_sum += w;
                        work[j].tok_sum.min(c.cap) - work[j].matched
                    };
                    work[j].matched += dm;
                    if c.ph {
                        m_ph += dm;
                    } else {
                        m_cnt += dm;
                    }
                }
            }
            if self.has_depth {
                pool.clear();
                for (i, a) in assign.iter_mut().enumerate() {
                    let cur = *a;
                    if cur == none || self.caps[cur as usize].depth {
                        if cur != none {
                            let j = cur as usize;
                            work[j].used_r -= 1;
                            m_req -= 1;
                            let dm = self.sends[i].1.min(self.mean_u);
                            work[j].matched -= dm;
                            m_cnt -= dm;
                            *a = none;
                        }
                        pool.push(i);
                    }
                }
                pool.sort_unstable_by(|&a, &b| {
                    self.sends[a]
                        .0
                        .cmp(&self.sends[b].0)
                        .then_with(|| self.sends[b].1.cmp(&self.sends[a].1))
                });
                for (j, c) in self.caps.iter().enumerate().filter(|(_, c)| c.depth) {
                    for &i in &*pool {
                        if work[j].used_r >= c.reqs {
                            break;
                        }
                        if assign[i] == none && self.sends[i].0 <= j as u32 {
                            assign[i] = j as u32;
                            work[j].used_r += 1;
                            m_req += 1;
                            let dm = self.sends[i].1.min(self.mean_u);
                            work[j].matched += dm;
                            m_cnt += dm;
                        }
                    }
                }
            }
            self.score(m_cnt, m_ph, m_req)
        }

        fn dfs(
            &self,
            i: usize,
            (m_cnt, m_ph, m_req, assigned_d): (u64, u64, u64, u32),
            work: &mut [CapWork],
            choice: &mut [u32],
            suf: &[u64],
            best: &mut (MatchBest, u32),
        ) {
            const BUDGET: u32 = 16_384;
            if best.1 >= BUDGET {
                return;
            }
            best.1 += 1;
            let m = self.caps.len();
            if i == self.sends.len() {
                if self.has_depth {
                    let (mut avail, mut max_d) = (0u32, 0u32);
                    for (j, c) in self.caps.iter().enumerate() {
                        avail += work[j].pool;
                        if c.depth {
                            let take = avail.min(c.reqs);
                            max_d += take;
                            avail -= take;
                        }
                    }
                    if assigned_d < max_d {
                        return;
                    }
                }
                let cand = self.score(m_cnt, m_ph, m_req);
                if cand.better(best.0) {
                    best.0 = cand;
                }
                return;
            }
            let rem_s = suf[i];
            let max_m = m_cnt + m_ph + rem_s.min(self.cap_all.saturating_sub(m_cnt + m_ph));
            let lb1 = -i128::from(max_m);
            let lb2 = self.unacct.map_or(lb1, |(inf, k, mu)| {
                let d = (k + self.s_req).saturating_sub(m_req);
                let u_lb = u64::from(inf).saturating_sub(d) * u64::from(mu);
                let max_cnt = m_cnt + rem_s.min(self.cap_cnt.saturating_sub(m_cnt));
                i128::from(u_lb) - i128::from(self.p_tot) - i128::from(max_cnt)
            });
            let lb = lb1.max(lb2);
            if lb > best.0.delta
                || (lb == best.0.delta
                    && (max_m < best.0.matched
                        || (max_m == best.0.matched && m_req >= best.0.reqs)))
            {
                return;
            }
            let (b, w) = self.sends[i];
            let start = if i > 0 && self.sends[i] == self.sends[i - 1] {
                choice[i - 1] as usize
            } else {
                b as usize
            };
            for j in start..m {
                let c = self.caps[j];
                if (c.reqs > 0 && work[j].used_r >= c.reqs)
                    || (j > start
                        && self.caps[j] == self.caps[j - 1]
                        && work[j - 1].used_r == 0
                        && work[j - 1].tok_sum == 0)
                    || ((!self.has_depth || c.reqs > 0) && !c.depth && work[j].matched >= c.cap)
                {
                    continue;
                }
                choice[i] = j as u32;
                let old_m = work[j].matched;
                if c.depth {
                    let dm = w.min(self.mean_u);
                    work[j].matched += dm;
                    work[j].used_r += 1;
                    work[b as usize].pool += 1;
                    self.dfs(
                        i + 1,
                        (m_cnt + dm, m_ph, m_req + 1, assigned_d + 1),
                        work,
                        choice,
                        suf,
                        best,
                    );
                    work[b as usize].pool -= 1;
                    work[j].used_r -= 1;
                    work[j].matched = old_m;
                } else {
                    work[j].tok_sum += w;
                    let new_m = work[j].tok_sum.min(c.cap);
                    let dm = new_m - old_m;
                    work[j].matched = new_m;
                    let dr = u32::from(c.reqs > 0);
                    work[j].used_r += dr;
                    let st = if c.ph {
                        (m_cnt, m_ph + dm, m_req, assigned_d)
                    } else {
                        (m_cnt + dm, m_ph, m_req + u64::from(dr), assigned_d)
                    };
                    self.dfs(i + 1, st, work, choice, suf, best);
                    work[j].used_r -= dr;
                    work[j].matched = old_m;
                    work[j].tok_sum -= w;
                }
            }
            choice[i] = m as u32;
            if self.has_depth {
                work[b as usize].pool += 1;
            }
            self.dfs(
                i + 1,
                (m_cnt, m_ph, m_req, assigned_d),
                work,
                choice,
                suf,
                best,
            );
            if self.has_depth {
                work[b as usize].pool -= 1;
            }
        }
    }

    pub(super) fn match_overlap(
        caps: &[OverlapCap],
        buf: &mut OverlapBuf,
        s_req: u64,
        p_tot: u64,
        mean: Option<u32>,
        unacct: Option<(u32, u64, u32)>,
    ) -> MatchBest {
        buf.sends
            .sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
        let (n, m) = (buf.sends.len(), caps.len());
        buf.assign.resize(n, 0);
        buf.work.resize(m, CapWork::default());
        buf.order.clear();
        buf.order.extend(0..n);
        buf.order.sort_unstable_by(|&a, &b| {
            buf.sends[b]
                .1
                .cmp(&buf.sends[a].1)
                .then_with(|| buf.sends[b].0.cmp(&buf.sends[a].0))
        });
        let ctx = Ctx {
            caps,
            sends: &buf.sends,
            s_req,
            p_tot,
            mean_u: u64::from(mean.unwrap_or(0)),
            unacct,
            has_depth: caps.iter().any(|c| c.depth),
            cap_all: caps.iter().fold(0u64, |a, c| a.saturating_add(c.cap)),
            cap_cnt: caps
                .iter()
                .filter(|c| !c.ph)
                .fold(0u64, |a, c| a.saturating_add(c.cap)),
        };
        let mut best = ctx.greedy(
            &buf.order,
            true,
            &mut buf.assign,
            &mut buf.work,
            &mut buf.pool,
        );
        if m > 1 {
            let c2 = ctx.greedy(
                &buf.order,
                false,
                &mut buf.assign,
                &mut buf.work,
                &mut buf.pool,
            );
            if c2.better(best) {
                best = c2;
            }
            buf.order.clear();
            buf.order.extend(0..n);
            for pref in [true, false] {
                let c = ctx.greedy(
                    &buf.order,
                    pref,
                    &mut buf.assign,
                    &mut buf.work,
                    &mut buf.pool,
                );
                if c.better(best) {
                    best = c;
                }
            }
            if n <= 24 {
                buf.suf.resize(n + 1, 0);
                buf.suf[n] = 0;
                for i in (0..n).rev() {
                    buf.suf[i] = buf.suf[i + 1].saturating_add(buf.sends[i].1);
                }
                buf.work.fill(CapWork::default());
                let mut st = (best, 0u32);
                ctx.dfs(
                    0,
                    (0, 0, 0, 0),
                    &mut buf.work,
                    &mut buf.assign,
                    &buf.suf,
                    &mut st,
                );
                best = st.0;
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

/// One lane of a row's dispatches, on a cache line of its own, so its traffic never invalidates
/// another lane. Spare 24 bytes (`ended`) hold, in lanes 0..7: ended sends ([`Ended`]), what the
/// far bound let go ([`RankCredit::gone`]), copy mark (`RankCredit::copied`),
/// [`RankCredit::released_through`], ended-request test words (`RankCredit::told`), and the told
/// delay (`RankCredit::told_delay`) and generation. A send/end reads `copied` after `copy_told`.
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

    fn settle_held(
        &self,
        held_lanes: &mut [MutexGuard<'_, Dispatches>; DISPATCH_LANES],
        folds: &mut Folds,
    ) {
        let singles: usize = held_lanes.iter().map(|lane| lane.len()).sum();
        let mut singles = singles as u64;
        let (mut past, mut room) = (folds.past(singles), folds.room());
        if folds.sealed && past != 0 && room != 0 {
            let newest = folds.first.newest_micros;
            let fronts = held_lanes.iter().filter_map(|lane| lane.oldest());
            if fronts.min().is_some_and(|oldest| oldest < newest) {
                let count = past.min(room);
                let joined = Self::take_oldest(held_lanes, count, newest - 1, &mut folds.first);
                (singles, past, room) = (singles - joined, past - joined, room - joined);
            }
        }
        if past != 0 && room != 0 {
            let born = u64::from(!folds.open().stands());
            let count = (past + born).min(room);
            singles -= Self::take_oldest(held_lanes, count, u64::MAX, folds.open());
        }
        let over = singles.saturating_sub(RANK_CREDIT_KEPT);
        if over != 0 && folds.room() == 0 {
            let since = self.ended().since.load(Ordering::Relaxed);
            let mut stated = Fold::default();
            let over = over - Self::take_oldest(held_lanes, over, since, &mut stated);
            if stated.stands() {
                self.take_fold_out(stated);
            }
            let mut gone = Fold::default();
            if Self::take_oldest(held_lanes, over, u64::MAX, &mut gone) != 0 {
                let tokens = gone.tokens.saturating_add(gone.estimates);
                let tokens = i64::try_from(tokens).unwrap_or(i64::MAX);
                self.end(-i64::from(gone.sends), -tokens);
                self.let_go(i64::from(gone.sends), tokens, gone.newest_micros);
                self.take_fold_out(gone);
            }
        }
        self.publish_folds(folds);
    }

    fn take_oldest(
        held_lanes: &mut [MutexGuard<'_, Dispatches>; DISPATCH_LANES],
        count: u64,
        through_micros: u64,
        fold: &mut Fold,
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
                buf.sends.clear();
                let est_n = (self.held_word().0 & REQUEST_MASK) as usize;
                if buf.sends.capacity() < est_n + 16 {
                    buf.sends.reserve(est_n + 16);
                }
                let mut l = self.lock_lanes();
                if self.release_from.load(Ordering::Acquire) <= rel {
                    self.released_through().fetch_max(rel, Ordering::SeqCst);
                    self.release_held(&mut l, rel);
                }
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
            let active = &mut caps[from..];
            active.sort_unstable_by_key(|c| (c.cutoff, c.ph, c.depth, c.cap, c.reqs));
            let hi = active[active.len() - 1].cutoff;
            if self.folded.load(Ordering::Relaxed) != 0 {
                let g = *self.folds.lock();
                let req_cap = active
                    .iter()
                    .fold(0usize, |a, c| a.saturating_add(c.reqs as usize))
                    .min(256);
                let tok0_cap = active
                    .iter()
                    .filter(|c| c.reqs == 0)
                    .fold(0u64, |a, c| a.saturating_add(c.cap));
                for f in [g.first, g.second] {
                    if f.stands() && f.newest_micros <= hi && f.sends > 0 {
                        let b = active.partition_point(|c| c.cutoff < f.newest_micros) as u32;
                        let m_u = |m| u64::from(f.unsized_sends) * u64::from(m);
                        let w = f.tokens + mean.map_or(f.estimates, m_u);
                        let n_f = u64::from(f.sends);
                        let (q, r) = (w / n_f, w % n_f);
                        let tok_need = tok0_cap
                            .checked_div(q)
                            .map_or(0, |d| d.saturating_add(1).min(256) as usize);
                        let take = (f.sends as usize).min(req_cap + tok_need + 1);
                        for idx in 0..take {
                            buf.sends.push((b, q + u64::from((idx as u64) < r)));
                        }
                    }
                }
            }
            for &(at, sz) in lanes.iter().flat_map(|l| &l.0).filter(|&&(at, _)| at <= hi) {
                let b = active.partition_point(|c| c.cutoff < at) as u32;
                let u = mean.filter(|_| sz.is_unsized());
                buf.sends
                    .push((b, u64::from(u.unwrap_or_else(|| sz.read()))));
            }
            drop(lanes);
            if !buf.sends.is_empty() {
                let best = overlap::match_overlap(
                    active,
                    buf,
                    u64::from(out.sent.requests),
                    p_tot,
                    mean,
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
        while folds.first.stands() && folds.first.newest_micros <= sampled_at_micros {
            self.take_fold_out(folds.first);
            folds.first = std::mem::take(&mut folds.second);
            folds.sealed = false;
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
