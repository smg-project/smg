use std::{
    cmp::Ordering,
    collections::VecDeque,
    mem,
    sync::{
        atomic::{self, AtomicBool},
        Arc,
    },
    time::Instant,
};

use arc_swap::ArcSwap;
use parking_lot::Mutex;
use rustc_hash::{FxHashMap, FxHashSet};

use crate::{
    document::spec::{BucketParams, Needs, ProfileSpec},
    engine::{
        decision::{Decision, Target},
        framework::{Scorer, TieBand},
        view::{Candidate, Phase, RequestFacts, WorkerId},
    },
    policies::standard_filters,
    stages::{lifecycle::Lifecycle, retired_workers::RetiredWorkers},
    tracking::lease::{EventKind, EventSet, Lease, Membership, Side},
};

pub(crate) fn profile() -> ProfileSpec {
    ProfileSpec {
        filter: standard_filters(),
        score: vec!["bucket".into()],
        pick: "best".into(),
        sent_ttl_ms: None,
        sent_report_delay_ms: None,
    }
}

/// The sizes, in tokens, a changed listing splits evenly among its workers until the next cut
/// replaces the split.
pub const SPAN: u32 = 4096;

/// No member: a booking whose worker left the listing.
const NONE: u32 = u32::MAX;

/// The most bookings a window holds: a clock that stands still would keep every booking, so past
/// this many the oldest leaves as if its interval had passed.
const WINDOW_CAP: usize = 1 << 20;

const EMPTIED_CAP: usize = 64;

const LEFT: u8 = 1;
const KEEPS: u8 = 1 << 1;
const SETTLES: u8 = 1 << 2;

/// A request's size: its token-id count, else its text length in characters. The classic `bucket`
/// sizes a request so (the `char_count` match in `model_gateway/src/policies/bucket.rs`).
const fn sized_by(tokens: u32, chars: u32) -> u32 {
    if tokens == 0 {
        chars
    } else {
        tokens
    }
}

pub(crate) const DEFAULT_ABS_THRESHOLD: u32 = 64;

pub(crate) const DEFAULT_REL_THRESHOLD: f32 = 1.5;

pub(crate) const DEFAULT_ADJUST_INTERVAL_S: u32 = 5;

/// Lock order: `fence`, `relisting` and `emptied` may be taken under a partition's guard; no lock
/// under `relisting` or `emptied`, and no partition's guard under `fence`.
#[derive(Debug)]
pub struct Bucket {
    abs_threshold: u64,
    rel_threshold: f32,
    interval_micros: u64,
    partitions: ArcSwap<FxHashMap<Box<str>, Partition>>,
    listed: ArcSwap<FxHashMap<WorkerId, Vec<Partition>>>,
    lists: AtomicBool,
    relisting: Mutex<()>,
    fence: Mutex<RetiredWorkers>,
    emptied: Mutex<Emptied>,
}

type Partition = Arc<Mutex<Pool>>;

#[derive(Debug, Default)]
struct Emptied {
    stamp: u64,
    kept: VecDeque<KeptEmptied>,
}

#[derive(Debug)]
struct KeptEmptied {
    model: Box<str>,
    partition: Partition,
    stamp: u64,
}

#[derive(Debug)]
struct Pool {
    members: Vec<Member>,
    away: Vec<u32>,
    ranges: Vec<Range>,
    open: Vec<Range>,
    window: VecDeque<Booking>,
    total: u64,
    /// Zero after the listing changed, so the next cut is made whatever the share.
    cut_for: u64,
    /// Zero before the model's first prefill decision.
    next_cut_micros: u64,
    by_id: FxHashMap<WorkerId, u32>,
    state: u8,
    /// Zero while the partition lists a worker and before it listed one.
    emptied: u64,
    /// Only counts up, so no member's seat is cleared between two decisions.
    stamp: u64,
    since: u64,
    fenced: Vec<(u32, WorkerId)>,
    sizes: Vec<u32>,
}

#[derive(Debug)]
struct Member {
    id: WorkerId,
    load: u64,
    seat: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Range {
    member: u32,
    lower: u32,
    upper: u32,
}

#[derive(Clone, Copy, Debug)]
struct Booking {
    tokens: u32,
    member: u32,
    at_micros: u64,
}

#[derive(Clone, Copy, Debug)]
enum Clock {
    /// The decider's own, at a decision's issue. It can go back.
    Issue,
    /// A gateway's word of a dispatch, told after the fact. A date behind
    /// the window's is late, and no clock that went back.
    Dispatch,
}

#[derive(Clone, Copy, Debug)]
struct Loads {
    most: u64,
    least: u64,
    lightest: usize,
    twice: bool,
}

#[derive(Clone, Copy, Debug)]
enum MemberAt {
    Row,
    Named(u32),
}

impl Bucket {
    /// Panics if `params.rel_threshold` is `Some` and not finite or below `1.0`.
    pub fn new(params: &BucketParams) -> Self {
        let rel_threshold = params.rel_threshold.unwrap_or(DEFAULT_REL_THRESHOLD);
        assert!(
            rel_threshold.is_finite() && rel_threshold >= 1.0,
            "bucket rel_threshold must be a finite number at least 1, got {rel_threshold}"
        );
        Self {
            abs_threshold: u64::from(params.abs_threshold.unwrap_or(DEFAULT_ABS_THRESHOLD)),
            rel_threshold,
            interval_micros: u64::from(
                params
                    .adjust_interval_s
                    .unwrap_or(DEFAULT_ADJUST_INTERVAL_S),
            ) * 1_000_000,
            partitions: ArcSwap::from_pointee(FxHashMap::default()),
            listed: ArcSwap::from_pointee(FxHashMap::default()),
            lists: AtomicBool::new(false),
            relisting: Mutex::new(()),
            fence: Mutex::new(RetiredWorkers::default()),
            emptied: Mutex::new(Emptied::default()),
        }
    }

    fn partition(&self, model: &str) -> Partition {
        loop {
            if let Some(partition) = self.partitions.load().get(model) {
                return Arc::clone(partition);
            }
            self.partitions.rcu(|partitions| {
                let mut next = FxHashMap::clone(partitions);
                next.entry(model.into())
                    .or_insert_with(|| Arc::new(Mutex::new(Pool::new())));
                next
            });
        }
    }

    /// The caller holds the partition's guard and has marked it as one that left.
    fn forget(&self, model: &str, partition: &Partition) {
        self.partitions.rcu(|partitions| {
            let mut next = FxHashMap::clone(partitions);
            let stands = next
                .get(model)
                .is_some_and(|stands| Arc::ptr_eq(stands, partition));
            if stands {
                next.remove(model);
            }
            next
        });
    }

    fn retire_if_empty(&self, model: &str, partition: &Partition, pool: &mut Pool) {
        if pool.leave_if_empty() {
            self.forget(model, partition);
        }
    }

    /// Returns the entry [`EMPTIED_CAP`] pushes out, which the caller retires once it holds no
    /// partition's guard.
    fn keep_emptied(
        &self,
        model: &str,
        partition: &Partition,
        pool: &mut Pool,
    ) -> Option<KeptEmptied> {
        if pool.lists_somebody() || pool.emptied != 0 {
            return None;
        }
        pool.shrink_window();
        let mut emptied = self.emptied.lock();
        emptied.stamp += 1;
        let stamp = emptied.stamp;
        pool.stamp_emptying(stamp);
        emptied.kept.push_back(KeptEmptied {
            model: model.into(),
            partition: Arc::clone(partition),
            stamp,
        });
        if emptied.kept.len() > EMPTIED_CAP {
            emptied.kept.pop_front()
        } else {
            None
        }
    }

    /// The caller holds no partition's guard.
    fn retire_emptied(&self, over: &KeptEmptied) {
        let mut pool = over.partition.lock();
        if pool.leave_if_stamped(over.stamp) {
            self.forget(&over.model, &over.partition);
        }
    }

    fn listed_again(&self, partition: &Partition, pool: &mut Pool) {
        self.relist(partition, pool);
        if let Some(stamp) = pool.drop_emptying_stamp() {
            self.emptied.lock().kept.retain(|kept| kept.stamp != stamp);
        }
    }

    /// The caller holds `pool`'s guard, so no booking falls between a listing and its entry here.
    fn relist(&self, partition: &Partition, pool: &Pool) {
        let _one = self.relisting.lock();
        let mut listed = FxHashMap::clone(&self.listed.load());
        listed.retain(|_, partitions| {
            partitions.retain(|other| !Arc::ptr_eq(other, partition));
            !partitions.is_empty()
        });
        for id in pool.booked_workers() {
            listed.entry(id).or_default().push(Arc::clone(partition));
        }
        // `lists` is set before a `listed` that lists a worker and cleared after one that lists
        // nobody, so a booking that reads it `false` reads what the index held at that instant.
        let lists = !listed.is_empty();
        if lists {
            self.lists.store(true, atomic::Ordering::SeqCst);
        }
        self.listed.store(Arc::new(listed));
        if !lists {
            self.lists.store(false, atomic::Ordering::SeqCst);
        }
    }
}

impl Pool {
    fn new() -> Self {
        Self {
            members: Vec::new(),
            ranges: Vec::new(),
            open: Vec::new(),
            window: VecDeque::new(),
            total: 0,
            cut_for: 0,
            next_cut_micros: 0,
            by_id: FxHashMap::default(),
            state: 0,
            emptied: 0,
            stamp: 0,
            since: 0,
            fenced: Vec::new(),
            sizes: Vec::new(),
            away: Vec::new(),
        }
    }

    fn workers(&self) -> impl Iterator<Item = WorkerId> + '_ {
        self.members.iter().map(|member| member.id)
    }

    fn shown(&self) -> usize {
        self.members.len().saturating_sub(self.away.len())
    }

    fn booked_workers(&self) -> impl Iterator<Item = WorkerId> + '_ {
        self.members
            .iter()
            .take(self.shown())
            .map(|member| member.id)
    }

    fn worker(&self, member: usize) -> Option<WorkerId> {
        self.members.get(member).map(|member| member.id)
    }

    fn is_away(&self, member: usize) -> bool {
        member >= self.shown()
    }

    fn lists_somebody(&self) -> bool {
        self.members.len() > self.away.len()
    }

    fn in_order(away: &[u32], members: usize) -> impl Iterator<Item = u32> + '_ {
        let shown = members.saturating_sub(away.len()) as u32;
        let mut kept = 0u32;
        (0..members as u32).map(move |place| {
            if away.get(kept as usize) == Some(&place) {
                kept += 1;
                shown + kept - 1
            } else {
                place - kept
            }
        })
    }

    fn place_of(&self, member: usize) -> u32 {
        let mut place = member as u32;
        for &kept in &self.away {
            if kept <= place {
                place += 1;
            }
        }
        place
    }

    fn move_member(&mut self, from: usize, to: usize) {
        let (low, high) = (from.min(to), from.max(to));
        let Some(between) = self.members.get_mut(low..=high) else {
            return;
        };
        if from == to {
            return;
        }
        if from < to {
            between.rotate_left(1);
        } else {
            between.rotate_right(1);
        }
        self.place_members();
        let moved = |member: u32| {
            let at = member as usize;
            if at == from {
                to as u32
            } else if at < low || at > high {
                member
            } else if from < to {
                member - 1
            } else {
                member + 1
            }
        };
        for booking in &mut self.window {
            booking.member = moved(booking.member);
        }
        for range in &mut self.ranges {
            range.member = moved(range.member);
        }
    }

    fn rests(&self) -> bool {
        self.state == 0
    }

    fn has_left(&self) -> bool {
        self.state & LEFT != 0
    }

    /// The caller takes the partition out of the table under the same guard
    /// (`Bucket::retire_if_empty`); one kept for its model's next worker stays.
    fn leave_if_empty(&mut self) -> bool {
        let empty = self.members.is_empty() && self.emptied == 0;
        if empty {
            self.state |= LEFT;
        }
        empty
    }

    fn shrink_window(&mut self) {
        self.window.shrink_to_fit();
    }

    fn stamp_emptying(&mut self, stamp: u64) {
        debug_assert!(stamp != 0, "zero says that it bears no stamp");
        self.emptied = stamp;
    }

    fn leave_if_stamped(&mut self, stamp: u64) -> bool {
        let same = self.emptied == stamp;
        if same {
            self.state |= LEFT;
        }
        same
    }

    fn drop_emptying_stamp(&mut self) -> Option<u64> {
        let stamp = mem::take(&mut self.emptied);
        (stamp != 0).then_some(stamp)
    }

    fn keep_place(&mut self, id: WorkerId) -> bool {
        let Some(member) = self.by_id.get(&id).map(|&member| member as usize) else {
            return false;
        };
        if self.is_away(member) {
            return false;
        }
        let place = self.place_of(member);
        let rank = self.away.partition_point(|&kept| kept < place);
        self.away.insert(rank, place);
        self.move_member(member, self.shown() + rank);
        self.kept_places_moved();
        self.open_ranges();
        true
    }

    fn take_place_again(&mut self, member: usize) -> bool {
        let Some(rank) = member
            .checked_sub(self.shown())
            .filter(|&rank| rank < self.away.len())
        else {
            return false;
        };
        let place = self.away.remove(rank) as usize;
        self.move_member(member, place.saturating_sub(rank));
        self.kept_places_moved();
        self.open_ranges();
        true
    }

    fn kept_places_moved(&mut self) {
        if self.away.is_empty() {
            self.state &= !(KEEPS | SETTLES);
        } else {
            self.state |= KEEPS;
        }
    }

    fn open_ranges(&mut self) {
        let shown = self.shown() as u32;
        self.open.clear();
        let mut lower = None;
        for range in &self.ranges {
            if range.member < shown {
                self.open.push(Range {
                    lower: lower.take().unwrap_or(range.lower),
                    ..*range
                });
            } else if let Some(below) = self.open.last_mut() {
                below.upper = range.upper;
            } else {
                lower = lower.or(Some(range.lower));
            }
        }
    }

    fn join_came(&mut self) {
        if !self.away.is_empty() {
            self.state |= SETTLES;
        }
    }

    fn owes(&self) -> bool {
        self.state & (LEFT | SETTLES) != 0
    }

    fn settle(&mut self, candidates: &[Candidate]) -> bool {
        let (mut back, mut lost) = (false, false);
        while let Some(member) = self.members.len().checked_sub(1) {
            let kept = self.away.len();
            let Some(id) = self.worker(member).filter(|_| kept != 0) else {
                break;
            };
            if candidates.iter().any(|row| row.id == id) {
                back |= self.take_place_again(member);
            } else {
                lost |= self.remove(id);
            }
            if self.away.len() == kept {
                break;
            }
        }
        if lost {
            self.split_evenly();
        }
        back
    }

    fn member_of(&self, position: u32, id: WorkerId) -> Option<u32> {
        match Self::member_at(&self.members, &self.by_id, position as usize, id)? {
            MemberAt::Row => Some(position),
            MemberAt::Named(member) => Some(member),
        }
    }

    #[inline(always)]
    fn member_at(
        members: &[Member],
        by_id: &FxHashMap<WorkerId, u32>,
        position: usize,
        id: WorkerId,
    ) -> Option<MemberAt> {
        match members.get(position) {
            Some(member) if member.id == id => Some(MemberAt::Row),
            _ => Self::looked_up(by_id, id).map(MemberAt::Named),
        }
    }

    /// Kept out of line: laid into the seating pass, the lookup took the registers the pass counts
    /// in.
    #[cold]
    #[inline(never)]
    fn looked_up(by_id: &FxHashMap<WorkerId, u32>, id: WorkerId) -> Option<u32> {
        by_id.get(&id).copied()
    }

    fn place_members(&mut self) {
        self.by_id.clear();
        for (at, member) in self.members.iter().enumerate() {
            self.by_id.insert(member.id, at as u32);
        }
    }

    /// Out of line: inlined, its loop kept the loads in memory, a store and a load a row.
    #[inline(never)]
    fn seat<const LISTED: bool, const KEPT: bool>(
        &mut self,
        candidates: &[Candidate],
        kept: &[u32],
    ) -> Option<Loads> {
        let seats = if KEPT {
            self.shown()
        } else {
            self.members.len()
        };
        // The pass's stamps are handed out before a row is read: a pass
        // that ends early leaves none that a later pass could meet.
        let since = self.stamp;
        self.since = since;
        self.stamp = since + kept.len() as u64;
        let Self {
            members,
            by_id,
            fenced,
            ..
        } = self;
        let members = members.get_mut(..seats)?;
        let (mut most, mut least, mut lightest) = (0u64, u64::MAX, since);
        let mut twice = false;
        let mut behind = 0;
        for (stamp, &row) in (since + 1..).zip(kept) {
            let id = candidates[row as usize].id;
            if LISTED {
                while fenced.get(behind).is_some_and(|&(at, _)| at < row) {
                    behind += 1;
                }
            }
            let position = row.wrapping_sub(behind as u32) as usize;
            let taken = match Self::member_at(members, by_id, position, id) {
                Some(MemberAt::Row) => &mut members[position],
                Some(MemberAt::Named(member)) => members.get_mut(member as usize)?,
                None if LISTED && fenced.iter().any(|&(_, fenced)| fenced == id) => continue,
                None => return None,
            };
            if taken.seat > since {
                std::hint::cold_path();
                twice = true;
                continue;
            }
            taken.seat = stamp;
            let load = taken.load;
            most = most.max(load);
            if load < least {
                least = load;
                lightest = stamp;
            }
        }
        if lightest == since {
            return Self::seated_at_the_top(members, since, twice);
        }
        Some(Loads {
            most,
            least,
            lightest: (lightest - since - 1) as usize,
            twice,
        })
    }

    #[cold]
    fn seated_at_the_top(members: &[Member], since: u64, twice: bool) -> Option<Loads> {
        let first = members
            .iter()
            .map(|member| member.seat)
            .filter(|&seat| seat > since)
            .min()?;
        Some(Loads {
            most: u64::MAX,
            least: u64::MAX,
            lightest: (first - since - 1) as usize,
            twice,
        })
    }

    fn row_of(&self, member: usize) -> Option<usize> {
        let seat = self.members.get(member)?.seat;
        seat.checked_sub(self.since + 1).map(|at| at as usize)
    }

    fn list(&mut self, candidates: &[Candidate], fenced: impl Fn(WorkerId) -> bool) -> bool {
        let listed = self.members.len();
        let mut back = false;
        self.fenced.clear();
        for candidate in candidates {
            let behind = self.fenced.len() as u32;
            let place = candidate.position.wrapping_sub(behind);
            if let Some(member) = self.member_of(place, candidate.id) {
                back |= !self.away.is_empty() && self.take_place_again(member as usize);
                continue;
            }
            if fenced(candidate.id) {
                self.fenced.push((candidate.position, candidate.id));
            } else {
                self.by_id.insert(candidate.id, self.members.len() as u32);
                self.members.push(Member {
                    id: candidate.id,
                    load: 0,
                    seat: 0,
                });
                if !self.away.is_empty() {
                    self.move_member(self.members.len() - 1, self.shown() - 1);
                }
            }
        }
        let joined = self.members.len() != listed;
        if joined {
            self.split_evenly();
        }
        joined || back
    }

    fn split_evenly(&mut self) {
        let workers = self.members.len() as u32;
        self.ranges.clear();
        if let Some(gap) = SPAN.checked_div(workers) {
            let gap = gap.max(1);
            let order = Self::in_order(&self.away, self.members.len());
            for (place, member) in (0..workers).zip(order) {
                let upper = if place + 1 == workers {
                    u32::MAX
                } else {
                    (place + 1) * gap - 1
                };
                self.ranges.push(Range {
                    member,
                    lower: place * gap,
                    upper,
                });
            }
        }
        self.open_ranges();
        self.cut_for = 0;
    }

    fn remove(&mut self, id: WorkerId) -> bool {
        let Some(at) = self.by_id.get(&id).map(|&at| at as usize) else {
            return false;
        };
        let place = match at.checked_sub(self.shown()) {
            Some(rank) if rank < self.away.len() => self.away.remove(rank),
            _ => self.place_of(at),
        };
        for kept in &mut self.away {
            if *kept > place {
                *kept -= 1;
            }
        }
        self.members.remove(at);
        self.place_members();
        self.kept_places_moved();
        let gone = at as u32;
        for booking in &mut self.window {
            if booking.member == gone {
                booking.member = NONE;
            } else if booking.member != NONE && booking.member > gone {
                booking.member -= 1;
            }
        }
        if let Some(at) = self.ranges.iter().position(|range| range.member == gone) {
            let range = self.ranges.remove(at);
            if let Some(below) = at.checked_sub(1) {
                self.ranges[below].upper = range.upper;
            } else if let Some(above) = self.ranges.first_mut() {
                above.lower = range.lower;
            }
        }
        for range in &mut self.ranges {
            if range.member > gone {
                range.member -= 1;
            }
        }
        self.open_ranges();
        self.cut_for = 0;
        true
    }

    fn rename(&mut self, old: WorkerId, new: WorkerId) -> bool {
        if old != new && self.by_id.contains_key(&new) {
            self.rebook(old, new);
            return self.remove(old);
        }
        let Some(at) = self.by_id.remove(&old) else {
            return false;
        };
        self.members[at as usize].id = new;
        self.by_id.insert(new, at);
        true
    }

    fn rebook(&mut self, from: WorkerId, to: WorkerId) {
        let (Some(&from), Some(&to)) = (self.by_id.get(&from), self.by_id.get(&to)) else {
            return;
        };
        let load = self.members[from as usize].load;
        let stays = &mut self.members[to as usize];
        stays.load = stays.load.saturating_add(load);
        for booking in &mut self.window {
            if booking.member == from {
                booking.member = to;
            }
        }
    }

    fn unnamed(&self, stays: &FxHashSet<WorkerId>) -> Vec<WorkerId> {
        self.workers().filter(|id| !stays.contains(id)).collect()
    }

    /// The date is no later than the newest booking or the issue, whichever is later (a gateway's
    /// later date would age the whole window); `None` means the dispatch aged before it was told.
    fn dispatched_at(
        &self,
        issued_micros: u64,
        since_micros: u32,
        window_micros: u64,
    ) -> Option<u64> {
        let said = issued_micros.saturating_add(u64::from(since_micros));
        let (Some(oldest), Some(newest)) = (self.window.front(), self.window.back()) else {
            return Some(said);
        };
        let at_micros = said.min(newest.at_micros.max(issued_micros));
        let reach = at_micros.saturating_add(window_micros);
        let behind = if self.window.len() < WINDOW_CAP {
            None
        } else {
            self.window.get(1)
        };
        (reach >= oldest.at_micros && behind.is_none_or(|next| reach >= next.at_micros))
            .then_some(at_micros)
    }

    #[inline]
    fn book(&mut self, member: u32, tokens: u32, at_micros: u64, window_micros: u64, clock: Clock) {
        if let Some(booked) = self.members.get_mut(member as usize) {
            booked.load = booked.load.saturating_add(u64::from(tokens));
        }
        while let Some(oldest) = self.window.front() {
            let passed = match clock {
                Clock::Issue => at_micros.abs_diff(oldest.at_micros),
                Clock::Dispatch => at_micros.saturating_sub(oldest.at_micros),
            };
            let aged = passed > window_micros;
            if !aged && self.window.len() < WINDOW_CAP {
                break;
            }
            let left = u64::from(oldest.tokens);
            // A booking whose worker left names no member: `NONE` is past every index.
            if let Some(member) = self.members.get_mut(oldest.member as usize) {
                member.load = member.load.saturating_sub(left);
            }
            self.total = self.total.saturating_sub(left);
            self.window.pop_front();
        }
        self.window.push_back(Booking {
            tokens,
            member,
            at_micros,
        });
        self.total = self.total.saturating_add(u64::from(tokens));
    }

    fn cut_if_due(&mut self, now_micros: u64, interval_micros: u64) {
        if self.next_cut_micros == 0 {
            self.next_cut_micros = now_micros.saturating_add(interval_micros);
            return;
        }
        if now_micros < self.next_cut_micros {
            return;
        }
        self.cut();
        let behind = (now_micros - self.next_cut_micros) / interval_micros.max(1);
        self.next_cut_micros = self
            .next_cut_micros
            .saturating_add(behind.saturating_add(1).saturating_mul(interval_micros));
    }

    fn cut(&mut self) {
        let workers = self.members.len();
        if self.window.is_empty() || workers == 0 {
            return;
        }
        let share = self.total / workers as u64;
        let before = self.cut_for;
        if before != 0 && share <= before.saturating_mul(2) && before <= share.saturating_mul(2) {
            return;
        }
        self.cut_for = share;
        self.sizes.clear();
        self.sizes
            .extend(self.window.iter().map(|booking| booking.tokens));
        self.sizes.sort_unstable();
        let mut classes_left = 1 + self
            .sizes
            .windows(2)
            .filter(|pair| pair[0] != pair[1])
            .count();
        let mut classes = self.sizes.chunk_by(|a, b| a == b).filter_map(|class| {
            let &size = class.first()?;
            Some((size, u64::from(size).saturating_mul(class.len() as u64)))
        });
        self.ranges.clear();
        let mut lower = 0u32;
        let order = Self::in_order(&self.away, workers);
        for (place, member) in (0..workers).zip(order) {
            if place + 1 == workers {
                self.ranges.push(Range {
                    member,
                    lower,
                    upper: u32::MAX,
                });
                break;
            }
            let after = workers - place - 1;
            let mut taken = 0u64;
            let mut upper = None;
            for (size, tokens) in classes.by_ref() {
                taken = taken.saturating_add(tokens);
                upper = Some(size);
                classes_left -= 1;
                if taken >= share || classes_left <= after {
                    break;
                }
            }
            if let Some(size) = upper {
                self.ranges.push(Range {
                    member,
                    lower,
                    upper: size,
                });
                if size == u32::MAX {
                    break;
                }
                lower = size + 1;
            }
        }
        self.open_ranges();
    }

    fn owner(&self, tokens: u32) -> Option<usize> {
        let at = self
            .open
            .binary_search_by(|range| {
                if tokens < range.lower {
                    Ordering::Greater
                } else if tokens > range.upper {
                    Ordering::Less
                } else {
                    Ordering::Equal
                }
            })
            .ok()?;
        (0..=at)
            .rev()
            .chain(at + 1..self.open.len())
            .map(|at| self.open[at].member as usize)
            .find(|&member| {
                self.members
                    .get(member)
                    .is_some_and(|member| member.seat > self.since)
            })
    }
}

impl Lifecycle for Bucket {
    fn on_decision_issued(&self, lease: &Lease, decision: &Decision) {
        if !self.lists.load(atomic::Ordering::SeqCst) {
            return;
        }
        let Some(target) = decision
            .pick()
            .and_then(|pick| pick.targets.as_slice().get(usize::from(lease.target_index)))
        else {
            return;
        };
        let (position, id) = match (lease.side, target.pair) {
            (Side::Decode, Some(pair)) => (pair.decode_position, pair.decode_id),
            _ => (target.position, target.id),
        };
        let listed = self.listed.load();
        for partition in listed.get(&id).into_iter().flatten() {
            let mut pool = partition.lock();
            if let Some(member) = pool.member_of(position, id) {
                pool.book(
                    member,
                    sized_by(lease.tokens, lease.chars),
                    lease.issued_micros,
                    self.interval_micros,
                    Clock::Issue,
                );
            }
        }
    }

    /// A host tells a lease's first dispatch alone; one on the first target returns at once.
    fn on_dispatched(
        &self,
        lease: &Lease,
        target: &Target,
        _side: Side,
        since_decision_micros: u32,
    ) {
        if lease.target_index == 0 {
            return;
        }
        let (position, id) = match (lease.side, target.pair) {
            (Side::Decode, Some(pair)) => (pair.decode_position, pair.decode_id),
            _ => (target.position, target.id),
        };
        if id == lease.booked {
            return;
        }
        let listed = self.listed.load();
        for partition in listed.get(&id).into_iter().flatten() {
            let mut pool = partition.lock();
            let Some(member) = pool.member_of(position, id) else {
                continue;
            };
            let dated = pool.dispatched_at(
                lease.issued_micros,
                since_decision_micros,
                self.interval_micros,
            );
            if let Some(at_micros) = dated {
                pool.book(
                    member,
                    sized_by(lease.tokens, lease.chars),
                    at_micros,
                    self.interval_micros,
                    Clock::Dispatch,
                );
            }
        }
    }

    fn on_membership(&self, change: &Membership<'_>) {
        // The fence takes the word first: a leaver is fenced before any partition forgets it, so no
        // decision finds it unlisted and unfenced.
        let now = Instant::now();
        let stays: FxHashSet<WorkerId> = match *change {
            Membership::Snapshot(ids) => ids.iter().copied().collect(),
            _ => FxHashSet::default(),
        };
        match *change {
            Membership::Added(id) => self.fence.lock().admit(id),
            Membership::Removed(id) => self.fence.lock().retire(id, now),
            Membership::Replaced { old, new } => {
                let mut fence = self.fence.lock();
                fence.retire(old, now);
                fence.admit(new);
            }
            Membership::Snapshot(ids) => {
                // Fenced before the walk reads the table, and read before the fence is taken: every
                // decision that lists waits on the fence.
                let leavers: Vec<WorkerId> = self
                    .listed
                    .load()
                    .keys()
                    .copied()
                    .filter(|id| !stays.contains(id))
                    .collect();
                let mut fence = self.fence.lock();
                if !fence.is_empty() {
                    for &id in ids {
                        fence.admit(id);
                    }
                }
                for id in leavers {
                    fence.retire(id, now);
                }
            }
            // A worker that left a model is not pruned: it serves on, and the fence names no model.
            Membership::Relabelled(_) | Membership::Resized(_) | Membership::Left { .. } => {}
        }
        for (model, partition) in self.partitions.load().iter() {
            let over = {
                let mut pool = partition.lock();
                let changed = match *change {
                    Membership::Removed(id) => pool.remove(id),
                    Membership::Replaced { old, new } => pool.rename(old, new),
                    Membership::Snapshot(_) => {
                        // One a decision was listing at the word is fenced here, before its
                        // partition forgets it.
                        let gone = pool.unnamed(&stays);
                        if !gone.is_empty() {
                            let mut fence = self.fence.lock();
                            for &id in &gone {
                                fence.retire(id, now);
                            }
                        }
                        let mut changed = false;
                        for id in gone {
                            changed |= pool.remove(id);
                        }
                        changed
                    }
                    Membership::Left { id, models } => {
                        models.iter().any(|left| **left == **model) && pool.keep_place(id)
                    }
                    Membership::Added(_) => {
                        pool.join_came();
                        false
                    }
                    Membership::Relabelled(_) | Membership::Resized(_) => false,
                };
                if changed {
                    self.relist(partition, &pool);
                    self.keep_emptied(model, partition, &mut pool)
                } else {
                    None
                }
            };
            if let Some(over) = over {
                self.retire_emptied(&over);
            }
        }
    }

    fn needs_lifecycle(&self) -> bool {
        true
    }

    /// The issue books and the dispatch books again where the request went
    /// elsewhere. A booking ages off: neither end is taken.
    fn hears(&self) -> EventSet {
        EventSet::NONE
            .with(EventKind::Issued)
            .with(EventKind::Dispatched)
    }
}

impl Scorer for Bucket {
    fn name(&self) -> &'static str {
        "bucket"
    }

    fn refuses_by_reports(&self) -> bool {
        false
    }

    // A host that can send a request on unread reads the prompt under this stage: a size of zero
    // would send every request to the owner of the smallest sizes.
    fn needs(&self) -> Needs {
        Needs {
            prompt_size: true,
            ..Needs::default()
        }
    }

    fn orders_at(&self, phase: Phase) -> bool {
        phase == Phase::Prefill
    }

    // The spill test and the nearest-owner fallback turn on every row handed, so which of two rows
    // leads turns on a third.
    fn orders_by_its_rows(&self) -> bool {
        true
    }

    fn score(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        out: &mut [f32],
    ) -> TieBand {
        out.fill(0.0);
        if facts.phase != Phase::Prefill || kept.is_empty() {
            return TieBand::NORMALIZED;
        }
        loop {
            let partition = self.partition(facts.model);
            let mut pool = partition.lock();
            let seated = if pool.rests() {
                pool.seat::<false, false>(candidates, kept)
            } else {
                if pool.owes() {
                    // A partition that left the table between the two
                    // reads takes no decision: the model's next one does.
                    if pool.has_left() {
                        continue;
                    }
                    if pool.settle(candidates) {
                        self.listed_again(&partition, &mut pool);
                    }
                }
                pool.seat::<false, true>(candidates, kept)
            };
            let loads = match seated {
                Some(loads) => loads,
                None => {
                    // The fence is held for the listing pass alone; the guard the feed's walk needs
                    // keeps a leave behind this decision.
                    let joined = {
                        let mut fence = self.fence.lock();
                        fence.expire(Instant::now());
                        if fence.is_empty() {
                            drop(fence);
                            pool.list(candidates, |_| false)
                        } else {
                            pool.list(candidates, |id| fence.holds(id))
                        }
                    };
                    if joined {
                        self.listed_again(&partition, &mut pool);
                    }
                    match pool.seat::<true, false>(candidates, kept) {
                        Some(loads) => loads,
                        None => {
                            self.retire_if_empty(facts.model, &partition, &mut pool);
                            return TieBand::NORMALIZED;
                        }
                    }
                }
            };
            pool.cut_if_due(facts.now_micros, self.interval_micros);
            let spills = loads.most - loads.least > self.abs_threshold
                && loads.most as f64 > f64::from(self.rel_threshold) * loads.least as f64;
            let leads = if spills {
                Some(loads.lightest)
            } else {
                pool.owner(sized_by(facts.prompt_tokens, facts.prompt_chars))
                    .and_then(|member| pool.row_of(member))
            };
            let Some(at) = leads else {
                return TieBand::NORMALIZED;
            };
            if !loads.twice {
                if let Some(score) = out.get_mut(at) {
                    *score = 1.0;
                }
            } else if let Some(lead) = kept.get(at).and_then(|&row| candidates.get(row as usize)) {
                for (&row, score) in kept.iter().zip(out) {
                    if candidates[row as usize].id == lead.id {
                        *score = 1.0;
                    }
                }
            }
            return TieBand::NORMALIZED;
        }
    }
}

#[cfg(test)]
#[path = "../../tests/unit/policies/bucket/tests/mod.rs"]
mod tests;
