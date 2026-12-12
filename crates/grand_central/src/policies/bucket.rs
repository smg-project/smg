//! The `bucket` policy and its scorer, [`Bucket`]: prefill placement by request size.
//!
//! Per model, a partition gives each listed worker a range of request sizes, in listing order, the
//! last open-ended. A prefill decision scores first the worker that owns its prompt's size, so
//! requests of like size meet on one worker; where the owner is no survivor, the nearest listed
//! survivor below it takes the request, else the nearest above. When the most and the least booked
//! survivors differ by more than `abs_threshold` tokens and the most holds more than
//! `rel_threshold` times the least, the balance rule spills: the least booked survivor scores
//! first, whatever its size. Any other phase ([`Scorer::orders_at`]), and a prefill whose size no
//! listed survivor owns a range for, scores every survivor equal: the picker's draw places those.
//!
//! Every issued decision books its tokens on the worker it names
//! ([`Lifecycle::on_decision_issued`]), and a first dispatch on another worker books them there too
//! ([`Lifecycle::on_dispatched`]). A booking leaves the window once older than `adjust_interval_s`.
//! No timer runs: at each interval of the decision's clock ([`RequestFacts::now_micros`]) the
//! ranges are cut again so each carries an equal share of the window's tokens, where a worker's
//! share moved by more than a factor of two since the last cut or the listing changed.
//!
//! The listing follows the view: an unlisted survivor joins at its first decision with the view's
//! other rows, and a changed listing splits [`SPAN`] evenly until the next cut. A removed worker's
//! range goes to the range below; a replaced handle keeps its predecessor's place; a worker that
//! left a model keeps its place there (`Pool::keep_place`). A pruned worker is fenced for a while
//! ([`RETIRED_WORKER_TTL`](crate::stages::retired_workers::RETIRED_WORKER_TTL)): a decision over a
//! view from before its leave lists and seats it nowhere and places the others. All of it is soft
//! state, learned again within one window by a new process or a newly applied spec's scorer.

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

/// How the `bucket` policy is composed: its filters, its scorers and its
/// picker.
pub(crate) fn profile() -> ProfileSpec {
    // Prefill by request size: the range's owner, or the least booked survivor when the balance
    // rule spills, at the stage's defaults; any other phase is the picker's draw.
    ProfileSpec {
        filter: standard_filters(),
        score: vec!["bucket".into()],
        pick: "best".into(),
        sent_ttl_ms: None,
        sent_report_delay_ms: None,
    }
}

/// The sizes, in tokens, a changed listing splits evenly among its workers until the next cut
/// replaces the split. The last range is open-ended whatever the span.
pub const SPAN: u32 = 4096;

/// No member: a booking whose worker left the listing.
const NONE: u32 = u32::MAX;

/// The most bookings a window holds: a clock that stands still would keep every booking, so past
/// this many the oldest leaves as if its interval had passed.
const WINDOW_CAP: usize = 1 << 20;

/// The most partitions kept for models that list nobody. Past it the one that lost its listing
/// first leaves, and its model's next worker starts from an even split and a new cadence.
const EMPTIED_CAP: usize = 64;

/// The partition left the table, for the cap on emptied partitions or as one a decision made and
/// listed nobody in. A decision that still holds it takes the model's next one.
const LEFT: u8 = 1;
/// The partition keeps a place for a worker that left its model.
const KEEPS: u8 = 1 << 1;
/// A worker joined since a place was kept: the next decision settles the
/// kept places by its view.
const SETTLES: u8 = 1 << 2;

/// The size the policy places and books a request by: the count of its
/// token ids, and where it states none the length of its text in
/// characters. The classic `bucket` sizes a request so
/// (`model_gateway/src/policies/bucket.rs:106-110`).
const fn sized_by(tokens: u32, chars: u32) -> u32 {
    if tokens == 0 {
        chars
    } else {
        tokens
    }
}

/// The absolute part of the balance rule, in booked tokens, when the
/// document names none.
pub(crate) const DEFAULT_ABS_THRESHOLD: u32 = 64;

/// The relative part of the balance rule when the document names none.
pub(crate) const DEFAULT_REL_THRESHOLD: f32 = 1.5;

/// The bookings' window and the cut's cadence, in seconds, when the document
/// names none.
pub(crate) const DEFAULT_ADJUST_INTERVAL_S: u32 = 5;

/// The bucket scorer: the owner of the request's size first and every other survivor at zero, or
/// the least booked survivor first when the balance rule spills. See the module's notes for the
/// partition and its window. Of a row it reads the id and the position alone: its loads are its own
/// bookings, never counts a worker object holds
/// ([`Engine::rows_stand_under`](crate::engine::framework::Engine)).
///
/// # Invariants
/// - Each model's partition has its own guard, so deciders of two models share none. A booking
///   takes, one at a time, the guard of each partition that lists its worker.
/// - `fence`, `relisting` and `emptied` may be taken under a partition's guard. No lock is taken
///   under `relisting` or `emptied`, and no partition's guard under `fence`.
/// - A decision holds `fence` for the one pass that lists its view's rows, and lets it go before it
///   seats.
/// - `lists` is set ahead of a `listed` that lists a worker and cleared behind one that lists
///   nobody, so a booking that reads no worker listed reads what the index held at that instant.
#[derive(Debug)]
pub struct Bucket {
    /// The absolute part of the balance rule, in booked tokens.
    abs_threshold: u64,
    /// The relative part of the balance rule.
    rel_threshold: f32,
    /// The window's length and the cut's cadence, in microseconds.
    interval_micros: u64,
    /// One partition a model, each behind its own guard, by the model's
    /// name. The map is replaced whole at a model's first prefill decision.
    partitions: ArcSwap<FxHashMap<Box<str>, Partition>>,
    /// The partitions that list a worker, by its id: where a booking finds
    /// them. Replaced whole when a partition's listing changes.
    listed: ArcSwap<FxHashMap<WorkerId, Vec<Partition>>>,
    /// Whether `listed` lists a worker. A booking at an issue reads it first, so a stage that lists
    /// nobody (as under a profile that places no prefill) books nothing.
    lists: AtomicBool,
    /// One writer of `listed` at a time. It is taken under a partition's
    /// guard and takes none itself.
    relisting: Mutex<()>,
    /// Workers pruned a moment ago, fenced from a listing by a view older than that. One serves the
    /// stage: the feed names an id, not its pool, and a partition made after a leave must see it.
    fence: Mutex<RetiredWorkers>,
    /// The partitions kept for models that list nobody, at most [`EMPTIED_CAP`]. The caller retires
    /// the one pushed out by the cap, under that partition's guard ([`Self::retire_emptied`]).
    emptied: Mutex<Emptied>,
}

/// One model's partition behind its guard, shared with the workers' index.
type Partition = Arc<Mutex<Pool>>;

/// The partitions kept for models that list nobody.
#[derive(Debug, Default)]
struct Emptied {
    /// The last stamp given.
    stamp: u64,
    /// The kept partitions, the one emptied first at the front. [`Bucket::listed_again`] takes out
    /// the entry of one that lists a worker again, so each entry is a model that lists nobody.
    kept: VecDeque<KeptEmptied>,
}

/// A partition kept for a model that lists nobody, by the model's name and
/// the stamp of its emptying.
#[derive(Debug)]
struct KeptEmptied {
    model: Box<str>,
    partition: Partition,
    stamp: u64,
}

/// One model's partition and its window.
#[derive(Debug)]
struct Pool {
    /// The listed workers: those a row can take first, in listing order, so a view in that order
    /// finds each at its row's position; then those a place is kept for ([`Self::away`]).
    members: Vec<Member>,
    /// The kept places, ascending, each a position in the listing's order ([`Self::in_order`]) of a
    /// worker that left the model ([`Self::keep_place`]).
    away: Vec<u32>,
    /// The ranges in ascending order, contiguous from zero while any stand.
    ranges: Vec<Range>,
    /// The ranges a size is looked up in: `ranges`, with each kept place's range joined to the one
    /// that serves it ([`Self::open_ranges`]).
    open: Vec<Range>,
    /// The bookings of the window, oldest first.
    window: VecDeque<Booking>,
    /// The tokens the window holds.
    total: u64,
    /// A worker's share of the window at the last cut. Zero after the
    /// listing changed, so the next cut is made whatever the share.
    cut_for: u64,
    /// The instant of the next cut on the host's clock; zero before the
    /// model's first prefill decision.
    next_cut_micros: u64,
    /// Each listed worker's place in `members`, by its id: a row that does
    /// not stand at its member's place is found here, never searched for.
    by_id: FxHashMap<WorkerId, u32>,
    /// What a decision must settle before it seats, one bit each ([`LEFT`], [`KEEPS`],
    /// [`SETTLES`]); zero while nothing is.
    state: u8,
    /// The stamp of the emptying that left the partition listing nobody,
    /// zero while it lists a worker and before it listed one.
    emptied: u64,
    /// The last stamp a surviving row was handed ([`Self::seat`]). Only counts up, so no member's
    /// seat is cleared between two decisions.
    stamp: u64,
    /// The stamp the seating pass in progress started behind: a member
    /// whose stamp is past it is taken in that pass.
    since: u64,
    /// The view's rows the partition does not list and the fence names, by view position and id, in
    /// view order. Written where a decision lists; reused between decisions.
    fenced: Vec<(u32, WorkerId)>,
    /// The window's sizes in ascending order, for the cut. Reused.
    sizes: Vec<u32>,
}

#[derive(Debug)]
struct Member {
    id: WorkerId,
    /// The tokens of the window booked on this worker.
    load: u64,
    /// The stamp of the surviving row that took the member last, zero
    /// before any did.
    seat: u64,
}

/// The sizes one member owns, both ends included.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Range {
    member: u32,
    lower: u32,
    upper: u32,
}

#[derive(Clone, Copy, Debug)]
struct Booking {
    tokens: u32,
    /// The member booked, or [`NONE`] once its worker left the listing.
    member: u32,
    at_micros: u64,
}

/// Whose clock dates a booking.
#[derive(Clone, Copy, Debug)]
enum Clock {
    /// The decider's own, at a decision's issue. It can go back.
    Issue,
    /// A gateway's word of a dispatch, told after the fact. A date behind
    /// the window's is late, and no clock that went back.
    Dispatch,
}

/// The booked tokens of a decision's surviving members: the most, the least,
/// and the first member that holds the least, by the place among the
/// survivors of the row that took it.
#[derive(Clone, Copy, Debug)]
struct Loads {
    most: u64,
    least: u64,
    lightest: usize,
    /// Whether a worker stood in two of the surviving rows: a member's
    /// stamp then names the first of its rows alone.
    twice: bool,
}

/// Where a row's worker has its member ([`Pool::member_at`]).
#[derive(Clone, Copy, Debug)]
enum MemberAt {
    /// At the row's own position.
    Row,
    /// Where its id names it.
    Named(u32),
}

impl Bucket {
    pub fn new(params: &BucketParams) -> Self {
        Self {
            abs_threshold: u64::from(params.abs_threshold.unwrap_or(DEFAULT_ABS_THRESHOLD)),
            rel_threshold: params.rel_threshold.unwrap_or(DEFAULT_REL_THRESHOLD),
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

    /// The partition of `model`, made empty at the model's first prefill
    /// decision. Where two deciders bring one model at once, both end on
    /// the entry that stood first.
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

    /// Take `partition` out of the table where it still stands under
    /// `model`: an entry made since under the same name stays. The caller
    /// holds the partition's guard and has marked it as one that left.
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

    /// Retire a partition that never listed a worker, under its guard, which the caller holds as
    /// `pool`: mark it as one that left ([`Pool::leave_if_empty`]) and take it out of the table
    /// ([`Self::forget`]). One that lists a worker, or is kept for its model's next worker
    /// ([`Self::keep_emptied`]), stays.
    fn retire_if_empty(&self, model: &str, partition: &Partition, pool: &mut Pool) {
        if pool.leave_if_empty() {
            self.forget(model, partition);
        }
    }

    /// Keep a partition the feed emptied for its model's next worker: its window, cadence and kept
    /// places stay, and it takes this emptying's stamp. One that lists a worker or bears a stamp is
    /// left as it is. Returns the entry [`EMPTIED_CAP`] pushes out, which the caller retires once
    /// it holds no partition's guard ([`Self::retire_emptied`]). `pool` is the partition's own,
    /// held by its guard.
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

    /// Retire the partition that left the kept ones for the cap, where it
    /// still bears the stamp of that emptying: it is marked as one that
    /// left and taken out of the table. One that listed a worker before
    /// this step took its guard bears that stamp no longer and stays. The
    /// caller holds no partition's guard.
    fn retire_emptied(&self, over: &KeptEmptied) {
        let mut pool = over.partition.lock();
        if pool.leave_if_stamped(over.stamp) {
            self.forget(&over.model, &over.partition);
        }
    }

    /// A decision's listing gained a worker: the workers' index follows ([`Self::relist`]), and the
    /// partition's emptying stamp and kept entry go, so a model that loses and regains its workers
    /// takes no other model's place under the cap. `pool` is the partition's own, held by its
    /// guard.
    fn listed_again(&self, partition: &Partition, pool: &mut Pool) {
        self.relist(partition, pool);
        if let Some(stamp) = pool.drop_emptying_stamp() {
            self.emptied.lock().kept.retain(|kept| kept.stamp != stamp);
        }
    }

    /// Write a partition's listing into the workers' index: the partition
    /// under each worker it lists and under no other. A worker whose place
    /// it keeps is not listed. `pool` is the partition's own, which the
    /// caller holds by its guard, so no booking falls between a listing and
    /// its entry here.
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
        // The word stands true around an index that lists a worker: set
        // ahead of its store, cleared behind the store of one that lists
        // nobody.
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

    /// The workers of the listing: those a row can take in the order they
    /// were listed, then those a place is kept for.
    fn workers(&self) -> impl Iterator<Item = WorkerId> + '_ {
        self.members.iter().map(|member| member.id)
    }

    /// How many members a row can take: the listing's, but for those a
    /// place is kept for, which stand behind them.
    fn shown(&self) -> usize {
        self.members.len().saturating_sub(self.away.len())
    }

    /// The workers a booking may land on: the listing's, but for those a
    /// place is kept for.
    fn booked_workers(&self) -> impl Iterator<Item = WorkerId> + '_ {
        self.members
            .iter()
            .take(self.shown())
            .map(|member| member.id)
    }

    /// The worker a member is.
    fn worker(&self, member: usize) -> Option<WorkerId> {
        self.members.get(member).map(|member| member.id)
    }

    /// Whether `member` is one a place is kept for.
    fn is_away(&self, member: usize) -> bool {
        member >= self.shown()
    }

    /// Whether a booking may land on a worker here: the partition lists a
    /// worker that has not left the model.
    fn lists_somebody(&self) -> bool {
        self.members.len() > self.away.len()
    }

    /// The members in the order of the listing, by `away`'s kept places
    /// over `members` members: each worker a place is kept for stands
    /// where it was listed, among the others in their own order. A cut and
    /// an even split hand out the ranges in this order.
    fn in_order(away: &[u32], members: usize) -> impl Iterator<Item = u32> + '_ {
        let shown = members.saturating_sub(away.len()) as u32;
        // How many kept places stand before the place at hand.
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

    /// The place in the listing's order of `member`, one a row can take:
    /// each kept place at or before it stands it one further.
    fn place_of(&self, member: usize) -> u32 {
        let mut place = member as u32;
        for &kept in &self.away {
            if kept <= place {
                place += 1;
            }
        }
        place
    }

    /// Move the member at `from` to `to`, and each member between the two
    /// one step toward `from`. The index by id, the window's bookings and
    /// the ranges follow their members.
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

    /// Whether a decision has nothing to settle before it seats: the
    /// partition stands in the table, keeps no place and owes no join's
    /// settling.
    fn rests(&self) -> bool {
        self.state == 0
    }

    /// Whether the partition left the table. The decision that still holds
    /// it takes the model's next one.
    fn has_left(&self) -> bool {
        self.state & LEFT != 0
    }

    /// Mark the partition as one that left the table, where it never
    /// listed a worker. Whether it did: its caller takes it out of the
    /// table under the same guard ([`Bucket::retire_if_empty`]). One kept
    /// for its model's next worker stays.
    fn leave_if_empty(&mut self) -> bool {
        let empty = self.members.is_empty() && self.emptied == 0;
        if empty {
            self.state |= LEFT;
        }
        empty
    }

    /// The window keeps what it holds and gives back the room it grew to.
    fn shrink_window(&mut self) {
        self.window.shrink_to_fit();
    }

    /// Take `stamp`, the stamp of the emptying that left the partition
    /// listing nobody: the table's newest, which the table raised for it
    /// and keeps the partition by ([`Bucket::keep_emptied`]). No emptying
    /// is stamped zero, which says that the partition bears no stamp.
    fn stamp_emptying(&mut self, stamp: u64) {
        debug_assert!(stamp != 0, "zero says that it bears no stamp");
        self.emptied = stamp;
    }

    /// Mark the partition as one that left the table, where it still bears
    /// `stamp`, the stamp of the emptying it was kept by. Whether it does:
    /// its caller takes it out of the table under the same guard
    /// ([`Bucket::retire_emptied`]). One that listed a worker since bears
    /// that stamp no longer and stays.
    fn leave_if_stamped(&mut self, stamp: u64) -> bool {
        let same = self.emptied == stamp;
        if same {
            self.state |= LEFT;
        }
        same
    }

    /// The partition lists a worker again: the stamp of its emptying goes.
    /// The stamp it bore, where it bore one: the table drops its entry among
    /// the kept ones by it ([`Bucket::listed_again`]).
    fn drop_emptying_stamp(&mut self) -> Option<u64> {
        let stamp = mem::take(&mut self.emptied);
        (stamp != 0).then_some(stamp)
    }

    /// Keep the place of a worker that left the model: its member keeps its range, load and
    /// bookings and is no row's member: no booking lands on it, and its sizes go to the seated
    /// owner below, else above. It moves behind the members a row can take, so a view that shows it
    /// no more finds each row at its member's position again. Whether a listed worker's place was
    /// kept: the workers' index then follows ([`Bucket::relist`]).
    fn keep_place(&mut self, id: WorkerId) -> bool {
        let Some(member) = self.by_id.get(&id).map(|&member| member as usize) else {
            return false;
        };
        if self.is_away(member) {
            return false;
        }
        let place = self.place_of(member);
        // The kept places stand in the listing's order, and so do their
        // members.
        let rank = self.away.partition_point(|&kept| kept < place);
        self.away.insert(rank, place);
        self.move_member(member, self.shown() + rank);
        self.kept_places_moved();
        self.open_ranges();
        true
    }

    /// Give `member` its place back where one is kept for it: it moves
    /// among the members a row can take, to where it was listed. No range
    /// and no load changes. Whether a place was kept for it.
    fn take_place_again(&mut self, member: usize) -> bool {
        let Some(rank) = member
            .checked_sub(self.shown())
            .filter(|&rank| rank < self.away.len())
        else {
            return false;
        };
        let place = self.away.remove(rank) as usize;
        // The kept places before its own stand behind the members a row
        // can take: among those it stands that many positions nearer the
        // head.
        self.move_member(member, place.saturating_sub(rank));
        self.kept_places_moved();
        self.open_ranges();
        true
    }

    /// The partition's state follows its kept places: with none it keeps
    /// none and owes no settling.
    fn kept_places_moved(&mut self) {
        if self.away.is_empty() {
            self.state &= !(KEEPS | SETTLES);
        } else {
            self.state |= KEEPS;
        }
    }

    /// Write the ranges a size is looked up in again, from the ranges and
    /// the kept places: a kept place's range joins the range below it, and
    /// the one above where none stands below, as a removed worker's does
    /// ([`Self::remove`]). So a size of a kept place goes to the seated
    /// owner below, else above, and a kept place costs no lookup a step.
    fn open_ranges(&mut self) {
        let shown = self.shown() as u32;
        self.open.clear();
        // The lower end of the kept ranges that no open range stands below.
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

    /// A worker joined somewhere: where the partition keeps a place, its
    /// next decision settles the kept places by its view
    /// ([`Self::settle`]).
    fn join_came(&mut self) {
        if !self.away.is_empty() {
            self.state |= SETTLES;
        }
    }

    /// Whether a decision owes a step before it seats that a kept place
    /// alone does not ask: the partition left the table, or a join came
    /// since a place was kept.
    fn owes(&self) -> bool {
        self.state & (LEFT | SETTLES) != 0
    }

    /// Settle the kept places after a join, by the view of the decision in progress: a worker the
    /// view shows takes its place again, with its range and load; any other is removed, and then
    /// the span is split evenly among the members left. Whether a worker took its place again: the
    /// partition then lists a worker it did not ([`Bucket::listed_again`]).
    fn settle(&mut self, candidates: &[Candidate]) -> bool {
        let (mut back, mut lost) = (false, false);
        // The last kept place first: its member is the listing's last, and
        // each step takes one place out of the kept ones.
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

    /// The member a worker is: the one at its row's position where the
    /// listing and the view stand in one order, else the one its id names.
    /// No member is searched for: a view in another order, or with two
    /// rows a worker, costs a lookup a row.
    fn member_of(&self, position: u32, id: WorkerId) -> Option<u32> {
        match Self::member_at(&self.members, &self.by_id, position as usize, id)? {
            MemberAt::Row => Some(position),
            MemberAt::Named(member) => Some(member),
        }
    }

    /// Where `id`'s member is, for a row at `position`: at that position where the member there
    /// bears the id, else where `by_id` names it. It takes split borrows so the seating pass and
    /// [`Self::member_of`] share one test. Inlined: a caller that takes `members[position]` on
    /// `MemberAt::Row` asks no second bounds check.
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

    /// The member `id` names. It stands out of line, off the road of a row
    /// that stands at its member's position: laid into the seating pass,
    /// the lookup took the registers the pass counts in.
    #[cold]
    #[inline(never)]
    fn looked_up(by_id: &FxHashMap<WorkerId, u32>, id: WorkerId) -> Option<u32> {
        by_id.get(&id).copied()
    }

    /// Write every member's place under its id again, after the places
    /// moved.
    fn place_members(&mut self) {
        self.by_id.clear();
        for (at, member) in self.members.iter().enumerate() {
            self.by_id.insert(member.id, at as u32);
        }
    }

    /// Seat each survivor at its member and read the loads in `kept` order. `None` where a survivor
    /// is not listed, with `KEPT` (the partition keeps a place) where its place is kept, or where
    /// nobody sits. With `LISTED` (after [`Self::list`]) a survivor the fence names is seated
    /// nowhere, and a row behind fenced rows is looked for that many places nearer the head. Out of
    /// line: inlined, its loop kept the loads in memory, a store and a load a row.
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
        // The stamp of the row that took the lightest member: the pass's
        // start while no load read under the type's top.
        let (mut most, mut least, mut lightest) = (0u64, u64::MAX, since);
        let mut twice = false;
        // How many of the view's fenced rows stand before the row at hand.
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
                // The usual row: its member stands at its own position,
                // which the test read under its bound.
                Some(MemberAt::Row) => &mut members[position],
                // A member past the seats is a kept place's: the view shows
                // its worker again.
                Some(MemberAt::Named(member)) => members.get_mut(member as usize)?,
                None if LISTED && fenced.iter().any(|&(_, fenced)| fenced == id) => continue,
                None => return None,
            };
            if taken.seat > since {
                // A worker in two of the rows is the rare one: the row
                // that takes its member first falls through.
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

    /// The loads of a pass in which no seated member's load read under the
    /// type's top. Nobody was seated, or every seated load stands at the
    /// top: the first member seated is then the lightest, as the pass's
    /// own order has it.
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

    /// The place among the survivors of the first row that took `member`
    /// in the decision in progress.
    fn row_of(&self, member: usize) -> Option<usize> {
        let seat = self.members.get(member)?.seat;
        seat.checked_sub(self.since + 1).map(|at| at as usize)
    }

    /// List each row of the view the partition does not list, in the view's order, but for one
    /// `fenced` names (pruned a moment ago, so the view is older than its leave): those are kept,
    /// with their view positions, for the seating. A join keeps the loads held and splits the span
    /// evenly among all members; a row whose place is kept takes it back, with its range and load,
    /// and splits nothing. Whether a row joined or took its place again ([`Bucket::listed_again`]).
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
                    // The row is the listing's last, and it stands behind
                    // the members a row can take, ahead of the workers a
                    // place is kept for.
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

    /// [`SPAN`] in equal ranges, one a member in the listing's order, the
    /// last open-ended. The split is provisional: the next cut is made
    /// whatever the share, from the sizes the window holds by then.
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

    /// Forget a worker's place, load and range; the range below takes the range over (the one above
    /// when it was the first). Its bookings stay in the window for the next cut, on no worker's
    /// load, and the next cut is made whatever the share. A place kept for it goes too, and each
    /// kept place above it stands a place lower. Whether the worker was listed.
    fn remove(&mut self, id: WorkerId) -> bool {
        let Some(at) = self.by_id.get(&id).map(|&at| at as usize) else {
            return false;
        };
        // Its place in the listing's order: its kept one where it has one.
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

    /// The same worker under a new handle keeps its place, range and load. Where a view listed the
    /// new handle before this word came, the worker keeps that view's place with the load of both
    /// handles: the old handle's bookings move to it, then its member leaves as a removed worker's
    /// does. Whether the listing changed.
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

    /// Move the window's bookings of `from`'s member, and their tokens,
    /// onto `to`'s: one worker's load, under the handle that stays. Each
    /// booking then ages off that handle. `from`'s member keeps its count
    /// of the load: the caller removes the member next, and the count with
    /// it.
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

    /// The listed workers `stays`, a snapshot's names, leaves out.
    fn unnamed(&self, stays: &FxHashSet<WorkerId>) -> Vec<WorkerId> {
        self.workers().filter(|id| !stays.contains(id)).collect()
    }

    /// The instant a dispatch books at: `since_micros` after `issued_micros`, no later than the
    /// newest booking or the issue, whichever is later (a gateway's date past every other would age
    /// the whole window); with no booking on file, as said. `None` where that instant is more than
    /// `window_micros` before the window's front, or, in a full window, as far before the booking
    /// behind the front (the cap takes the front next): the dispatch aged before it was told.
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
        // The newest date a booking can bear and not be aged by this one.
        let reach = at_micros.saturating_add(window_micros);
        let behind = if self.window.len() < WINDOW_CAP {
            None
        } else {
            self.window.get(1)
        };
        (reach >= oldest.at_micros && behind.is_none_or(|next| reach >= next.at_micros))
            .then_some(at_micros)
    }

    /// Book `tokens` on `member` at `at_micros`, first taking off the bookings older than the
    /// window, each with its tokens off its member's load. At an issue so does one more than the
    /// window newer (a clock that went back); a dispatch's date is late, so none leaves for being
    /// newer. A booking dated a little before the window's oldest drops nothing on its account.
    /// Inlined: a call on the issue's booking costs every decision.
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
            // A booking whose worker left names no member: `NONE` is past
            // every index.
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

    /// Make the cut where the decision's clock has reached it. The model's
    /// first prefill decision starts the cadence one interval ahead; a
    /// decision several intervals behind makes one cut and keeps the
    /// cadence's phase.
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

    /// Cut the ranges again where a worker's share of the window's tokens moved by more than a
    /// factor of two since the last cut, or the listing changed. In listing order each but the last
    /// takes whole size classes, ascending, until it reaches its share or the classes left are no
    /// more than the workers after it; the last takes the open end. With fewer classes than workers
    /// a worker owns no range until the next cut, and the balance rule evens the load meanwhile.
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
        // A class is the bookings of one size, with the tokens they add up to.
        let mut classes_left = self.sizes.chunk_by(|a, b| a == b).count();
        let mut classes = self.sizes.chunk_by(|a, b| a == b).filter_map(|class| {
            Some((
                *class.first()?,
                class.iter().map(|&size| u64::from(size)).sum::<u64>(),
            ))
        });
        self.ranges.clear();
        let mut lower = 0u32;
        // The listing's order: a kept place takes its share where its
        // worker was listed.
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
                lower = size.saturating_add(1);
            }
        }
        self.open_ranges();
    }

    /// The member a size goes to among the seated: the owner of the size's
    /// range, else the nearest seated owner below it in the partition, else
    /// the nearest above; by its position in `members`. The lookup is over
    /// the open ranges, where a kept place's sizes stand under the range
    /// that serves them.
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
    /// Books the lease's tokens on the worker the lease names, in every
    /// partition that lists it, at the lease's instant: a decode-side lease
    /// names its pair's decode, any other the target itself.
    fn on_decision_issued(&self, lease: &Lease, decision: &Decision) {
        // Every issue of the engine is told to the stage. One that lists
        // nobody returns ahead of the index's read.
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

    /// A dispatch on a worker other than the one the issue booked ([`Lease::booked`]) books the
    /// tokens there too, at the dispatch's instant, unless it aged before it was told. One on the
    /// first target, or another target of the booked worker (another rank, a pair's one prefill),
    /// returns at once; under a host that names no booked worker, only the first target is read as
    /// the issue's. Nothing is un-booked. A host tells a lease's first dispatch alone.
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
        // The worker and its partitions, as the issue reads them.
        let (position, id) = match (lease.side, target.pair) {
            (Side::Decode, Some(pair)) => (pair.decode_position, pair.decode_id),
            _ => (target.position, target.id),
        };
        // Another target of the worker the issue booked.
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
        // The fence takes the word first. A leaver is fenced before any
        // partition forgets it, so no decision finds it unlisted and
        // unfenced, and a worker the feed names is admitted at once.
        let now = Instant::now();
        // A snapshot's names as a set, built once: its word's pass and each
        // partition's ask it of every worker they list.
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
                // Leavers: the indexed workers the snapshot leaves out, fenced before the walk
                // reads the table, so no partition made after that read or already walked lists
                // them. Read before the fence is taken: every decision that lists waits on it.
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
            // A relabel and a resize prune nobody. Nor does a worker that
            // left a model: it serves on, and the fence names no model, so
            // a view older than the word gives it its place there again.
            Membership::Relabelled(_) | Membership::Resized(_) | Membership::Left { .. } => {}
        }
        for (model, partition) in self.partitions.load().iter() {
            // The partition that leaves the kept ones for the cap, where the
            // word emptied this one.
            let over = {
                let mut pool = partition.lock();
                // Whether the word changed this partition's listing.
                let changed = match *change {
                    Membership::Removed(id) => pool.remove(id),
                    Membership::Replaced { old, new } => pool.rename(old, new),
                    Membership::Snapshot(_) => {
                        // The workers the snapshot does not name leave. The fence holds those the
                        // index listed at the word; one a decision was listing then is fenced here,
                        // before its partition forgets it.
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
                    // A worker a registration took off this partition's model keeps its place here,
                    // unlisted; the partitions of the models the word does not name list it on.
                    Membership::Left { id, models } => {
                        models.iter().any(|left| **left == **model) && pool.keep_place(id)
                    }
                    // A worker joins from a view of its pool: the feed names
                    // an id and not the pool it serves. Its word settles the
                    // places this partition keeps, at its next decision.
                    Membership::Added(_) => {
                        pool.join_came();
                        false
                    }
                    Membership::Relabelled(_) | Membership::Resized(_) => false,
                };
                if changed {
                    // The index follows a listing that changed, under its
                    // guard. A model whose last worker left keeps its
                    // partition for its next one.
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

    /// The bookings and the listing are the stage's whole state, and these
    /// calls alone keep them: under a host that makes none, every size is
    /// placed by an even split, nothing spills and a worker that left stays
    /// listed.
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

    // Places by its book of issues and dispatches: a late one moves the pick.
    fn refuses_by_reports(&self) -> bool {
        false
    }

    // A prefill is placed by the prompt's size, so a host that can send a
    // request on unread reads it under this stage: a size of zero would
    // send every request to the owner of the smallest sizes.
    fn needs(&self) -> Needs {
        Needs {
            prompt_size: true,
            ..Needs::default()
        }
    }

    // A prefill alone is led by a worker. A request of any other phase is
    // given one value a row ahead of its model's partition: it lists
    // nobody, cuts nothing and takes no guard.
    fn orders_at(&self, phase: Phase) -> bool {
        phase == Phase::Prefill
    }

    // The spill test sets the most booked tokens against the least over
    // the rows handed, and a size whose owner is not among them goes to
    // the nearest one that is: which of two rows leads turns on a third.
    // So a pair that states a route's rule is decided among the prefills
    // the rule takes.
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
                    // A worker joined since a place was kept: this view
                    // says who serves the model, and the index follows a
                    // worker that took its place again.
                    if pool.settle(candidates) {
                        self.listed_again(&partition, &mut pool);
                    }
                }
                pool.seat::<false, true>(candidates, kept)
            };
            let loads = match seated {
                Some(loads) => loads,
                None => {
                    // A survivor is unlisted or its place is kept: list the view. A pruned worker
                    // joins nowhere and scores zero. The fence is held for the listing pass alone;
                    // the guard the feed's walk needs keeps a leave behind this decision.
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
                            // A view of fenced rows alone lists nobody: a partition never listed
                            // leaves the table again, as the feed's walk keeps only an entry whose
                            // last worker left.
                            self.retire_if_empty(facts.model, &partition, &mut pool);
                            return TieBand::NORMALIZED;
                        }
                    }
                }
            };
            pool.cut_if_due(facts.now_micros, self.interval_micros);
            let spills = loads.most - loads.least > self.abs_threshold
                && loads.most as f64 > f64::from(self.rel_threshold) * loads.least as f64;
            // The lead by the place among the survivors of the row that
            // took its member: the lightest member's where the loads
            // spill, else the owner's of the request's size.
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
                // Each worker stands in one row: the lead's is the row
                // that took its member.
                if let Some(score) = out.get_mut(at) {
                    *score = 1.0;
                }
            } else if let Some(lead) = kept.get(at).and_then(|&row| candidates.get(row as usize)) {
                // Every row of the lead's worker leads. The row that took
                // a member bears its worker's id: the member stood at the
                // row's position under that id, or the id named it.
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
