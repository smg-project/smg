//! The placed requests that an arrival may put out: what one admission's
//! load limits keep of them for one model, under queues of its scheduler
//! that state the right (`can_preempt`).
//!
//! A request is listed where it is placed, by its host's word, and leaves
//! the list at the first byte of its answer, at the end of its placement,
//! or where an arrival puts it out. One atomic word holds which
//! ([`Mark`]): each side takes it by one compare-and-swap from the first
//! state, so exactly one wins, and a request that was put out is never
//! un-marked.
//!
//! A controller lists the lease of a request that a host placed by its
//! answer, where it hears the request's send ([`List::list_named`]). It
//! hears no word of that host's wait, and no first byte. So an arrival
//! that takes such an entry's mark only names the lease, and the entry
//! leaves the list at the lease's end.
//!
//! The list stands off the lock of the file of tickets, in shards of its
//! own. A listing takes one shard's lock. Leaving the list takes none: the
//! entry stays where it stands, its mark ended, until a listing or the
//! upkeep's pass drops it ([`List::list`], [`List::sweep`]).
//!
//! A request that was put out leaves its room to its order of tickets at
//! the end of its placement, once ([`List::ended`]). A room that no ticket
//! took in that call is owed, and the upkeep's pass hands it on
//! ([`List::owe`]).
//!
//! An admission whose entries state no right keeps no list.

use std::{
    cmp::Reverse,
    sync::{
        atomic::{
            AtomicI32, AtomicU32, AtomicU64, AtomicU8,
            Ordering::{AcqRel, Acquire, Relaxed, Release},
        },
        Arc, Weak,
    },
    task::{Context, Poll, Waker},
};

use parking_lot::Mutex;

use super::{
    booked::{Booked, Left, Under, DECODES, FIRST},
    fits, percent_of, weighted, BandEntries, Exact, LoadLimitRule, LoadLimits, Part, WAITS,
};
use crate::tracking::{lease::Side, rank_credit::SendSize};

/// How many locks a list stands under: a listing takes the one of its
/// turn, so listings that come together take different ones.
const SHARDS: usize = 16;

/// The classes a list keeps its requests in, by band: one for each entry
/// under the highest and one for each run of bands between two entries,
/// the lowest first. A band of the highest entry, or over it, lies
/// under no entry: no request of it is listed.
const CLASSES: usize = 2 * BandEntries::MOST - 1;

/// The most listed requests that one arrival looks at.
pub(crate) const REACH: usize = 32;

/// The most load limits an admission states: one lack is kept for each.
pub(crate) const RULES: usize = 4;

/// The mark of a listed request whose host waits: it may be put out.
const TAKEN: u8 = 0;
/// The mark of a request that an arrival put out.
const PUT_OUT: u8 = 1;
/// The mark of a request whose answer's first byte went.
const FIRST_BYTE: u8 = 2;
/// The mark of a request that ended ahead of both.
const ENDED: u8 = 3;
/// The mark of a request that an arrival put out, behind the end of its
/// placement: its room went to its order, or is owed to it. One request
/// put out hands one room on, once.
const HANDED: u8 = 4;

/// The mark of one placed request that may be put out, and what wakes its
/// host's wait. A listed request keeps one ([`Listed`]). A request that a
/// host placed by its controller's answer keeps one on no list: its
/// controller lists the request's lease, and the frame that names that
/// lease takes the mark ([`Self::put_out`]).
#[derive(Debug)]
pub(crate) struct Mark {
    /// [`TAKEN`] while the request may be put out, then how that ended.
    word: AtomicU8,
    /// What wakes the host's wait where the request is put out.
    waker: Mutex<Option<Waker>>,
}

impl Mark {
    /// The mark of a request that may be put out.
    pub(crate) fn new() -> Self {
        Self {
            word: AtomicU8::new(TAKEN),
            waker: Mutex::new(None),
        }
    }

    /// [`Self::new`] with `waker` laid ahead of any wait: the mark of a
    /// lease that a controller lists ([`List::list_named`]). No host polls
    /// such a mark, so its waker stands from the listing on, and the
    /// arrival that names the lease wakes it.
    #[cfg(feature = "controller")]
    fn waking(waker: Waker) -> Self {
        Self {
            word: AtomicU8::new(TAKEN),
            waker: Mutex::new(Some(waker)),
        }
    }

    /// Whether an arrival put the request out.
    fn was_put_out(&self) -> bool {
        matches!(self.word.load(Acquire), PUT_OUT | HANDED)
    }

    /// Whether the request may still be put out.
    fn stands(&self) -> bool {
        self.word.load(Relaxed) == TAKEN
    }

    /// Takes the mark to `to` where the request may still be put out:
    /// whether this call took it.
    fn take(&self, to: u8) -> bool {
        let taken = self.word.compare_exchange(TAKEN, to, AcqRel, Acquire);
        taken.is_ok()
    }

    /// Whether the mark reads `word`.
    fn reads(&self, word: u8) -> bool {
        self.word.load(Acquire) == word
    }

    /// Takes the mark of a request that an arrival put out to the word of
    /// a room handed on, by one compare-and-swap: whether this call took
    /// it ([`List::ended`]).
    fn hands(&self) -> bool {
        let handed = self.word.compare_exchange(PUT_OUT, HANDED, AcqRel, Acquire);
        handed.is_ok()
    }

    /// The host's wait: ready where the request was put out. Any other
    /// wait leaves `cx`'s waker with the request, and the call that puts
    /// it out wakes it. The mark is read again under the waker's lock: a
    /// put-out that took the mark ahead of that read is seen there, and
    /// one behind it finds the waker.
    pub(crate) fn poll_put_out(&self, cx: &mut Context<'_>) -> Poll<()> {
        if self.was_put_out() {
            return Poll::Ready(());
        }
        let mut waker = self.waker.lock();
        if self.was_put_out() {
            return Poll::Ready(());
        }
        if !waker
            .as_ref()
            .is_some_and(|kept| kept.will_wake(cx.waker()))
        {
            *waker = Some(cx.waker().clone());
        }
        Poll::Pending
    }

    /// Wakes the host's wait, behind the mark.
    fn wake(&self) {
        let waker = self.waker.lock().take();
        if let Some(waker) = waker {
            waker.wake();
        }
    }

    /// The request is named to be put out: its controller's frame names
    /// its lease. Whether this call took the mark, and woke the host's
    /// wait. It does not where the request's first byte went, where the
    /// request ended, or where a frame named it before.
    #[cfg(feature = "follower")]
    pub(crate) fn put_out(&self) -> bool {
        let took = self.take(PUT_OUT);
        if took {
            self.wake();
        }
        took
    }

    /// The first byte of the request's answer goes: whether it may go, as
    /// a listed request reads it ([`List::first_byte`]).
    #[cfg(feature = "follower")]
    pub(crate) fn first_byte(&self) -> bool {
        self.take(FIRST_BYTE) || !self.was_put_out()
    }

    /// The host's wait is let go: whether the request stands put out, as a
    /// listed request reads it ([`List::let_go`]). The link of a host ends
    /// the mark so too, where the request's lease ends there: a frame that
    /// names the lease behind that end takes nothing.
    #[cfg(feature = "follower")]
    pub(crate) fn ended(&self) -> bool {
        !self.take(ENDED) && self.reads(PUT_OUT)
    }
}

/// One listed request: its band, its part and its mark.
#[derive(Debug)]
pub(crate) struct Listed {
    /// The request's mark. Whoever moves it off its first state lessens
    /// the count of the request's class.
    mark: Mark,
    band: i32,
    tokens: u32,
    /// A decode call can replace the pair's estimate with its own token count.
    decode_tokens: AtomicU32,
    /// The tokens left to prefill that the request holds of its load
    /// limits' sum: its booked estimate, and from its send what that send
    /// counts ([`LoadLimits::sent_listed`]).
    uncached: AtomicU32,
    pools: u8,
    /// The pools of `pools` on which the request stands booked or its side
    /// is counted. A side's end clears its pool independently of the other side.
    holding: AtomicU8,
    /// Its class and its shard: where its count stands.
    class: u8,
    shard: u8,
    /// Its turn among the list's listings: the higher was placed later.
    turn: u64,
    /// For a lease that a controller listed ([`List::list_named`]): the
    /// band of the arrival that named it, written where it is named, and
    /// [`UNNAMED`] until then. Such a request is not counted there. Its
    /// host may send a byte first, so its controller counts it where the
    /// lease ends with none ([`LoadLimits::count_put_out`]). `None` for a
    /// request that its host's own engine listed.
    named: Option<AtomicI32>,
}

/// What the entry of a lease that a controller listed keeps for the band
/// of its arrival until an arrival names it ([`List::put_out_held`]). No arrival
/// bears this band and names a request: no band lies under it.
const UNNAMED: i32 = i32::MIN;

impl Listed {
    /// The pools its part books.
    pub(crate) const fn pools(&self) -> u8 {
        self.pools
    }

    /// Whether an arrival put the request out.
    fn was_put_out(&self) -> bool {
        self.mark.was_put_out()
    }

    /// The pool whose part a dispatch of `side` sends: a single's one pool
    /// under whatever side its word names, a pair's prefill's or decode's
    /// own, and none for a pair's other sides, which send nothing.
    fn pool_sent_by(&self, side: Side) -> u8 {
        let pool = if self.pools & DECODES == 0 {
            FIRST
        } else {
            match side {
                Side::Prefill => FIRST,
                Side::Decode => DECODES,
                Side::Single | Side::Encode => 0,
            }
        };
        pool & self.pools
    }

    /// The request's part as its load limits' sums hold it now.
    fn part(&self) -> Part {
        Part {
            tokens: self.tokens,
            uncached: self.uncached.load(Relaxed),
        }
    }

    /// The request's band.
    #[cfg(feature = "controller")]
    pub(crate) const fn band(&self) -> i32 {
        self.band
    }

    /// The band of the arrival that named the lease, for a lease that a
    /// controller listed: read behind the mark ([`List::ended`]). One
    /// arrival names a lease, so the band is that arrival's.
    #[cfg(feature = "controller")]
    pub(crate) fn named_by(&self) -> Option<i32> {
        let by = self.named.as_ref()?.load(Relaxed);
        (by != UNNAMED).then_some(by)
    }

    /// Whether the request may still be put out.
    fn stands(&self) -> bool {
        self.mark.stands()
    }

    /// Takes the mark to `to` where the request may still be put out:
    /// whether this call took it.
    fn take(&self, to: u8) -> bool {
        self.mark.take(to)
    }

    /// The host's wait ([`Mark::poll_put_out`]).
    pub(crate) fn poll_put_out(&self, cx: &mut Context<'_>) -> Poll<()> {
        self.mark.poll_put_out(cx)
    }

    /// Wakes the host's wait, behind the mark.
    fn wake(&self) {
        self.mark.wake();
    }
}

/// What a controller keeps of a lease whose request an arrival may put out,
/// under the lease's number
/// ([`Admitted::keep_out`](super::Admitted::keep_out)). A controller hears
/// no word of a host's wait. So it lists the lease of every such request
/// where it hears the request's send, and names that lease to its gateway
/// where an arrival puts the request out.
#[cfg(feature = "controller")]
#[derive(Debug)]
pub(crate) enum OfLease {
    /// From the lease's filing to the word of its send: the request as the
    /// admission step passed it. It holds the load limits whose list takes
    /// the request, its part with the pools that part books, and its band.
    Offered {
        room: Arc<LoadLimits>,
        part: Part,
        pools: u8,
        band: i32,
        ended: Option<Side>,
    },
    /// From the word of its send to the lease's end: the request's entry
    /// on the list of those load limits.
    Listed {
        room: Arc<LoadLimits>,
        listed: Arc<Listed>,
    },
}

/// One shard of a list: the requests of each class in the order of their
/// listing, and how many of each class may still be put out. An arrival
/// reads the counts with no lock.
#[derive(Debug, Default)]
#[repr(align(64))]
struct Shard {
    live: [AtomicU32; CLASSES],
    listed: Mutex<[Vec<Arc<Listed>>; CLASSES]>,
}

/// A restate keeps the report apart from the host's sends until a victim's counts leave.
#[derive(Clone, Copy, Debug, Default)]
struct Restated {
    reported: Exact,
    sends: [i128; 3],
    ceiling: f64,
}

/// The requests of one admission and one model that may be put out.
#[derive(Debug)]
pub(crate) struct List {
    /// The entries' bands, the lowest entry first, and how many they are:
    /// the bounds of the classes.
    ranges: [(i32, i32); BandEntries::MOST],
    stated: usize,
    /// A request of a band under it may be put out: the highest of the
    /// lowest bands of the entries that state the right.
    over: i32,
    /// How many requests were listed so far: the next one's turn.
    listings: AtomicU64,
    /// The rooms of requests put out that are owed to the order: one for
    /// each whose host let the wait go where no ticket took the room in
    /// that call ([`Self::owe`]).
    owed: AtomicU32,
    restated: [Mutex<Restated>; RULES],
    shards: [Shard; SHARDS],
    /// The load limits that keep the list, for a caller that holds them by
    /// reference alone.
    room: Weak<LoadLimits>,
    /// The model the load limits are of: its order of tickets takes the
    /// room of a request put out.
    model: Box<str>,
}

impl List {
    /// The list of the load limits `room`, of `model`, under `entries`:
    /// `None` where no entry states the right.
    ///
    /// Out of line, and boxed here: the list is large and its shards are
    /// aligned. Made in line, it sizes and aligns the frame of the function
    /// that finds a request's load limits, for every request of every
    /// document.
    #[cold]
    #[inline(never)]
    pub(super) fn of(
        entries: &BandEntries,
        model: &str,
        room: &Weak<LoadLimits>,
    ) -> Option<Box<Self>> {
        let over = entries.right_over()?;
        let (ranges, stated) = entries.ranges();
        Some(Box::new(Self {
            ranges,
            stated,
            over,
            listings: AtomicU64::new(0),
            owed: AtomicU32::new(0),
            restated: Default::default(),
            shards: Default::default(),
            room: Weak::clone(room),
            model: model.into(),
        }))
    }

    /// The model the list is of.
    pub(crate) fn model(&self) -> &str {
        &self.model
    }

    /// Publish the counts and ceiling together, before the sends leave the pool's recent count.
    pub(super) fn restated(
        &self,
        at: usize,
        (was, before): (f64, [i128; 3]),
        (is, after): (f64, [i128; 3]),
        ceiling: f64,
    ) {
        let Some(limit) = self.restated.get(at) else {
            return;
        };
        let mut sum = limit.lock();
        sum.reported = sum.reported.moved(Exact::of(was), Exact::of(is));
        sum.sends = [0, 1, 2].map(|i| sum.sends[i] - before[i] + after[i]);
        sum.ceiling = ceiling;
    }

    /// The class of `band`: the entries and the runs between them, in the
    /// order of their bands. A band under the lowest entry is of class 0,
    /// one of that entry of class 1, and so on.
    fn class_of(&self, band: i32) -> usize {
        let mut class = 0;
        for &(lowest, highest) in self.ranges.iter().take(self.stated) {
            if band < lowest {
                break;
            }
            if band <= highest {
                class += 1;
                break;
            }
            class += 2;
        }
        class.min(CLASSES)
    }

    /// Whether a request of `band` may be put out: an entry that states
    /// the right lies wholly over it.
    pub(crate) const fn holds(&self, band: i32) -> bool {
        band < self.over
    }

    /// Lists a placed request of `band`, whose part `part` books the pools
    /// `pools`: `None` for a band that lies under no entry with the right.
    ///
    /// The listing takes the lock of its turn's shard. Where the ended
    /// entries of its class outnumber the live ones there, it drops them
    /// first: behind a listing a class of a shard holds no more ended
    /// entries than live ones.
    pub(crate) fn list(&self, part: Part, pools: u8, band: i32) -> Option<Arc<Listed>> {
        self.list_as(part, pools, band, Mark::new(), None, |_| {})
    }

    /// [`Self::list`] for the lease of a request that a controller placed,
    /// where that controller hears the request's send. No host waits on
    /// such an entry: `waker` is woken where an arrival names the lease,
    /// and tells the gateway that holds it. The request is counted as put
    /// out by nobody there ([`Listed::named_by`]).
    #[cfg(feature = "controller")]
    pub(crate) fn list_named(
        &self,
        part: Part,
        pools: u8,
        band: i32,
        waker: Waker,
        sent: impl FnOnce(&Listed),
    ) -> Option<Arc<Listed>> {
        let named = Some(AtomicI32::new(UNNAMED));
        self.list_as(part, pools, band, Mark::waking(waker), named, sent)
    }

    /// The one body of a listing: `mark` is the entry's mark, and `named`
    /// says whether the entry is a lease's ([`Self::list_named`]).
    fn list_as(
        &self,
        part: Part,
        pools: u8,
        band: i32,
        mark: Mark,
        named: Option<AtomicI32>,
        sent: impl FnOnce(&Listed),
    ) -> Option<Arc<Listed>> {
        if !self.holds(band) {
            return None;
        }
        let class = self.class_of(band);
        let turn = self.listings.fetch_add(1, Relaxed);
        let at = usize::try_from(turn % SHARDS as u64).unwrap_or(0);
        let shard = self.shards.get(at)?;
        let live = shard.live.get(class)?;
        let listed = Arc::new(Listed {
            mark,
            band,
            tokens: part.tokens,
            decode_tokens: AtomicU32::new(part.tokens),
            uncached: AtomicU32::new(part.uncached),
            pools,
            holding: AtomicU8::new(pools),
            class: u8::try_from(class).unwrap_or(0),
            shard: u8::try_from(at).unwrap_or(0),
            turn,
            named,
        });
        // An arrival must see the first send's counts as soon as it can name the lease.
        sent(&listed);
        let mut classes = shard.listed.lock();
        let of_class = classes.get_mut(class)?;
        let stand = usize::try_from(live.load(Relaxed)).unwrap_or(usize::MAX);
        if of_class.len() > stand.saturating_mul(2) {
            of_class.retain(|kept| kept.stands());
        }
        of_class.push(Arc::clone(&listed));
        live.fetch_add(1, Relaxed);
        Some(listed)
    }

    /// One request left the list: its class counts one less.
    fn left(&self, listed: &Listed) {
        let shard = self.shards.get(usize::from(listed.shard));
        let live = shard.and_then(|shard| shard.live.get(usize::from(listed.class)));
        if let Some(live) = live {
            live.fetch_sub(1, Relaxed);
        }
    }

    /// The first byte of the answer of `listed` goes: whether it may go.
    /// It may not where an arrival put the request out first. A request
    /// whose listing ended with its placement passes, and one that is told
    /// so again reads the same answer.
    pub(crate) fn first_byte(&self, listed: &Listed) -> bool {
        if listed.take(FIRST_BYTE) {
            self.left(listed);
            return true;
        }
        !listed.was_put_out()
    }

    /// The placement of `listed` ended: whether the request was put out
    /// and its room is to hand on now. One that may still be put out leaves
    /// the list here. One that an arrival put out is marked as handed on,
    /// by one compare-and-swap: a second word of its end reads `false`, so
    /// one request put out hands one room on.
    pub(crate) fn ended(&self, listed: &Listed) -> bool {
        if listed.take(ENDED) {
            self.left(listed);
            return false;
        }
        listed.mark.hands()
    }

    /// The host's wait for `listed` is let go: whether the request stands
    /// put out with its placement still to end. The engine then keeps its
    /// listing for that end, which hands its room on ([`Self::ended`]). A
    /// request that may still be put out leaves the list here.
    pub(crate) fn let_go(&self, listed: &Listed) -> bool {
        if listed.take(ENDED) {
            self.left(listed);
            return false;
        }
        listed.mark.reads(PUT_OUT)
    }

    /// Whether a request of a band under `floor` stands listed, read off
    /// the counts with no lock: the classes under the entry whose lowest
    /// band is `floor`.
    fn any_under(&self, floor: i32) -> bool {
        let classes = self.class_of(floor);
        let counts = |shard: &Shard| {
            shard
                .live
                .iter()
                .take(classes)
                .any(|live| live.load(Relaxed) != 0)
        };
        self.shards.iter().any(counts)
    }

    /// Puts out one listed request of a band under `floor`, the lowest band
    /// of the arrival's entry, whose part `serves` the arrival: the one put
    /// out, or `None`.
    ///
    /// The counts are read first: where every class under the entry reads
    /// zero, nothing more is read and no lock is taken. Else the classes
    /// are walked the lowest first, each shard from its newest entry, and
    /// [`REACH`] entries are read at the most over all of them, ended ones
    /// too. The walk stops behind the first class that holds a request
    /// which serves. Of the requests read there, the one of the lowest band
    /// goes, and of that band the one placed last: one compare-and-swap
    /// takes its mark. Where its first byte or its end took the mark first,
    /// nobody is put out.
    ///
    /// `by` is the arrival's band. A lease that a controller listed takes
    /// it ahead of its mark, by one compare-and-swap from [`UNNAMED`]: the
    /// arrival whose band the entry takes tries the mark, and any other
    /// gives up there, as where the mark is lost. The walk holds no lock
    /// where it ends, so two arrivals may choose one request. The lease's
    /// end reads the mark first, so it reads the band of the one arrival
    /// that put the request out, and never ahead of that write.
    #[cfg(test)]
    pub(crate) fn put_out(
        &self,
        floor: i32,
        by: i32,
        serves: impl Fn(&Listed) -> bool,
    ) -> Option<Arc<Listed>> {
        self.put_out_held(floor, by, serves, |_| true)
    }

    /// The put-out above, where the request chosen goes only if `holds`
    /// says so of it too: read once, behind the walk and its locks, ahead
    /// of the compare-and-swap. The arrival's look calls this one.
    pub(crate) fn put_out_held(
        &self,
        floor: i32,
        by: i32,
        serves: impl Fn(&Listed) -> bool,
        holds: impl FnOnce(&Listed) -> bool,
    ) -> Option<Arc<Listed>> {
        if !self.any_under(floor) {
            return None;
        }
        let mut reach = REACH;
        let mut best: Option<Arc<Listed>> = None;
        for class in 0..self.class_of(floor) {
            let stands = |shard: &&Shard| {
                let live = shard.live.get(class);
                live.is_some_and(|live| live.load(Relaxed) != 0)
            };
            let holding = self.shards.iter().filter(stands).count();
            if holding == 0 {
                continue;
            }
            // Each shard that holds a request of the class gives its
            // newest entries, two at the least.
            let share = (reach / holding).max(2);
            for shard in self.shards.iter().filter(stands) {
                let classes = shard.listed.lock();
                let Some(of_class) = classes.get(class) else {
                    continue;
                };
                for listed in of_class.iter().rev().take(share.min(reach)) {
                    reach -= 1;
                    if !listed.stands() || !serves(listed) {
                        continue;
                    }
                    let key = |listed: &Listed| (listed.band, Reverse(listed.turn));
                    if best.as_deref().is_none_or(|best| key(listed) < key(best)) {
                        best = Some(Arc::clone(listed));
                    }
                }
                if reach == 0 {
                    break;
                }
            }
            if best.is_some() || reach == 0 {
                break;
            }
        }
        let out = best.filter(|listed| holds(listed)).filter(|listed| {
            let names = listed.named.as_ref().is_none_or(|named| {
                let took = named.compare_exchange(UNNAMED, by, Relaxed, Relaxed);
                took.is_ok()
            });
            names && listed.take(PUT_OUT)
        })?;
        self.left(&out);
        out.wake();
        Some(out)
    }

    /// The room of a request put out is owed to its order: its placement
    /// ended, and no ticket took the room in that call. The upkeep's pass
    /// hands the room on ([`Self::take_owed`]).
    pub(crate) fn owe(&self) {
        self.owed.fetch_add(1, Relaxed);
    }

    /// Takes one room that is owed: whether one was.
    pub(crate) fn take_owed(&self) -> bool {
        let less = |owed: u32| owed.checked_sub(1);
        self.owed.try_update(Relaxed, Relaxed, less).is_ok()
    }

    /// Nothing is owed more: no ticket waits for a room.
    fn forgive(&self) {
        if self.owed.load(Relaxed) != 0 {
            self.owed.store(0, Relaxed);
        }
    }

    /// Drops every ended entry: the upkeep's pass, once a second. Where no
    /// listing comes, an entry whose mark has ended stands until this pass
    /// and no longer.
    pub(super) fn sweep(&self) {
        for shard in &self.shards {
            let mut classes = shard.listed.lock();
            for of_class in classes.iter_mut().filter(|of_class| !of_class.is_empty()) {
                of_class.retain(|kept| kept.stands());
                if of_class.is_empty() {
                    *of_class = Vec::new();
                }
            }
        }
    }

    /// How many entries the list holds, live and ended, and how many of
    /// them are live.
    #[cfg(test)]
    pub(crate) fn held(&self) -> (usize, usize) {
        let mut held = (0, 0);
        for shard in &self.shards {
            let classes = shard.listed.lock();
            for of_class in classes.iter() {
                held.0 += of_class.len();
                held.1 += of_class.iter().filter(|kept| kept.stands()).count();
            }
        }
        held
    }
}

/// What an arrival lacks on one load limit ([`LoadLimits::lacks`]): what
/// the booking's tests read, with what this host added kept as whole counts,
/// so that a part an end frees leaves those counts ahead of the weights.
#[derive(Clone, Copy, Debug)]
struct Lack {
    reported: f64,
    /// The load limit's whole ceiling, and that of the part's band.
    whole: f64,
    ceiling: f64,
    /// Requests, tokens, and tokens left to prefill that this host added
    /// ([`LoadLimits::added`]).
    counts: [i128; 3],
    asked: f64,
    /// The share the host keeps to, read once for the whole look; `None`
    /// at a share of 1.
    share: Option<f64>,
    /// The load limit's weight of each count, and its reopen percent.
    weights: [f64; 3],
    reopen: u8,
}

impl Lack {
    /// A load limit that sizes no request lacks nothing.
    const NONE: Self = Self {
        reported: 0.0,
        whole: f64::INFINITY,
        ceiling: f64::INFINITY,
        counts: [0; 3],
        asked: 0.0,
        share: None,
        weights: [0.0; 3],
        reopen: 100,
    };

    /// Whether the arrival lacks room on the load limit: its tests fail
    /// with nothing freed.
    fn stands(&self) -> bool {
        !self.ends_with([0; 3])
    }

    /// Whether the end of a request of the counts `gone` leaves the arrival
    /// its room: the booking's own test, read with those counts out
    /// ([`LoadLimits::holds_booked`]).
    fn ends_with(&self, gone: [i64; 3]) -> bool {
        let counts = [0, 1, 2].map(|at| self.counts[at] - i128::from(gone[at]));
        let added = weighted(counts, self.weights);
        let used = self.reported + added;
        if super::reaches(used, self.ceiling, 0.0) {
            return false;
        }
        if !fits(self.asked, self.whole, 0.0) {
            return fits(used, percent_of(self.ceiling, self.reopen), 0.0);
        }
        let roomy = fits(self.reported + (added + self.asked), self.ceiling, 0.0);
        let Some(share) = self.share else {
            return roomy;
        };
        let (mine, bound) = super::share_sides(share, added, self.reported, 0.0, self.ceiling);
        (fits(mine, bound, 0.0) || self.ceiling == f64::INFINITY) && roomy
    }
}

impl LoadLimits {
    /// The list of the requests an arrival may put out: `None` under
    /// entries that state no right.
    pub(crate) fn put_out_list(&self) -> Option<&List> {
        self.outs.as_deref()
    }

    /// These load limits as their list keeps them, for a caller that holds
    /// them by reference alone: `None` where they keep no list, or go.
    pub(crate) fn listing(&self) -> Option<Arc<Self>> {
        self.outs.as_deref()?.room.upgrade()
    }

    /// A counted decode states its tokens. A single or prefill states how many
    /// prompt tokens its worker holds. `None` ends the credit of that side alone.
    pub(crate) fn sent_listed(&self, listed: &Listed, side: Side, counted: Option<u32>) {
        let pool = listed.pool_sent_by(side);
        let Some(tokens) = counted else {
            listed.holding.fetch_and(!pool, Relaxed);
            return;
        };
        if pool == DECODES {
            let held = SendSize::stated(tokens).tokens();
            listed.decode_tokens.store(held, Relaxed);
        } else if pool == FIRST && self.sized() {
            listed
                .uncached
                .store(self.left(listed.tokens, tokens), Relaxed);
        }
        listed.holding.fetch_or(pool, Release);
    }

    /// What the end of `listed` frees of the counts of `pool`, by what its
    /// listing holds ([`Listed::holding`]): one request, its tokens and its
    /// tokens left to prefill, or nothing. A send to a worker that left
    /// its pool is credited all the same.
    pub(crate) fn frees(&self, listed: &Listed, pool: usize) -> [i64; 3] {
        let pool = 1 << pool;
        if listed.holding.load(Acquire) & pool == 0 {
            return [0; 3];
        }
        if pool == DECODES {
            return [1, listed.decode_tokens.load(Relaxed).into(), 0];
        }
        let part = listed.part();
        if !self.sized() {
            return [1, part.tokens.into(), 0];
        }
        let whole = Left(part).whole();
        [1, whole.tokens.into(), whole.uncached.into()]
    }

    /// What an arrival of `part` on the pools `pools` lacks on each load
    /// limit, under the ceiling of the part's band ([`Lack`]): the load
    /// limit's use with the part against that ceiling, read as the
    /// booking's own rule reads them ([`Self::book`]). A host that keeps
    /// to a share lacks by the booking's two tests ([`Self::own_sides`]).
    /// A part over a load limit's whole ceiling lacks what stands over the
    /// reopen mark. Either part lacks too where the load limit would stand
    /// at its ceiling behind that end: the booking closes there. A load
    /// limit that sizes no request lacks nothing, whatever its use: it only
    /// gates.
    fn lacks(&self, list: &List, part: impl Booked, pools: u8) -> [Lack; RULES] {
        let mut lacks = [Lack::NONE; RULES];
        let shared = self.hold.share < 1.0;
        let limits = self.rules.iter().zip(&list.restated);
        for (lack, (rule, restated)) in lacks.iter_mut().zip(limits) {
            if !sizes(rule) {
                continue;
            }
            // Read as [`Self::parts`] reads them: the host's part first, the
            // booked parts ahead of the sends.
            let (booked, since) = (&self.booked[rule.pool], &self.since[rule.pool]);
            let requests = booked.requests.load(Acquire) + since.requests.load(Acquire);
            let tokens = booked.tokens.load(Acquire) + since.tokens.load(Acquire);
            let left = if rule.uncached == 0.0 {
                0
            } else {
                self.left.booked.load(Acquire) + self.left.since.load(Acquire)
            };
            #[cfg(test)]
            super::tests::look::run_the_look_step();
            let Restated {
                reported,
                sends,
                ceiling: whole,
            } = *restated.lock();
            let recent = [requests, tokens, left];
            *lack = Lack {
                reported: reported.value(),
                whole,
                ceiling: self.hold.entries.ceiling_of(part.level(), whole),
                counts: [0, 1, 2].map(|i| sends[i] + i128::from(recent[i])),
                asked: asks(rule, part, pools),
                share: shared.then(|| f64::from_bits(self.share.load(Relaxed))),
                weights: rule.weights(),
                reopen: rule.reopen,
            };
        }
        lacks
    }

    /// What an arrival of `band` has to do behind the filing of its ticket,
    /// read with no lock: whether its own request may be listed where it
    /// takes its turn up, and whether a request stands listed that it may
    /// put out.
    ///
    /// Its request may be listed where its band lies under an entry that
    /// states the right. It may put a request out where its own entry
    /// states the right and a class under that entry counts a request: the
    /// look reads those counts again ([`Self::put_out`]). An arrival that
    /// reads no to both takes no lock for either.
    pub(crate) fn sought(&self, band: i32) -> (bool, bool) {
        let Some(list) = self.outs.as_deref() else {
            return (false, false);
        };
        let entries = &self.hold.entries;
        let listed = entries.right_over().is_some_and(|over| band < over);
        let floor = entries.right_of(band);
        (listed, floor.is_some_and(|floor| list.any_under(floor)))
    }

    /// Puts one placed request out for an arrival of `band` that does not
    /// fit, whose part `part` books the pools `pools`: the band of the
    /// request put out, or `None`.
    ///
    /// Nobody is put out for a band whose entry states no right. The
    /// request put out is of a band under the arrival's entry, and its part
    /// is at least what the arrival lacks on each load limit that sizes a
    /// request ([`Self::lacks`]): where the arrival lacks nothing by size,
    /// any listed request serves. The lacks are read behind the list's
    /// counts: an arrival that finds every count at zero reads no load
    /// limit. The request chosen is read again behind the walk: its credit,
    /// then the lacks, and it goes where its credit covers both looks.
    ///
    /// Nobody is put out for a lack on a load limit whose count of sends
    /// takes no end ([`ends_free`]). No send's end frees room there, so a
    /// request put out behind its send would go for nothing. A request
    /// that its host's own engine listed and has not sent is passed over
    /// too, though its booking would end with it: such an entry does not
    /// say whether its request was sent.
    ///
    /// The request is counted as put out here, by both bands. A lease that
    /// a controller listed is only named here: the arrival's band is left
    /// with its entry, and its controller counts it where the lease ends
    /// with no byte sent ([`Self::count_put_out`]).
    pub(crate) fn put_out(&self, part: Part, pools: u8, band: i32) -> Option<i32> {
        let list = self.outs.as_deref()?;
        let floor = self.hold.entries.right_of(band)?;
        if !list.any_under(floor) {
            return None;
        }
        let level = self.hold.entries.level_of(band);
        let look = || {
            if self.sized() {
                let part = Left(part);
                self.lacks(list, Under { part, level }, pools)
            } else {
                self.lacks(list, Under { part, level }, pools)
            }
        };
        let lacks = look();
        // By reference: the record is four lacks wide, and each listed
        // request reads it.
        let mut limits = self.rules.iter().zip(&lacks);
        if limits.any(|(rule, lack)| lack.stands() && !ends_free(rule)) {
            return None;
        }
        let ends_with = |lacks: &[Lack; RULES], gone: &[[i64; 3]; RULES]| {
            lacks
                .iter()
                .zip(gone)
                .all(|(lack, gone)| lack.ends_with(*gone))
        };
        let credit = |listed: &Listed| {
            let mut gone = [[0; 3]; RULES];
            for (gone, rule) in gone.iter_mut().zip(self.rules.iter()) {
                *gone = self.frees(listed, rule.pool);
            }
            gone
        };
        let serves = |listed: &Listed| ends_with(&lacks, &credit(listed));
        // The chosen request's credit is read ahead of the counts the second look reads: a part
        // that grew since the first look is in both, never in the credit alone.
        let holds = |listed: &Listed| {
            let gone = credit(listed);
            ends_with(&look(), &gone)
        };
        let out = list.put_out_held(floor, band, serves, holds)?;
        if out.named.is_none() {
            self.counts.put_out(out.band, band);
        }
        Some(out.band)
    }

    /// Counts one request of `band` as put out by an arrival of `by`: a
    /// controller's count, at the end of a lease that it named and that
    /// ended with no byte sent ([`Listed::named_by`]).
    #[cfg(feature = "controller")]
    pub(crate) fn count_put_out(&self, band: i32, by: i32) {
        self.counts.put_out(band, by);
    }

    /// Drops the ended entries of the list these load limits keep: the
    /// upkeep's pass. A room that is owed is owed to a ticket that waits:
    /// where none does, nothing is owed more.
    pub(super) fn sweep_put_out(&self) {
        if let Some(list) = self.outs.as_deref() {
            list.sweep();
            if self.latch.load(Relaxed) & WAITS == 0 {
                list.forgive();
            }
        }
    }
}

/// Whether a load limit sizes a request: its sum names a `sent.` term, or
/// the tokens left to prefill.
fn sizes(rule: &LoadLimitRule) -> bool {
    rule.terms.sent_requests != 0.0 || rule.terms.sent_tokens != 0.0 || rule.uncached != 0.0
}

/// Whether the end of a sent request frees its part on `rule`: each count
/// of sends that the load limit reads takes ends. A count with a time
/// limit (`sent_ttl_ms`) reads a send to that limit, whatever ends.
fn ends_free(rule: &LoadLimitRule) -> bool {
    let counts = [&rule.sent, &rule.untold, &rule.left];
    counts.into_iter().flatten().all(|count| count.takes_ends())
}

/// What `part`, on the pools `pools`, adds to the use of `rule`: its
/// request and its tokens by the load limit's terms, and the tokens it
/// leaves to prefill where its load limits read them.
fn asks(rule: &LoadLimitRule, part: impl Booked, pools: u8) -> f64 {
    if pools & (1 << rule.pool) == 0 {
        return 0.0;
    }
    let whole = part.whole();
    let left = if part.sized() {
        f64::from(whole.uncached) * rule.uncached
    } else {
        0.0
    };
    rule.asked(whole) + left
}

#[cfg(test)]
#[path = "../../../../tests/unit/engine/framework/admission/put_out/tests.rs"]
mod tests;
