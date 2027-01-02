//! The placed requests that an arrival may put out, kept by one admission's load limits for one
//! model, under queues whose scheduler states `can_preempt`.

use std::{
    cell::Cell,
    cmp::Reverse,
    mem,
    sync::{
        atomic::{
            AtomicI32, AtomicU32, AtomicU64, AtomicU8,
            Ordering::{AcqRel, Acquire, Relaxed, SeqCst},
        },
        Arc, OnceLock, Weak,
    },
    task::{Context, Poll, Waker},
    time::Duration,
};

use parking_lot::{Mutex, MutexGuard};
use rustc_hash::FxHashMap;
use smg_worker::{identity::basic::Worker, runtime::WorkerRuntime};

use super::{
    booked::{Booked, Left, DECODES, FIRST},
    contained, fits, has_room, keep_first, over_bit, Admitted, BandEntries, DeferredPayloads,
    LoadDefer, LoadLimitRule, LoadLimits, Part, WorkerLoad, WAITS,
};
use crate::{
    document::spec::QueuePreemptible,
    engine::{decision::Target, view::WorkerId},
    tracking::{
        lease::Side,
        rank_credit::{EndCredit, SendSize},
        Lease,
    },
};

const SHARDS: usize = 16;

const CLASSES: usize = BandEntries::MOST;

pub(crate) const REACH: usize = 32;

pub(crate) const RULES: usize = 6;

const TAKEN: u8 = 0;
const SENT: u8 = 1;
const PUT_OUT: u8 = 2;
const COMMITTED: u8 = 3;
const ENDED: u8 = 4;
const HANDED: u8 = 5;
const CUT: u8 = 6;
const CUT_HANDED: u8 = 7;

/// Replaces one poll makes before waking the caller to re-poll if still displaced.
const MAX_POLL_RETRIES: u8 = 4;

/// [`TAKEN`] and [`SENT`] must stay the two lowest words: one compare reads either
/// ([`Mark::stands`]), and a request that sent nothing sorts ahead of one that sent a byte.
#[derive(Debug)]
pub(crate) struct Mark {
    word: AtomicU8,
    /// Bumped under `waker`'s lock on every replace, so `Relaxed` is enough.
    epoch: AtomicU32,
    waker: Mutex<Option<Waker>>,
}

impl Mark {
    pub(crate) fn new() -> Self {
        Self {
            word: AtomicU8::new(TAKEN),
            epoch: AtomicU32::new(0),
            waker: Mutex::new(None),
        }
    }

    #[cfg(feature = "controller")]
    fn waking(waker: Waker) -> Self {
        Self {
            word: AtomicU8::new(TAKEN),
            epoch: AtomicU32::new(0),
            waker: Mutex::new(Some(waker)),
        }
    }

    fn was_put_out(&self) -> bool {
        matches!(self.word.load(Acquire), PUT_OUT | HANDED | CUT | CUT_HANDED)
    }

    fn sent_none(&self) -> bool {
        matches!(self.word.load(Acquire), PUT_OUT | HANDED)
    }

    fn stands(&self) -> bool {
        self.word.load(Relaxed) <= SENT
    }

    fn turn(&self, from: u8, to: u8) -> bool {
        let taken = self.word.compare_exchange(from, to, AcqRel, Acquire);
        taken.is_ok()
    }

    fn take(&self, to: u8) -> bool {
        self.turn(TAKEN, to)
    }

    fn end(&self) -> bool {
        let mut word = self.word.load(Acquire);
        while word <= SENT {
            match self.word.compare_exchange(word, ENDED, AcqRel, Acquire) {
                Ok(_) => return true,
                Err(now) => word = now,
            }
        }
        false
    }

    fn unhanded(&self) -> bool {
        matches!(self.word.load(Acquire), PUT_OUT | CUT)
    }

    fn hands(&self) -> bool {
        match self.word.load(Acquire) {
            PUT_OUT => self.turn(PUT_OUT, HANDED),
            CUT => self.turn(CUT, CUT_HANDED),
            _ => false,
        }
    }

    /// The mark is read again under the waker's lock: a put-out that took the mark before that read
    /// is seen there, and one after it finds the waker. Clones and drops run unlocked.
    pub(crate) fn poll_put_out(&self, cx: &mut Context<'_>) -> Poll<()> {
        if self.was_put_out() {
            return Poll::Ready(());
        }
        let (mut fresh, mut mine, mut tries) = (None, None, 0u8);
        loop {
            let mut waker = self.waker.lock();
            let word = self.word.load(Acquire);
            let prev = mine.take();
            let ready = matches!(word, PUT_OUT | HANDED | CUT | CUT_HANDED);
            let owned = (waker.is_some() && prev == Some(self.epoch.load(Relaxed)))
                || waker.as_ref().is_some_and(|k| k.will_wake(cx.waker()));
            let exhausted = !ready && word <= SENT && !owned && tries >= MAX_POLL_RETRIES;
            let old = if ready || word > SENT || owned || exhausted {
                fresh.take()
            } else if let Some(next) = fresh.take() {
                tries += 1;
                let epoch = self.epoch.fetch_add(1, Relaxed).wrapping_add(1);
                let old = waker.replace(next);
                mine = old.is_some().then_some(epoch);
                old
            } else {
                drop(waker);
                fresh = Some(cx.waker().clone());
                continue;
            };
            drop(waker);
            if let Some(w) = old {
                if std::thread::panicking() {
                    contained(|| drop(w));
                }
            }
            if ready {
                return Poll::Ready(());
            } else if exhausted {
                if std::thread::panicking() {
                    contained(|| cx.waker().wake_by_ref());
                } else {
                    cx.waker().wake_by_ref();
                }
                return Poll::Pending;
            } else if mine.is_none() {
                return Poll::Pending;
            }
        }
    }

    fn wake(&self) {
        let waker = self.waker.lock().take();
        if let Some(waker) = waker {
            waker.wake();
        }
    }

    #[cfg(feature = "follower")]
    pub(crate) fn put_out(&self) -> bool {
        let took = self.take(PUT_OUT);
        if took {
            self.wake();
        }
        took
    }

    #[cfg(feature = "follower")]
    pub(crate) fn first_byte(&self) -> bool {
        self.take(COMMITTED) || self.turn(ENDED, COMMITTED) || !self.was_put_out()
    }

    #[cfg(feature = "follower")]
    pub(crate) fn first_byte_went(&self) -> bool {
        self.word.load(Acquire) == COMMITTED
    }

    /// Returns whether the request stands put out; a frame that names the lease after this end
    /// takes nothing.
    #[cfg(feature = "follower")]
    pub(crate) fn ended(&self) -> bool {
        !self.take(ENDED) && self.unhanded()
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Carried {
    pub(crate) seed: u64,
    pub(crate) waited: Duration,
    pub(crate) held_tokens: u32,
    /// `None` with no ticket: the document that lent the load limits that list it charged it.
    /// `Some(UNCHARGED)` marks a request no document charged, so its put-back gives nothing back.
    pub(crate) under: Option<u64>,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) enum Handoff {
    #[default]
    Pending,
    Owed,
    Done,
}

#[derive(Debug)]
struct FirstState {
    on: Option<Weak<WorkerLoad>>,
    owns_guards: bool,
    relinks: bool,
}

#[derive(Debug)]
struct DecodeState {
    on: Option<Weak<WorkerLoad>>,
    tokens: Option<u32>,
}

#[derive(Debug)]
pub(crate) struct Listed {
    /// The request's mark. Whoever takes it off a word of a request that
    /// may still be put out lessens the count of the request's class.
    mark: Mark,
    band: i32,
    part: Part,
    parts: AtomicU64,
    pools: u8,
    holding: AtomicU8,
    sent: AtomicU8,
    live_guards: AtomicU32,
    target: (WorkerId, u16),
    decided: Option<(u64, u64, bool)>,
    sent_at: AtomicU64,
    guard: Guard,
    handoff: Mutex<Handoff>,
    /// Pool 0 membership; `Weak` avoids keeping a departed worker alive.
    on: Mutex<FirstState>,
    /// Active decode membership and token credit (`None` when not holding) under one lock.
    decode: Mutex<DecodeState>,
    class: u8,
    shard: u8,
    always: bool,
    owns_booking: bool,
    turn: u64,
    carried: Carried,
    /// By number and longest wait in microseconds, written once; `None` where no ticket could be
    /// filed.
    back: OnceLock<Option<(u64, u32)>>,
    charge: AtomicU8,
    estimated: AtomicU32,
    named: Option<AtomicI32>,
}

const UNNAMED: i32 = i32::MIN;

const UNASKED: u8 = 0;
const ASKED: u8 = 1;
const TRUED: u8 = 2;
const UNCOUNTED: u8 = 3;

impl Listed {
    pub(crate) const fn pools(&self) -> u8 {
        self.pools
    }

    pub(crate) const fn part(&self) -> Part {
        self.part
    }

    pub(crate) const fn carried(&self) -> Carried {
        self.carried
    }

    pub(crate) fn was_put_out(&self) -> bool {
        self.mark.was_put_out()
    }

    pub(crate) fn mark_sent(&self, side: Side) {
        let pool = self.pool_sent_by(side);
        if pool != 0 {
            self.sent.fetch_or(pool, AcqRel);
        }
    }

    pub(crate) fn note_sent(&self, side: Side, held: bool, since: u32) {
        let ok = held && self.pool_sent_by(side) == FIRST;
        if let Some((_, i, _)) = self.decided.filter(|_| ok) {
            self.sent_at
                .store(i.saturating_add(u64::from(since)), SeqCst);
        }
    }

    fn sent_on(&self, pool: usize) -> bool {
        self.sent.load(Acquire) & (1 << pool) != 0
    }

    pub(crate) fn guard_added(&self) {
        self.live_guards.fetch_add(1, SeqCst);
    }

    pub(crate) fn guard_removed(&self) {
        self.live_guards.fetch_sub(1, SeqCst);
    }

    pub(crate) fn live_guards(&self) -> u32 {
        self.live_guards.load(SeqCst)
    }

    pub(crate) fn lock_handoff(&self) -> MutexGuard<'_, Handoff> {
        self.handoff.lock()
    }

    pub(crate) fn sent_none(&self) -> bool {
        self.mark.sent_none()
    }

    pub(crate) fn back(&self, file: impl FnOnce() -> Option<(u64, u32)>) -> Option<(u64, u32)> {
        *self.back.get_or_init(file)
    }

    pub(crate) fn backed(&self) -> Option<u64> {
        let filed = self.back.get().copied().flatten();
        filed.map(|(id, _)| id)
    }

    /// `None` where a good end of the run that was put out trued the charge up first; else the
    /// tokens the ticket keeps as charged as cached.
    pub(crate) fn asks(&self) -> Option<u32> {
        let first = self
            .charge
            .compare_exchange(UNASKED, ASKED, AcqRel, Acquire);
        match first {
            Ok(_) | Err(ASKED) => Some(0),
            Err(TRUED) => None,
            Err(_) => Some(self.estimated.load(Relaxed)),
        }
    }

    pub(crate) fn trues(&self) -> bool {
        let first = self
            .charge
            .compare_exchange(UNASKED, TRUED, AcqRel, Acquire);
        first.map_or_else(|stood| stood == TRUED, |_| true)
    }

    /// The part is written ahead of the word: a filing that reads the word reads the part. `false`
    /// where the ticket was filed first.
    pub(crate) fn uncounted(&self, cached: u32) -> bool {
        self.estimated.store(cached, Relaxed);
        let first = self
            .charge
            .compare_exchange(UNASKED, UNCOUNTED, AcqRel, Acquire);
        first.map_or_else(|stood| stood != ASKED, |_| true)
    }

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

    fn packed(part: Part) -> u64 {
        (u64::from(part.tokens) << 32) | u64::from(part.uncached)
    }

    fn first_part(&self) -> Part {
        let word = self.parts.load(Relaxed);
        Part {
            tokens: (word >> 32) as u32,
            uncached: word as u32,
            output: 0,
        }
    }

    fn decode_frees(&self) -> ([i64; 3], Option<Arc<WorkerLoad>>) {
        let decode = self.decode.lock();
        let Some(tokens) = decode.tokens else {
            return ([0; 3], None);
        };
        (
            [1, tokens.into(), 0],
            decode.on.as_ref().and_then(Weak::upgrade),
        )
    }

    fn clear_holding(&self) {
        self.holding.store(0, Relaxed);
        if self.pools & DECODES != 0 {
            self.decode.lock().tokens = None;
        }
    }

    pub(crate) const fn band(&self) -> i32 {
        self.band
    }

    #[cfg(feature = "controller")]
    pub(crate) fn named_by(&self) -> Option<i32> {
        let by = self.named.as_ref()?.load(Relaxed);
        (by != UNNAMED).then_some(by)
    }

    pub(crate) fn stands(&self) -> bool {
        self.mark.stands()
    }

    pub(crate) fn set_decode(
        &self,
        admitted: Option<&Admitted>,
        room: &Arc<LoadLimits>,
        placed: &Target,
        tokens: u32,
    ) {
        if self.pools & DECODES != 0 {
            let on = admitted.and_then(|admitted| {
                let [_, on] = admitted.members_of(room, DECODES, placed);
                on
            });
            let tokens = Some(SendSize::stated(tokens).tokens());
            *self.decode.lock() = DecodeState { on, tokens };
        }
    }

    fn take(&self, to: u8) -> bool {
        self.mark.take(to)
    }

    pub(crate) fn poll_put_out(&self, cx: &mut Context<'_>) -> Poll<()> {
        self.mark.poll_put_out(cx)
    }

    fn wake(&self) {
        self.mark.wake();
    }
}

#[cfg(feature = "controller")]
#[derive(Debug)]
pub(crate) enum OfLease {
    Offered {
        room: Arc<LoadLimits>,
        part: Part,
        pools: u8,
        band: i32,
        ended: Option<Side>,
    },
    Listed {
        room: Arc<LoadLimits>,
        listed: Arc<Listed>,
    },
}

const PRUNE_KEEP: usize = 64;

/// `pruned` is always empty under the lock; only its capacity is lent to multi-entry prunes.
#[derive(Debug, Default)]
struct ShardListed {
    by_class: [Vec<Arc<Listed>>; CLASSES],
    pruned: Vec<Arc<Listed>>,
}

#[cold]
#[inline(never)]
fn drop_pruned(first: Arc<Listed>, rest: &mut Vec<Arc<Listed>>) {
    let mut panic = None;
    for entry in std::iter::once(first).chain(rest.drain(..)) {
        keep_first(&mut panic, || drop(entry));
    }
    if let Some(payload) = panic {
        std::panic::resume_unwind(payload);
    }
}

#[derive(Debug, Default)]
#[repr(align(64))]
struct Shard {
    live: [AtomicU32; CLASSES],
    listed: Mutex<ShardListed>,
}

#[derive(Default)]
struct Owns {
    guards: bool,
    booking: bool,
}
type Guard = (Option<Weak<dyn Worker>>, Option<Weak<WorkerRuntime>>);
type Decided = Option<(u64, u64, bool)>;
type ReadRt<'a> = &'a dyn Fn() -> Option<Option<Arc<WorkerRuntime>>>;
type Bound<'a> = (&'a Arc<dyn Worker>, ReadRt<'a>);
pub(crate) type ListedAs = (u64, Lease, Target, bool, Option<(Side, (u32, u32), u32)>);

fn same_worker(w: &Weak<dyn Worker>, obj: *const ()) -> bool {
    w.strong_count() != 0 && w.as_ptr().cast::<()>() == obj
}

fn owns_guards_on((owner, rt): &Guard, l: &WorkerLoad) -> bool {
    let sw = owner.as_ref().zip(l.live_worker.as_ref());
    let sr = rt.as_ref().zip(l.live_runtime.as_ref());
    sw.is_some_and(|(a, b)| b.strong_count() != 0 && same_worker(a, b.as_ptr().cast()))
        || sr.is_some_and(|(a, b)| a.strong_count() != 0 && Weak::ptr_eq(a, b))
}

fn resolve_guard(on: Option<&Weak<WorkerLoad>>, who: Option<Bound<'_>>) -> Option<(Guard, bool)> {
    let load = on.and_then(Weak::upgrade);
    let l = load.as_deref();
    let lw = l.and_then(|l| l.live_worker.as_ref());
    let same = |w: &Arc<dyn Worker>| lw.is_some_and(|a| same_worker(a, super::object(w)));
    let guard = match who {
        Some((w, rt)) if !same(w) => (Some(Arc::downgrade(w)), rt()?.map(|r| Arc::downgrade(&r))),
        _ => (lw.cloned(), l.and_then(|l| l.live_runtime.clone())),
    };
    let owns = l.is_some_and(|l| owns_guards_on(&guard, l));
    Some((guard, owns))
}

#[derive(Debug)]
pub(crate) struct List {
    ranges: [(i32, i32, QueuePreemptible); BandEntries::MOST],
    stated: usize,
    over: i32,
    listings: AtomicU64,
    owed: AtomicU32,
    shards: [Shard; SHARDS],
    live: Mutex<FxHashMap<(WorkerId, u16), Weak<WorkerLoad>>>,
    model: Box<str>,
}

impl List {
    /// Out of line and boxed: the list is large and its shards are aligned, and made in line it
    /// sizes the frame of the function that finds every request's load limits.
    #[cold]
    #[inline(never)]
    pub(super) fn of(entries: &BandEntries, model: &str) -> Option<Box<Self>> {
        let over = entries.right_over()?;
        let (ranges, stated) = entries.ranges();
        Some(Box::new(Self {
            ranges,
            stated,
            over,
            listings: AtomicU64::new(0),
            owed: AtomicU32::new(0),
            shards: Default::default(),
            live: Mutex::default(),
            model: model.into(),
        }))
    }

    pub(super) fn track(&self, key: (WorkerId, u16), load: &Arc<WorkerLoad>) {
        self.live.lock().insert(key, Arc::downgrade(load));
    }

    fn live_for(&self, at: (WorkerId, u16)) -> Option<Arc<WorkerLoad>> {
        let m = self.live.lock();
        let find = |k| m.get(&k)?.upgrade().filter(|l| l.live_for(at));
        find(at).or_else(|| find((at.0, 0)))
    }

    pub(crate) fn model(&self) -> &str {
        &self.model
    }

    fn entry_of(&self, band: i32) -> Option<(usize, QueuePreemptible)> {
        let stated = self.ranges.iter().take(self.stated);
        for (class, &(lowest, highest, reach)) in stated.enumerate() {
            if band < lowest {
                break;
            }
            if band <= highest {
                return Some((class, reach));
            }
        }
        None
    }

    fn under(&self, floor: i32) -> usize {
        let stated = self.ranges.iter().take(self.stated);
        stated
            .take_while(|&&(_, highest, _)| highest < floor)
            .count()
    }

    pub(crate) fn holds(&self, band: i32) -> bool {
        let reaches = |(_, reach)| reach != QueuePreemptible::Never;
        band < self.over && self.entry_of(band).is_some_and(reaches)
    }

    fn list_as(
        &self,
        (part, pools, band): (Part, u8, i32),
        [first, decode]: [Option<Weak<WorkerLoad>>; 2],
        (target, decided, guard, owns): ((WorkerId, u16), Decided, Guard, Owns),
        mark: Mark,
        carried: Option<Carried>,
        sent: impl FnOnce(&Listed),
    ) -> Option<Arc<Listed>> {
        if band >= self.over {
            return None;
        }
        let (class, reach) = self.entry_of(band)?;
        if reach == QueuePreemptible::Never {
            return None;
        }
        let turn = self.listings.fetch_add(1, Relaxed);
        let at = usize::try_from(turn % SHARDS as u64).unwrap_or(0);
        let shard = self.shards.get(at)?;
        let live = shard.live.get(class)?;
        let listed = Arc::new(Listed {
            mark,
            band,
            part,
            parts: AtomicU64::new(Listed::packed(part)),
            pools,
            holding: AtomicU8::new(pools & FIRST),
            sent: AtomicU8::new(pools & DECODES),
            live_guards: AtomicU32::new(0),
            target,
            decided,
            sent_at: AtomicU64::new(u64::MAX),
            guard,
            handoff: Mutex::new(Handoff::Pending),
            decode: Mutex::new(DecodeState {
                on: decode,
                tokens: (pools & DECODES != 0).then_some(part.tokens),
            }),
            on: Mutex::new(FirstState {
                on: first,
                owns_guards: owns.guards,
                relinks: false,
            }),
            class: u8::try_from(class).unwrap_or(0),
            shard: u8::try_from(at).unwrap_or(0),
            always: reach == QueuePreemptible::Always && carried.is_some(),
            owns_booking: owns.booking,
            turn,
            carried: carried.unwrap_or_default(),
            back: OnceLock::new(),
            charge: AtomicU8::new(UNASKED),
            estimated: AtomicU32::new(0),
            named: carried.is_none().then(|| AtomicI32::new(UNNAMED)),
        });
        // An arrival must see the first send's counts as soon as it can name the lease.
        sent(&listed);
        let (mut first, mut rest) = (None, Vec::new());
        let mut classes = shard.listed.lock();
        let ShardListed { by_class, pruned } = &mut *classes;
        let of_class = by_class.get_mut(class)?;
        let stand = usize::try_from(live.load(Relaxed)).unwrap_or(usize::MAX);
        if of_class.len() > stand.saturating_mul(2) {
            let mut dead = of_class.extract_if(.., |kept| !kept.stands());
            if let Some(one) = dead.next() {
                first = Some(one);
                if let Some(two) = dead.next() {
                    rest = mem::take(pruned);
                    rest.push(two);
                    rest.extend(dead);
                }
            }
        }
        // A pruned last `Arc` drops a host `Waker` that may re-enter this shard, so drop unlocked;
        // push and count the new listing only after, so a panicking drop strands nothing.
        if let Some(first) = first {
            drop(classes);
            drop_pruned(first, &mut rest);
            classes = shard.listed.lock();
            if rest.capacity() <= PRUNE_KEEP && classes.pruned.capacity() < rest.capacity() {
                mem::swap(&mut classes.pruned, &mut rest);
            }
        }
        classes.by_class.get_mut(class)?.push(Arc::clone(&listed));
        live.fetch_add(1, Relaxed);
        drop(classes);
        drop(rest);
        Some(listed)
    }

    fn left(&self, listed: &Listed) {
        let shard = self.shards.get(usize::from(listed.shard));
        let live = shard.and_then(|shard| shard.live.get(usize::from(listed.class)));
        if let Some(live) = live {
            live.fetch_sub(1, Relaxed);
        }
    }

    pub(crate) fn first_byte(&self, listed: &Listed) -> bool {
        if listed.always {
            return listed.take(SENT) || !listed.sent_none();
        }
        self.commit(listed)
    }

    /// Commit without exposing a `SENT` mark that an arrival could take.
    pub(crate) fn commit(&self, listed: &Listed) -> bool {
        if listed.take(COMMITTED) || (listed.always && listed.mark.turn(SENT, COMMITTED)) {
            self.left(listed);
            return true;
        }
        !listed.mark.was_put_out()
    }

    /// Whether the request was put out and its room is to hand on now; a second call reads `false`,
    /// so one request put out hands one room on.
    pub(crate) fn ended(&self, listed: &Listed) -> bool {
        let ended = listed.mark.end();
        listed.clear_holding();
        if ended {
            self.left(listed);
            return false;
        }
        listed.mark.hands()
    }

    /// Whether the request stands put out with its placement still to end; the engine then keeps
    /// its listing for that end, which hands its room on.
    pub(crate) fn let_go(&self, listed: &Listed) -> bool {
        if listed.mark.end() {
            listed.clear_holding();
            self.left(listed);
            return false;
        }
        listed.mark.unhanded()
    }

    fn any_under(&self, floor: i32) -> bool {
        let classes = self.under(floor);
        let counts = |shard: &Shard| {
            shard
                .live
                .iter()
                .take(classes)
                .any(|live| live.load(Relaxed) != 0)
        };
        self.shards.iter().any(counts)
    }

    #[cfg(test)]
    pub(crate) fn put_out(
        &self,
        floor: i32,
        by: i32,
        serves: impl Fn(&Listed) -> bool,
    ) -> Option<Arc<Listed>> {
        self.put_out_held(floor, by, serves, |_| true)
    }

    /// The walk holds no lock where it ends, so two arrivals may choose one request; a
    /// controller-listed lease takes `by` from [`UNNAMED`] before its mark, and only that arrival
    /// tries the mark.
    pub(crate) fn put_out_held(
        &self,
        floor: i32,
        by: i32,
        serves: impl Fn(&Listed) -> bool,
        holds: impl FnOnce(&Listed) -> bool,
    ) -> Option<Arc<Listed>> {
        struct Guarded(Option<(Arc<Listed>, u8)>);
        impl Drop for Guarded {
            fn drop(&mut self) {
                if let Some(held) = self.0.take() {
                    if std::thread::panicking() {
                        contained(|| drop(held));
                    }
                }
            }
        }
        if !self.any_under(floor) {
            return None;
        }
        let mut reach = REACH;
        let mut best = Guarded(None);
        for class in 0..self.under(floor) {
            let stands = |shard: &&Shard| {
                let live = shard.live.get(class);
                live.is_some_and(|live| live.load(Relaxed) != 0)
            };
            let holding = self.shards.iter().filter(stands).count();
            if holding == 0 {
                continue;
            }
            let share = (reach / holding).max(2);
            for shard in self.shards.iter().filter(stands) {
                let mut replaced = Guarded(None);
                let classes = shard.listed.lock();
                let Some(of_class) = classes.by_class.get(class) else {
                    continue;
                };
                for listed in of_class.iter().rev().take(share.min(reach)) {
                    reach -= 1;
                    let word = listed.mark.word.load(Relaxed);
                    if word > SENT || !serves(listed) {
                        continue;
                    }
                    let key =
                        |listed: &Listed, word: u8| (word, listed.class, Reverse(listed.turn));
                    let better =
                        |(best, read): &(Arc<Listed>, u8)| key(listed, word) < key(best, *read);
                    if best.0.as_ref().is_none_or(better) {
                        // Only a shard's first swap can hand back an earlier shard's entry (maybe
                        // its last `Arc`); later swaps hand back clones `of_class` still holds.
                        let prev = best.0.replace((Arc::clone(listed), word));
                        if replaced.0.is_none() {
                            replaced.0 = prev;
                        }
                    }
                }
                drop(classes);
                if let Some(prev) = replaced.0.take() {
                    let mut panic = None;
                    keep_first(&mut panic, || drop(prev));
                    if let Some(payload) = panic {
                        if let Some(held) = best.0.take() {
                            contained(|| drop(held));
                        }
                        std::panic::resume_unwind(payload);
                    }
                }
                if reach == 0 {
                    break;
                }
            }
            if best.0.as_ref().is_some_and(|(_, word)| *word == TAKEN) || reach == 0 {
                break;
            }
        }
        let (out, word) = best.0.as_ref()?;
        if !holds(out) {
            return None;
        }
        let names = out.named.as_ref().is_none_or(|named| {
            let took = named.compare_exchange(UNNAMED, by, Relaxed, Relaxed);
            took.is_ok()
        });
        let to = if *word == TAKEN { PUT_OUT } else { CUT };
        if !names || !out.mark.turn(*word, to) {
            return None;
        }
        let (out, _) = best.0.take()?;
        self.left(&out);
        out.wake();
        Some(out)
    }

    pub(crate) fn owe(&self) {
        self.owed.fetch_add(1, Relaxed);
    }

    pub(crate) fn take_owed(&self) -> bool {
        let less = |owed: u32| owed.checked_sub(1);
        self.owed.try_update(Relaxed, Relaxed, less).is_ok()
    }

    fn forgive(&self) {
        if self.owed.load(Relaxed) != 0 {
            self.owed.store(0, Relaxed);
        }
    }

    pub(super) fn sweep(&self, out: &mut Vec<Arc<Listed>>) {
        for shard in &self.shards {
            let mut classes = shard.listed.lock();
            for of_class in classes.by_class.iter_mut().filter(|c| !c.is_empty()) {
                out.extend(of_class.extract_if(.., |kept| !kept.stands()));
                if of_class.is_empty() {
                    *of_class = Vec::new();
                }
            }
            let empty = classes.by_class.iter().all(Vec::is_empty);
            let pruned = empty.then(|| mem::take(&mut classes.pruned));
            drop(classes);
            drop(pruned);
        }
        let mut live = self.live.lock();
        live.retain(|&k, w| w.upgrade().is_some_and(|l| l.live_for(k)));
        live.shrink_to_fit();
    }

    pub(super) fn is_quiescent(&self) -> bool {
        self.owed.load(SeqCst) == 0
            && self
                .shards
                .iter()
                .all(|shard| shard.live.iter().all(|live| live.load(SeqCst) == 0))
    }

    #[cfg(test)]
    pub(crate) fn held(&self) -> (usize, usize) {
        let mut held = (0, 0);
        for shard in &self.shards {
            let classes = shard.listed.lock();
            for of_class in &classes.by_class {
                held.0 += of_class.len();
                held.1 += of_class.iter().filter(|kept| kept.stands()).count();
            }
        }
        held
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PutOut {
    Evicted(i32),
    None,
    Deferred,
    /// Only upkeep may walk the open pool to check a sized arrival.
    OffPath,
}

/// Keep the report separate so a large send cannot round away a small excess.
#[derive(Debug, Default)]
pub(super) struct Restated(Mutex<(f64, [i128; 3])>);

impl Restated {
    pub(super) fn state(&self, reported: f64, sends: [i128; 3]) {
        *self.0.lock() = (reported, sends);
    }

    /// Credit is capped at `reported` so cleared sends cannot fabricate credit against remaining
    /// `candidate.in_flight` load.
    fn without(&self, off: [i64; 3], weighed: impl Fn([f64; 4]) -> f64) -> ((f64, f64), f64) {
        let (reported, sends) = *self.0.lock();
        let left = [0, 1, 2].map(|i| sends[i] - i128::from(off[i]));
        let sends = weighed([
            left[0].max(0) as f64,
            left[1].max(0) as f64,
            left[2].max(0) as f64,
            0.0,
        ]);
        let credit = weighed([
            (-left[0]).max(0) as f64,
            (-left[1]).max(0) as f64,
            (-left[2]).max(0) as f64,
            0.0,
        ])
        .min(reported);
        ((reported + sends, sends), credit)
    }
}

impl LoadLimits {
    fn reopens(
        &self,
        load: &WorkerLoad,
        level: usize,
        listed: &Listed,
        (off, owns): ((i64, i64, i64), Owns),
        (pool, asked, lacks): (usize, Option<Part>, bool),
    ) -> bool {
        let turn = load.restating.load(SeqCst);
        #[cfg(test)]
        super::tests::look::run_the_reopen_step();
        let over = load.over.load(SeqCst);
        let word = if asked.is_some() {
            self.usable_word(over)
        } else {
            over & self.queue_rules
        };
        if word & super::UNCOUNTED != 0 || lacks && has_room(word, level) || turn & 1 != 0 {
            return false;
        }
        // Read `sent_on` and `live_guards` after `turn` so a guard release that
        // already lowered `worker.load()` before this restate is reflected here.
        let dispatched = listed.sent_on(pool);
        let has_part = owns.booking || dispatched;
        let off = if has_part { off } else { (0, 0, 0) };
        let live_guards = if pool == 0 {
            i64::from(listed.live_guards())
        } else {
            0
        };
        let off_if = if pool != 0 || !owns.guards {
            0
        } else if dispatched || live_guards > 0 {
            live_guards
        } else {
            // An unsent placement with no guard yet frees its unsent booking unit.
            off.0
        };
        let entries = &self.hold.entries;
        let on = load.on.read();
        let sent = load.sent.read();
        let own = if owns.booking { on } else { sent };
        let unsent = [on.0 - sent.0, on.1 - sent.1, on.2 - sent.2].map(|x| x.max(0) as f64);
        let taken = (off.0.min(own.0), off.1.min(own.1), off.2.min(own.2));
        let stays = (on.0 - taken.0, on.1 - taken.1, on.2 - taken.2);
        let rest = (off.0 - taken.0, off.1 - taken.1, off.2 - taken.2);
        let on_if = if pool == 0 && load.live_worker.is_some() {
            let live = load.in_flight();
            if live == i64::MAX {
                let _ = self.closed_by_panic(load, pool);
                return false;
            }
            live
        } else {
            0
        };
        let stays_if = (on_if - off_if).max(0);
        let rules = self.readings(load);
        let frees = rules.enumerate().all(|(at, (rule, stated))| {
            let over = word & over_bit(at, level) != 0;
            let sized = asked.filter(|_| rule.pool == pool);
            if !rule.reads_sends() {
                let off = self.counts_nothing(rule);
                return sized.is_none_or(|p| {
                    !over && (off || rule.room_for(level, stated, (p.tokens, p.output)))
                });
            }
            if !over && sized.is_none() {
                return true;
            }
            let (whole, cap) = stated.read();
            let marks = rule.marks(entries, level, cap);
            let end = rule.end_eligibility(listed, dispatched, pool);
            let (counts_free, rep_free) = (end.live, end.report);
            let frees_in_flight = rule.terms.in_flight != 0.0 && off_if > 0;
            // Under a finite `sent_ttl_ms`, an unsent booking has no issued TTL credit yet:
            // cancelling it removes the entire booking from `load.on`.
            let booking_free =
                (counts_free && has_part) || (frees_in_flight && !dispatched && owns.booking);
            let drop = [
                if counts_free { rest.0 } else { 0 },
                if counts_free { rest.1 } else { 0 },
                if counts_free { rest.2 } else { 0 },
            ];
            let off_f = [off.0 as f64, off.1 as f64, off.2 as f64];
            let (mut held, mut credit) = match &stated.before_end {
                Some(before) if drop != [0, 0, 0] => {
                    before.without(drop, |n| rule.weighed_units(n))
                }
                _ if rep_free && !counts_free => {
                    let c = rule.weighed_units([off_f[0], off_f[1], off_f[2], 0.0]);
                    (whole, c.min(stated.reported()))
                }
                _ => (whole, 0.0),
            };
            // Under a finite `sent_ttl_ms` after dispatch, TTL-backed dispatch
            // credits stay until expiry while `candidate.in_flight` drops with the guards.
            let mut added = if booking_free {
                rule.weighed_units([
                    stays.0 as f64,
                    stays.1 as f64,
                    stays.2 as f64,
                    if frees_in_flight {
                        stays_if as f64
                    } else {
                        on_if as f64
                    },
                ])
            } else if frees_in_flight {
                rule.weighed_units([on.0 as f64, on.1 as f64, on.2 as f64, stays_if as f64])
            } else {
                rule.weighed_units([on.0 as f64, on.1 as f64, on.2 as f64, on_if as f64])
            };
            if let Some(live) = (counts_free || rep_free)
                .then(|| rule.live_units(load, turn, whole.1))
                .flatten()
            {
                let rep = stated.reported();
                let pos = |x: f64| x.max(0.0);
                let if_f = if frees_in_flight { stays_if } else { on_if } as f64;
                let k = if owns.booking { [0.0; 3] } else { unsent };
                let (a, c) = if counts_free {
                    let s = [0, 1, 2].map(|i| pos(live[i] - k[i]) - off_f[i]);
                    ([0, 1, 2].map(|i| pos(s[i]) + k[i]), s.map(|x| pos(-x)))
                } else {
                    (live, off_f)
                };
                credit = rule.weighed_units([c[0], c[1], c[2], 0.0]).min(rep);
                added = rule.weighed_units([a[0], a[1], a[2], if_f]);
                held = (rep, 0.0);
            }
            let ends_free = booking_free || credit > 0.0 || frees_in_flight;
            let back_credit = credit * self.report_weight(held, added);
            let back = self.is_back(marks, held, added, back_credit);
            let takes = sized.is_none_or(|part| {
                let req = rule.request_terms.load_of(part.tokens, part.output);
                if req > 0.0 && !self.counts_nothing(rule) {
                    let (load, bound, _) = self.own_sides(marks.0, held, added);
                    let scaled = load + req * self.report_weight(held, added);
                    if super::reaches(scaled, bound, back_credit) {
                        return false;
                    }
                }
                let part = rule.added(self.counted(pool, part));
                if fits(part, cap, 0.0) {
                    fits(held.0 + added + part, marks.0, credit)
                } else {
                    self.is_back(marks, held, added, back_credit)
                }
            });
            (!over || ends_free && back) && takes
        });
        // Reject the snapshot if a restate ran or the listing's guard/dispatch
        // state moved between the reads.
        let unchanged = load.restating.load(SeqCst) == turn
            && (pool != 0
                || (listed.sent_on(pool) == dispatched
                    && i64::from(listed.live_guards()) == live_guards));
        frees && unchanged
    }

    pub(crate) fn reads_in_flight(&self) -> bool {
        self.rules.iter().any(|rule| rule.terms.in_flight != 0.0)
    }

    pub(crate) fn put_out_list(&self) -> Option<&List> {
        self.outs.as_deref()
    }

    pub(crate) fn listing(&self) -> Option<Arc<Self>> {
        self.listing.upgrade()
    }

    fn first_for(&self, l: &Listed, slot: &mut FirstState) -> (Option<Arc<WorkerLoad>>, Owns) {
        let cur = slot.on.as_ref().and_then(Weak::upgrade);
        let live = cur.as_ref().is_some_and(|w| w.live_for(l.target));
        let (on, guards, booking) = if live || (!slot.relinks && l.live_guards() == 0) {
            (cur, slot.owns_guards, !slot.relinks && l.owns_booking)
        } else if let Some(found) = self.outs.as_deref().and_then(|o| o.live_for(l.target)) {
            let guards = owns_guards_on(&l.guard, &found);
            if slot.relinks {
                (slot.on, slot.owns_guards) = (Some(Arc::downgrade(&found)), guards);
            }
            ((slot.relinks || guards).then_some(found), guards, false)
        } else {
            (None, false, false)
        };
        (on, Owns { guards, booking })
    }

    /// A missing credit means that side sent nothing.
    pub(crate) fn sent_listed(&self, listed: &Listed, side: Side, held: Option<(u32, u32)>) {
        let pool = listed.pool_sent_by(side);
        if pool == 0 {
            return;
        }
        if pool == DECODES {
            listed.decode.lock().tokens = held.map(|(tokens, _)| SendSize::stated(tokens).tokens());
            return;
        }
        let Some((tokens, held)) = held else {
            listed.holding.fetch_and(!pool, AcqRel);
            return;
        };
        let uncached = if self.sized() {
            self.left(tokens, held)
        } else {
            0
        };
        let part = Listed::packed(Part {
            tokens,
            uncached,
            output: 0,
        });
        let mut slot = listed.on.lock();
        slot.relinks = true;
        let _ = self.first_for(listed, &mut slot);
        listed.parts.store(part, Relaxed);
        listed.sent.fetch_or(pool, AcqRel);
        listed.holding.fetch_or(pool, AcqRel);
    }

    fn frees_on(&self, listed: &Listed, pool: usize) -> ([i64; 3], Option<Arc<WorkerLoad>>, Owns) {
        if pool != 0 {
            let (frees, on) = listed.decode_frees();
            let owns = Owns {
                guards: false,
                booking: true,
            };
            return (frees, on, owns);
        }
        if listed.holding.load(Acquire) & FIRST == 0 {
            return ([0; 3], None, Owns::default());
        }
        let (on, owns) = self.first_for(listed, &mut listed.on.lock());
        let part = listed.first_part();
        let frees = if self.sized() {
            let whole = Left(part).whole();
            [1, whole.tokens.into(), whole.uncached.into()]
        } else {
            [1, part.tokens.into(), 0]
        };
        (frees, on, owns)
    }

    #[cfg(test)]
    pub(crate) fn frees(&self, listed: &Listed, pool: usize) -> [i64; 3] {
        self.frees_on(listed, pool).0
    }

    fn gives(
        &self,
        listed: &Listed,
        (lacking, untaken): (u8, u8),
        level: usize,
        arrival: Option<(Part, u8)>,
    ) -> bool {
        (0..2).all(|pool| {
            let lacks = lacking & (1 << pool) != 0;
            if !lacks && untaken & (1 << pool) == 0 {
                return true;
            }
            let ([requests, tokens, left], on, fl) = self.frees_on(listed, pool);
            let books = |&(_, pools): &(Part, u8)| pools & (1 << pool) != 0;
            let asked = (pool, arrival.filter(books).map(|(part, _)| part), lacks);
            let off = (requests, tokens, left);
            requests != 0 && on.is_some_and(|on| self.reopens(&on, level, listed, (off, fl), asked))
        })
    }

    pub(crate) fn sought(&self, band: i32) -> (bool, bool) {
        let Some(list) = self.outs.as_deref() else {
            return (false, false);
        };
        let floor = self.hold.entries.right_of(band);
        let looks = floor.is_some_and(|floor| list.any_under(floor));
        (list.holds(band), looks)
    }

    /// [`PutOut::Deferred`] means an unobservable `candidate.in_flight` unbook hold or stale refresh is
    /// active: defer eviction until the post-unbook refresh completes. A starved ticket (`aged`)
    /// books at the whole ceiling, so it looks there too.
    pub(crate) fn put_out_checked(
        &self,
        (band, aged): (i32, bool),
        arrival: Option<(Part, u8)>,
        scan_open: bool,
    ) -> PutOut {
        let Some(list) = self.outs.as_deref() else {
            return PutOut::None;
        };
        let Some(floor) = self.hold.entries.right_of(band) else {
            return PutOut::None;
        };
        if self.waiting_for_count() || !list.any_under(floor) {
            return PutOut::None;
        }
        let own = (!aged).then_some(band);
        let level = own.map_or(0, |band| self.hold.entries.level_of(band));
        let (lacking, saw_unbooking) = self.lacking_checked(level);
        if saw_unbooking {
            return PutOut::Deferred;
        }
        if lacking == 0 || lacking & !(FIRST | DECODES) != 0 {
            return PutOut::None;
        }
        let open_pools = |pools: u8| pools & self.enforced_queue_pools() & !lacking;
        if !scan_open && arrival.is_some_and(|(_, pools)| open_pools(pools) != 0) {
            return PutOut::OffPath;
        }
        let mut p = DeferredPayloads::default();
        let _defer = self.reads_in_flight().then(|| LoadDefer::enter(&mut p));
        // Read anew at each look: a dispatch between the two can take the room it saw.
        let untaken = || {
            arrival.map_or(0, |(part, pools)| {
                let open = open_pools(pools);
                let pools = (0..self.pools.len()).filter(|&pool| open & (1 << pool) != 0);
                let untaken = pools.filter(|&pool| !self.taken_on(pool, (level, part), false));
                untaken.fold(0, |untaken, pool| untaken | 1 << pool)
            })
        };
        let first = untaken();
        let serves = |listed: &Listed| self.gives(listed, (lacking, first), level, arrival);
        let deferred = Cell::new(false);
        let holds = |listed: &Listed| {
            #[cfg(test)]
            super::tests::look::run_the_look_step();
            if self.waiting_for_count() {
                return false;
            }
            let (now_lacking, now_unbooking) = self.lacking_checked(level);
            if now_unbooking {
                deferred.set(true);
                return false;
            }
            if now_lacking != lacking {
                return false;
            }
            // Turns before members, as in `fits`, and again after: a scan panic may close one.
            let now_untaken = untaken();
            let (after, unbook) = self.lacking_checked(level);
            unbook.then(|| deferred.set(true));
            !unbook
                && after == lacking
                && self.gives(listed, (lacking, now_untaken), level, arrival)
        };
        let Some(out) = list.put_out_held(floor, band, serves, holds) else {
            return if deferred.get() {
                PutOut::Deferred
            } else {
                PutOut::None
            };
        };
        if out.named.is_none() {
            self.counts.put_out(out.band, band);
        }
        PutOut::Evicted(out.band)
    }

    #[cfg(test)]
    pub(crate) fn put_out(&self, band: i32, arrival: Option<(Part, u8)>) -> Option<i32> {
        match self.put_out_checked((band, false), arrival, true) {
            PutOut::Evicted(band) => Some(band),
            PutOut::None | PutOut::Deferred | PutOut::OffPath => None,
        }
    }

    #[cfg(feature = "controller")]
    pub(crate) fn count_put_out(&self, band: i32, by: i32) {
        self.counts.put_out(band, by);
    }

    pub(super) fn sweep_put_out(&self, out: &mut Vec<Arc<Listed>>, forgive: bool) {
        if let Some(list) = self.outs.as_deref() {
            list.sweep(out);
            if forgive && self.latch.load(Relaxed) & WAITS == 0 {
                list.forgive();
            }
        }
    }
}

impl Admitted {
    pub(crate) fn list_placed_with(
        &self,
        room: &Arc<LoadLimits>,
        (part, pools, band): (Part, u8, i32),
        placed: &Target,
        from: Option<(&ListedAs, Bound<'_>)>,
        carried: Carried,
    ) -> Option<Arc<Listed>> {
        let list = room.put_out_list()?;
        let on = from.and_then(|(a, _)| self.booked_on(a.0, &a.1));
        let mut on = on.unwrap_or_default();
        let booking = from.is_none() || on[0].is_some();
        if (pools & FIRST != 0 && on[0].is_none()) || (pools & DECODES != 0 && on[1].is_none()) {
            let [f, d] = self.members_of(room, pools, placed);
            on = [on[0].take().or(f), on[1].take().or(d)];
        }
        let rf = room.reads_in_flight();
        let w = from.filter(|_| rf).map(|(_, b)| b);
        let (g, guards) = resolve_guard(on[0].as_ref().filter(|_| rf), w)?;
        let d = from.map(|(a, _)| (a.1.generation, a.1.issued_micros, a.3));
        let meta = ((placed.id, placed.dp_rank), d, g, Owns { guards, booking });
        let init = |listed: &Listed| {
            if let Some((side, held, since)) = from.and_then(|(a, _)| a.4) {
                listed.note_sent(side, true, since);
                room.sent_listed(listed, side, Some(held));
            }
        };
        let p = (part, pools, band);
        list.list_as(p, on, meta, Mark::new(), Some(carried), init)
    }

    #[cfg(feature = "controller")]
    pub(crate) fn list_named(
        &self,
        room: &Arc<LoadLimits>,
        (part, pools, band): (Part, u8, i32),
        (placed, decided): (&Target, Decided),
        waker: Waker,
        sent: impl FnOnce(&Listed),
    ) -> Option<Arc<Listed>> {
        let list = room.put_out_list()?;
        let on = self.members_of(room, pools, placed);
        let f = on[0].as_ref().filter(|_| room.reads_in_flight());
        let (g, guards) = resolve_guard(f, None)?;
        let owns = Owns {
            guards,
            booking: true,
        };
        let (p, meta) = (
            (part, pools, band),
            ((placed.id, placed.dp_rank), decided, g, owns),
        );
        list.list_as(p, on, meta, Mark::waking(waker), None, sent)
    }
}

impl LoadLimitRule {
    pub(super) fn reads_dispatch_credits(&self) -> bool {
        self.terms.sent_requests != 0.0 || self.terms.sent_tokens != 0.0 || self.uncached != 0.0
    }

    pub(super) fn counts_take_ends(&self) -> bool {
        let counts = [&self.sent, &self.untold, &self.left];
        counts.into_iter().flatten().all(|count| count.takes_ends())
    }

    fn end_eligibility(&self, listed: &Listed, dispatched: bool, pool: usize) -> EndCredit {
        if !self.reads_dispatch_credits() {
            return EndCredit::default();
        }
        let (mut live, mut report) = (true, true);
        if let Some((g, at, u)) = listed.decided.filter(|_| dispatched && pool == 0) {
            let sent = listed.sent_at.load(Acquire);
            let all = [&self.untold, &self.sent, &self.left];
            let pair = if u { &all[..1] } else { &all[1..] };
            for c in pair.iter().copied().flatten() {
                let e = c.end_eligibility(listed.target, (g, at, sent));
                (live, report) = (live && e.live, report && e.report);
            }
        } else {
            live = self.counts_take_ends();
            report = live && dispatched;
        }
        EndCredit { live, report }
    }
}

#[cfg(test)]
#[path = "../../../../tests/unit/engine/framework/admission/put_out/tests.rs"]
mod tests;
