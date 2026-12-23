//! The placed requests that an arrival may put out, kept by one admission's load limits for one
//! model, under queues whose scheduler states `can_preempt`.

use std::{
    cell::Cell,
    cmp::Reverse,
    ptr,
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
use smg_worker::{identity::basic::Worker, runtime::WorkerRuntime};

use super::{
    booked::{Booked, Left, DECODES, FIRST},
    fits, has_room, over_bit, Admitted, BandEntries, LoadLimitRule, LoadLimits, Part, Since,
    WorkerLoad, WAITS,
};
use crate::{
    document::spec::QueuePreemptible,
    engine::decision::Target,
    tracking::{lease::Side, rank_credit::SendSize},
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

/// [`TAKEN`] and [`SENT`] must stay the two lowest words: one compare reads either
/// ([`Mark::stands`]), and a request that sent nothing sorts ahead of one that sent a byte.
#[derive(Debug)]
pub(crate) struct Mark {
    word: AtomicU8,
    waker: Mutex<Option<Waker>>,
}

impl Mark {
    pub(crate) fn new() -> Self {
        Self {
            word: AtomicU8::new(TAKEN),
            waker: Mutex::new(None),
        }
    }

    #[cfg(feature = "controller")]
    fn waking(waker: Waker) -> Self {
        Self {
            word: AtomicU8::new(TAKEN),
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
    /// is seen there, and one after it finds the waker.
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
    pub(crate) under: Option<u64>,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) enum Handoff {
    #[default]
    Pending,
    Owed,
    Done,
}

#[derive(Clone, Debug)]
pub(crate) struct GuardOwner {
    worker: Weak<dyn Worker>,
    runtime: Option<Weak<WorkerRuntime>>,
}

impl GuardOwner {
    pub(crate) fn of(worker: &Arc<dyn Worker>) -> Self {
        Self {
            worker: Arc::downgrade(worker),
            runtime: worker.runtime_state().map(|rt| Arc::downgrade(&rt)),
        }
    }

    fn same_worker(&self, other: &Self) -> bool {
        ptr::addr_eq(Weak::as_ptr(&self.worker), Weak::as_ptr(&other.worker))
    }

    fn matches_load(&self, load: &WorkerLoad) -> bool {
        let same_worker = load
            .live_worker
            .as_ref()
            .is_some_and(|live| ptr::addr_eq(Weak::as_ptr(live), Weak::as_ptr(&self.worker)));
        let same_runtime = self
            .runtime
            .as_ref()
            .zip(load.live_runtime.as_ref())
            .is_some_and(|(owner, live)| ptr::addr_eq(Weak::as_ptr(live), Weak::as_ptr(owner)));
        same_worker || same_runtime
    }

    fn matches_since(&self, since: &Since) -> bool {
        since.load.live_worker.is_none() || self.matches_load(&since.load)
    }
}

#[derive(Debug, Default)]
struct GuardCounts {
    inline: [Option<(GuardOwner, u32)>; 2],
    extra: Vec<(GuardOwner, u32)>,
}

impl GuardCounts {
    fn add(&mut self, owner: GuardOwner) {
        for (existing, count) in self.inline.iter_mut().flatten().chain(&mut self.extra) {
            if existing.same_worker(&owner) {
                *count += 1;
                return;
            }
        }
        if let Some(slot) = self.inline.iter_mut().find(|slot| slot.is_none()) {
            *slot = Some((owner, 1));
        } else {
            self.extra.push((owner, 1));
        }
    }

    fn remove(&mut self, owner: &GuardOwner) {
        for slot in &mut self.inline {
            if let Some((existing, count)) = slot {
                if existing.same_worker(owner) {
                    *count -= 1;
                    if *count == 0 {
                        *slot = None;
                    }
                    return;
                }
            }
        }
        if let Some(pos) = self.extra.iter().position(|(o, _)| o.same_worker(owner)) {
            self.extra[pos].1 -= 1;
            if self.extra[pos].1 == 0 {
                self.extra.swap_remove(pos);
            }
        }
    }

    fn count_for(&self, load: &WorkerLoad) -> u32 {
        self.inline
            .iter()
            .flatten()
            .chain(&self.extra)
            .filter(|(owner, _)| owner.matches_load(load))
            .map(|(_, count)| *count)
            .sum()
    }

    fn has_match(&self, load: &WorkerLoad) -> bool {
        self.inline
            .iter()
            .flatten()
            .chain(&self.extra)
            .any(|(owner, count)| *count > 0 && owner.matches_load(load))
    }
}

#[derive(Debug, Default)]
struct FirstGuards {
    pin: Option<Arc<Since>>,
    guards: GuardCounts,
}

#[derive(Debug)]
struct DecodeState {
    on: Option<Weak<Since>>,
    reserved: Option<Weak<Since>>,
    owner: Option<GuardOwner>,
    pin: Option<Arc<Since>>,
    guards: GuardCounts,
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
    in_flight_sent: AtomicU8,
    live_guards: [AtomicU32; 2],
    #[cfg(test)]
    peak_live_guards: [AtomicU32; 2],
    handoff: Mutex<Handoff>,
    /// Pool 0 membership; `Weak` avoids keeping a departed worker alive once its guards drop.
    on: Option<Weak<Since>>,
    /// Strong hold and per-worker guard counts on pool 0 while matching `GuardHold`s are live.
    first: Mutex<FirstGuards>,
    /// Active decode membership, placed worker owner, live-guard pin, and token credit under one lock.
    decode: Mutex<DecodeState>,
    class: u8,
    shard: u8,
    always: bool,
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
            self.in_flight_sent.fetch_or(pool, AcqRel);
        }
    }

    fn sent_on(&self, pool: usize) -> bool {
        self.sent.load(Acquire) & (1 << pool) != 0
    }

    fn in_flight_sent_on(&self, pool: usize) -> bool {
        self.in_flight_sent.load(Acquire) & (1 << pool) != 0
    }

    pub(crate) fn guard_added(&self, pool: usize, owner: GuardOwner) {
        match pool {
            0 => {
                let mut first = self.first.lock();
                first.guards.add(owner);
                let prev = self.live_guards[0].fetch_add(1, SeqCst);
                #[cfg(test)]
                self.peak_live_guards[0].fetch_max(prev + 1, SeqCst);
                let _ = prev;
                if first.pin.is_none() {
                    first.pin = self
                        .on
                        .as_ref()
                        .and_then(Weak::upgrade)
                        .filter(|since| first.guards.has_match(&since.load));
                }
            }
            1 => {
                let mut decode = self.decode.lock();
                decode.guards.add(owner);
                let prev = self.live_guards[1].fetch_add(1, SeqCst);
                #[cfg(test)]
                self.peak_live_guards[1].fetch_max(prev + 1, SeqCst);
                let _ = prev;
                if decode.pin.is_none() {
                    decode.pin = decode
                        .on
                        .as_ref()
                        .and_then(Weak::upgrade)
                        .filter(|since| decode.guards.has_match(&since.load));
                }
            }
            _ => {}
        }
    }

    pub(crate) fn guard_removed(&self, pool: usize, owner: &GuardOwner) {
        let released = match pool {
            0 => {
                let mut first = self.first.lock();
                first.guards.remove(owner);
                self.live_guards[0].fetch_sub(1, SeqCst);
                if first
                    .pin
                    .as_ref()
                    .is_some_and(|since| !first.guards.has_match(&since.load))
                {
                    first.pin.take()
                } else {
                    None
                }
            }
            1 => {
                let mut decode = self.decode.lock();
                decode.guards.remove(owner);
                self.live_guards[1].fetch_sub(1, SeqCst);
                if decode
                    .pin
                    .as_ref()
                    .is_some_and(|since| !decode.guards.has_match(&since.load))
                {
                    decode.pin.take()
                } else {
                    None
                }
            }
            _ => None,
        };
        drop(released);
    }

    fn live_guards_for(&self, pool: usize, load: &WorkerLoad) -> u32 {
        if self.live_guards_on(pool) == 0 {
            return 0;
        }
        match pool {
            0 => self.first.lock().guards.count_for(load),
            1 => self.decode.lock().guards.count_for(load),
            _ => 0,
        }
    }

    pub(crate) fn live_guards_on(&self, pool: usize) -> u32 {
        self.live_guards.get(pool).map_or(0, |g| g.load(SeqCst))
    }

    #[cfg(test)]
    pub(crate) fn peak_live_guards_on(&self, pool: usize) -> u32 {
        self.peak_live_guards
            .get(pool)
            .map_or(0, |g| g.load(SeqCst))
    }

    pub(crate) fn total_live_guards(&self) -> u32 {
        self.live_guards[0].load(SeqCst) + self.live_guards[1].load(SeqCst)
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

    fn decode_frees(&self) -> ([i64; 3], Option<Arc<WorkerLoad>>, Option<Arc<WorkerLoad>>) {
        let decode = self.decode.lock();
        let Some(tokens) = decode.tokens else {
            return ([0; 3], None, None);
        };
        let on = decode
            .on
            .as_ref()
            .and_then(Weak::upgrade)
            .map(|since| Arc::clone(&since.load));
        let reserved = (!self.in_flight_sent_on(1))
            .then(|| {
                decode
                    .reserved
                    .as_ref()
                    .and_then(Weak::upgrade)
                    .map(|since| Arc::clone(&since.load))
            })
            .flatten();
        ([1, tokens.into(), 0], on, reserved)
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

    pub(crate) fn clear_decode_reserved(&self) {
        if self.pools & DECODES != 0 {
            self.decode.lock().reserved = None;
        }
    }

    pub(crate) fn set_decode_issued(
        &self,
        admitted: Option<&Admitted>,
        room: &Arc<LoadLimits>,
        (reserved_target, guard_target): (&Target, &Target),
        (tokens, owner, booked_key): (Option<u32>, Option<GuardOwner>, Option<super::booked::Key>),
    ) {
        if self.pools & DECODES == 0 {
            return;
        }
        let booked_member = admitted
            .zip(booked_key)
            .and_then(|(admitted, key)| admitted.booked_decode_member(key))
            .map(|since| Arc::downgrade(&since));
        let reserved_candidate = if tokens.is_some() {
            booked_member.or_else(|| {
                admitted.and_then(|admitted| {
                    let [_, on] = admitted.members_of(room, DECODES, reserved_target);
                    on
                })
            })
        } else {
            booked_member
        };
        let guard_candidate = admitted.and_then(|admitted| {
            let [_, on] = admitted.members_of(room, DECODES, guard_target);
            on
        });
        let stated_tokens = tokens.map(|tokens| SendSize::stated(tokens).tokens());
        let old_pin = {
            let mut decode = self.decode.lock();
            let prev_on = decode.on.clone();
            let prev_reserved = decode.reserved.clone();
            if let Some(owner) = owner {
                decode.owner = Some(owner);
            }
            let (on, reserved) = if let Some(owner) = decode.owner.as_ref() {
                let matches_owner = |since: &Since| owner.matches_since(since);
                let on = guard_candidate
                    .filter(|cand| cand.upgrade().is_some_and(|since| matches_owner(&since)))
                    .or_else(|| {
                        admitted?;
                        let pair = guard_target.pair?;
                        prev_on
                            .as_ref()
                            .filter(|prev| {
                                prev.upgrade().is_some_and(|since| {
                                    let (id, first, ranks) = since.worker;
                                    id == pair.decode_id
                                        && pair.decode_dp_rank >= first
                                        && pair.decode_dp_rank - first < ranks
                                        && matches_owner(&since)
                                })
                            })
                            .cloned()
                    });
                let reserved = reserved_candidate
                    .or_else(|| {
                        tokens
                            .is_none()
                            .then(|| prev_reserved.or(prev_on))
                            .flatten()
                    })
                    .filter(|res| !on.as_ref().is_some_and(|on| Weak::ptr_eq(on, res)));
                (on, reserved)
            } else {
                let on = if tokens.is_some() {
                    reserved_candidate.or_else(|| {
                        admitted?;
                        let pair = reserved_target.pair?;
                        prev_on
                            .as_ref()
                            .filter(|prev| {
                                prev.upgrade().is_some_and(|since| {
                                    let (id, first, ranks) = since.worker;
                                    id == pair.decode_id
                                        && pair.decode_dp_rank >= first
                                        && pair.decode_dp_rank - first < ranks
                                })
                            })
                            .cloned()
                    })
                } else {
                    prev_on
                };
                (on, None)
            };
            let pin = on
                .as_ref()
                .and_then(Weak::upgrade)
                .filter(|since| decode.guards.has_match(&since.load));
            decode.on = on;
            decode.reserved = reserved;
            if let Some(tokens) = stated_tokens {
                decode.tokens = Some(tokens);
            }
            std::mem::replace(&mut decode.pin, pin)
        };
        drop(old_pin);
    }

    pub(crate) fn set_decode(
        &self,
        admitted: Option<&Admitted>,
        room: &Arc<LoadLimits>,
        placed: &Target,
        tokens: u32,
        owner: Option<GuardOwner>,
    ) {
        if self.pools & DECODES != 0 {
            let candidate = admitted.and_then(|admitted| {
                let [_, on] = admitted.members_of(room, DECODES, placed);
                on
            });
            let tokens = Some(SendSize::stated(tokens).tokens());
            let old_pin = {
                let mut decode = self.decode.lock();
                if let Some(owner) = owner {
                    decode.owner = Some(owner);
                }
                let matches_owner =
                    |since: &Since| decode.owner.as_ref().is_none_or(|o| o.matches_since(since));
                let on = candidate
                    .filter(|cand| cand.upgrade().is_some_and(|since| matches_owner(&since)))
                    .or_else(|| {
                        admitted?;
                        let pair = placed.pair?;
                        decode
                            .on
                            .as_ref()
                            .filter(|prev| {
                                prev.upgrade().is_some_and(|since| {
                                    let (id, first, ranks) = since.worker;
                                    id == pair.decode_id
                                        && pair.decode_dp_rank >= first
                                        && pair.decode_dp_rank - first < ranks
                                        && matches_owner(&since)
                                })
                            })
                            .cloned()
                    });
                let pin = on
                    .as_ref()
                    .and_then(Weak::upgrade)
                    .filter(|since| decode.guards.has_match(&since.load));
                decode.on = on;
                decode.reserved = None;
                decode.tokens = tokens;
                std::mem::replace(&mut decode.pin, pin)
            };
            drop(old_pin);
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

#[derive(Debug, Default)]
#[repr(align(64))]
struct Shard {
    live: [AtomicU32; CLASSES],
    listed: Mutex<[Vec<Arc<Listed>>; CLASSES]>,
}

#[derive(Debug)]
pub(crate) struct List {
    ranges: [(i32, i32, QueuePreemptible); BandEntries::MOST],
    stated: usize,
    over: i32,
    listings: AtomicU64,
    owed: AtomicU32,
    shards: [Shard; SHARDS],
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
            model: model.into(),
        }))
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
        on: [Option<Weak<Since>>; 2],
        decode_owner: Option<GuardOwner>,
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
        let [first, decode] = on;
        let listed = Arc::new(Listed {
            mark,
            band,
            part,
            parts: AtomicU64::new(Listed::packed(part)),
            pools,
            holding: AtomicU8::new(pools & FIRST),
            sent: AtomicU8::new(pools & DECODES),
            in_flight_sent: AtomicU8::new(0),
            live_guards: [AtomicU32::new(0), AtomicU32::new(0)],
            #[cfg(test)]
            peak_live_guards: [AtomicU32::new(0), AtomicU32::new(0)],
            handoff: Mutex::new(Handoff::Pending),
            first: Mutex::new(FirstGuards::default()),
            decode: Mutex::new(DecodeState {
                on: decode,
                reserved: None,
                owner: decode_owner,
                pin: None,
                guards: GuardCounts::default(),
                tokens: (pools & DECODES != 0).then_some(part.tokens),
            }),
            on: first,
            class: u8::try_from(class).unwrap_or(0),
            shard: u8::try_from(at).unwrap_or(0),
            always: reach == QueuePreemptible::Always && carried.is_some(),
            turn,
            carried: carried.unwrap_or_default(),
            back: OnceLock::new(),
            charge: AtomicU8::new(UNASKED),
            estimated: AtomicU32::new(0),
            named: carried.is_none().then(|| AtomicI32::new(UNNAMED)),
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
        if !self.any_under(floor) {
            return None;
        }
        let mut reach = REACH;
        let mut best: Option<(Arc<Listed>, u8)> = None;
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
                let classes = shard.listed.lock();
                let Some(of_class) = classes.get(class) else {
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
                    if best.as_ref().is_none_or(better) {
                        best = Some((Arc::clone(listed), word));
                    }
                }
                if reach == 0 {
                    break;
                }
            }
            if best.as_ref().is_some_and(|(_, word)| *word == TAKEN) || reach == 0 {
                break;
            }
        }
        let (out, word) = best.filter(|(out, _)| holds(out))?;
        let names = out.named.as_ref().is_none_or(|named| {
            let took = named.compare_exchange(UNNAMED, by, Relaxed, Relaxed);
            took.is_ok()
        });
        let to = if word == TAKEN { PUT_OUT } else { CUT };
        if !names || !out.mark.turn(word, to) {
            return None;
        }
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PutOut {
    Evicted(i32),
    None,
    Deferred,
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
        off: (i64, i64, i64),
        (pool, asked, lacks, booking_held): (usize, Option<Part>, bool, bool),
    ) -> bool {
        let word = load.over.load(SeqCst) & self.queue_rules;
        let turn = load.restating.load(SeqCst);
        if word & super::UNCOUNTED != 0 || lacks && has_room(word, level) || turn & 1 != 0 {
            return false;
        }
        // Read `sent_on` and `live_guards` after `turn` so a guard release that
        // already lowered `worker.load()` before this restate is reflected here.
        let dispatched = listed.sent_on(pool);
        let dispatched_if = listed.in_flight_sent_on(pool);
        let reads_live = load.live_worker.is_some();
        let live_guards = if reads_live {
            i64::from(listed.live_guards_for(pool, load))
        } else {
            0
        };
        let off_if = if !reads_live {
            0
        } else if dispatched_if || !booking_held {
            live_guards
        } else {
            // An unsent placement may already hold several `ahead` / `guard_ahead` guards; evicting
            // it releases all of them, or its unsent booking unit when no guard exists yet.
            off.0.max(live_guards)
        };
        let entries = &self.hold.entries;
        if reads_live && load.load_panicked.load(SeqCst) {
            return false;
        }
        let mixed_fallback = reads_live && self.readings(load).any(|(r, _)| r.is_mixed());
        let mut fallback: Option<((i64, i64, i64), i64)> = None;
        let mut read_fallback = || -> Option<((i64, i64, i64), i64)> {
            if let Some(pair) = fallback {
                return Some(pair);
            }
            let pair = if !reads_live {
                (load.on.read(), 0)
            } else if mixed_fallback {
                let (on, live) = load.on_and_in_flight(super::ReadMode::Admit, Some(turn));
                if live == i64::MAX {
                    return None;
                }
                (on, live)
            } else {
                let live = load.in_flight();
                if live == i64::MAX {
                    return None;
                }
                (load.on.read(), live)
            };
            fallback = Some(pair);
            Some(pair)
        };
        let rules = self.readings(load);
        let frees = rules.enumerate().all(|(at, (rule, stated))| {
            let over = word & over_bit(at, level) != 0;
            let sized = asked.filter(|_| rule.pool == pool);
            if !rule.reads_sends() {
                return sized.is_none_or(|p| rule.room_for(level, stated, (p.tokens, p.output)));
            }
            if !over && sized.is_none() {
                return true;
            }
            let (whole, cap) = stated.read();
            let marks = rule.marks(entries, level, cap);
            let counts_free = rule.reads_dispatch_credits() && rule.counts_take_ends();
            let ((on, on_if), live_units) = if counts_free && reads_live && rule.is_mixed() {
                let (snap, live_if) = rule.sample_live(load, turn, whole.1, super::ReadMode::Admit);
                if live_if == i64::MAX {
                    return false;
                }
                ((snap.on, live_if), snap.live.map(|(u, _)| u))
            } else {
                let Some(pair) = read_fallback() else {
                    return false;
                };
                let live = counts_free
                    .then(|| rule.live_units(load, turn, whole.1))
                    .flatten();
                (pair, live)
            };
            let taken = (off.0.min(on.0), off.1.min(on.1), off.2.min(on.2));
            let stays = (on.0 - taken.0, on.1 - taken.1, on.2 - taken.2);
            let rest = (off.0 - taken.0, off.1 - taken.1, off.2 - taken.2);
            let stays_if = (on_if - off_if).max(0);
            let frees_in_flight = rule.terms.in_flight != 0.0 && off_if > 0;
            // Under a finite `sent_ttl_ms`, an unsent booking has no issued TTL credit yet:
            // cancelling it removes the entire booking from `load.on`.
            let booking_free =
                (counts_free && booking_held) || (frees_in_flight && booking_held && !dispatched);
            let ends_free = booking_free || frees_in_flight;
            let drop = [
                if counts_free { rest.0 } else { 0 },
                if counts_free { rest.1 } else { 0 },
                if counts_free { rest.2 } else { 0 },
            ];
            let (mut held, mut credit) = match &stated.before_end {
                Some(before) if drop != [0, 0, 0] => {
                    before.without(drop, |n| rule.weighed_units(n))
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
            if let Some(live) = live_units {
                let rep = stated.reported();
                let l = [
                    live[0] - off.0 as f64,
                    live[1] - off.1 as f64,
                    live[2] - off.2 as f64,
                ];
                let pos = |x: f64| x.max(0.0);
                let if_f = if frees_in_flight { stays_if } else { on_if } as f64;
                credit = rule
                    .weighed_units([pos(-l[0]), pos(-l[1]), pos(-l[2]), 0.0])
                    .min(rep);
                added = rule.weighed_units([pos(l[0]), pos(l[1]), pos(l[2]), if_f]);
                held = (rep, 0.0);
            }
            let back_credit = credit * self.report_weight(held, added);
            let back = self.is_back(marks, held, added, back_credit);
            let takes = sized.is_none_or(|part| {
                let req = rule.request_terms.load_of(part.tokens, part.output);
                if req > 0.0 {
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
            && (!reads_live
                || (listed.sent_on(pool) == dispatched
                    && listed.in_flight_sent_on(pool) == dispatched_if
                    && i64::from(listed.live_guards_for(pool, load)) == live_guards));
        frees && unchanged
    }

    pub(crate) fn put_out_list(&self) -> Option<&List> {
        self.outs.as_deref()
    }

    pub(crate) fn listing(&self) -> Option<Arc<Self>> {
        self.listing.upgrade()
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
        listed.parts.store(part, Relaxed);
        listed.sent.fetch_or(pool, AcqRel);
        listed.in_flight_sent.fetch_or(pool, AcqRel);
        listed.holding.fetch_or(pool, AcqRel);
    }

    fn frees_on(
        &self,
        listed: &Listed,
        pool: usize,
    ) -> ([i64; 3], Option<Arc<WorkerLoad>>, Option<Arc<WorkerLoad>>) {
        if pool != 0 {
            return listed.decode_frees();
        }
        if listed.holding.load(Acquire) & FIRST == 0 {
            return ([0; 3], None, None);
        }
        let on = listed
            .on
            .as_ref()
            .and_then(Weak::upgrade)
            .map(|since| Arc::clone(&since.load));
        let part = listed.first_part();
        let frees = if self.sized() {
            let whole = Left(part).whole();
            [1, whole.tokens.into(), whole.uncached.into()]
        } else {
            [1, part.tokens.into(), 0]
        };
        (frees, on, None)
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
            let ([requests, tokens, left], on, reserved) = self.frees_on(listed, pool);
            let books = |&(_, pools): &(Part, u8)| pools & (1 << pool) != 0;
            let part = arrival.filter(books).map(|(part, _)| part);
            let off = (requests, tokens, left);
            if requests == 0 {
                return false;
            }
            match reserved {
                Some(res) => {
                    self.reopens(&res, level, listed, off, (pool, part, lacks, true))
                        || on.is_some_and(|on| {
                            self.reopens(&on, level, listed, (0, 0, 0), (pool, part, lacks, false))
                        })
                }
                None => on.is_some_and(|on| {
                    self.reopens(&on, level, listed, off, (pool, part, lacks, true))
                }),
            }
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
    /// active: defer eviction until the post-unbook refresh completes.
    pub(crate) fn put_out_checked(&self, band: i32, arrival: Option<(Part, u8)>) -> PutOut {
        let Some(list) = self.outs.as_deref() else {
            return PutOut::None;
        };
        let Some(floor) = self.hold.entries.right_of(band) else {
            return PutOut::None;
        };
        if self.waiting_for_count() || !list.any_under(floor) {
            return PutOut::None;
        }
        let level = self.hold.entries.level_of(band);
        let (lacking, saw_unbooking) = self.lacking_checked(level);
        if saw_unbooking {
            return PutOut::Deferred;
        }
        if lacking == 0 || lacking & !(FIRST | DECODES) != 0 {
            return PutOut::None;
        }
        // Read anew at each look: a dispatch between the two can take the room it saw.
        let untaken = || {
            arrival.map_or(0, |(part, pools)| {
                let open = pools & self.enforced_queue_pools() & !lacking;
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
            now_lacking == lacking && self.gives(listed, (lacking, untaken()), level, arrival)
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

    pub(crate) fn put_out(&self, band: i32, arrival: Option<(Part, u8)>) -> Option<i32> {
        match self.put_out_checked(band, arrival) {
            PutOut::Evicted(band) => Some(band),
            PutOut::None | PutOut::Deferred => None,
        }
    }

    #[cfg(feature = "controller")]
    pub(crate) fn count_put_out(&self, band: i32, by: i32) {
        self.counts.put_out(band, by);
    }

    pub(super) fn sweep_put_out(&self) {
        if let Some(list) = self.outs.as_deref() {
            list.sweep();
            if self.latch.load(Relaxed) & WAITS == 0 {
                list.forgive();
            }
        }
    }
}

impl Admitted {
    #[cfg(test)]
    pub(crate) fn list_placed(
        &self,
        room: &Arc<LoadLimits>,
        (part, pools, band): (Part, u8, i32),
        placed: &Target,
        carried: Carried,
    ) -> Option<Arc<Listed>> {
        self.list_placed_for(room, (part, pools, band), placed, carried, [None, None])
    }

    pub(crate) fn list_placed_for(
        &self,
        room: &Arc<LoadLimits>,
        (part, pools, band): (Part, u8, i32),
        placed: &Target,
        carried: Carried,
        owners: [Option<GuardOwner>; 2],
    ) -> Option<Arc<Listed>> {
        let list = room.put_out_list()?;
        let [first, decode] = self.members_of(room, pools, placed);
        let [first_owner, decode_owner] = owners;
        let filter_owner = |member: Option<Weak<Since>>, owner: Option<&GuardOwner>| {
            member.filter(|weak| {
                owner.is_none_or(|o| weak.upgrade().is_some_and(|since| o.matches_since(&since)))
            })
        };
        let on = [
            filter_owner(first, first_owner.as_ref()),
            filter_owner(decode, decode_owner.as_ref()),
        ];
        list.list_as(
            (part, pools, band),
            on,
            decode_owner,
            Mark::new(),
            Some(carried),
            |_| {},
        )
    }

    #[cfg(feature = "controller")]
    pub(crate) fn list_named(
        &self,
        room: &Arc<LoadLimits>,
        (part, pools, band): (Part, u8, i32),
        placed: &Target,
        waker: Waker,
        sent: impl FnOnce(&Listed),
    ) -> Option<Arc<Listed>> {
        let list = room.put_out_list()?;
        let on = self.members_of(room, pools, placed);
        list.list_as(
            (part, pools, band),
            on,
            None,
            Mark::waking(waker),
            None,
            sent,
        )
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
}

#[cfg(test)]
#[path = "../../../../tests/unit/engine/framework/admission/put_out/tests.rs"]
mod tests;
