//! Sticky sessions: a binding's `sessions` rule and the session table it reads.

use std::{
    collections::hash_map,
    sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
};

use parking_lot::{Mutex, MutexGuard, RwLock};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::{
    document::spec::{Assignment, Recovery, RulePlaced},
    engine::view::{Session, WorkerId},
};

/// A binding's sessions rule as the engine runs it. Spec validation builds it; code outside this
/// crate cannot (`#[non_exhaustive]`), so a pattern on it there ends with `..`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct SessionRule {
    pub assignment: Assignment,
    /// Requests of one key a worker carries before the next is placed elsewhere; `0`: no cap.
    pub inflight_cap: u16,
    /// Idle time after which a key's pins are forgotten, at the rule's next sweep; `None`: never.
    pub ttl_micros: Option<u64>,
    /// A key expires at the first multiple of this interval at or after the end of its idle
    /// time; `0`: no sweep (under a TTL the key then expires when its idle time ends).
    pub sweep_micros: u64,
    pub recovery: Recovery,
    pub rule_placed: RulePlaced,
    pub sides: SessionSides,
}

/// The sides of a pair a sessions rule covers (its `sides` in a spec).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum SessionSides {
    #[default]
    Any,
    Prefill,
    Decode,
}

impl SessionSides {
    #[inline]
    pub(crate) const fn covers(self, decode: bool) -> bool {
        match self {
            Self::Any => true,
            Self::Prefill => !decode,
            Self::Decode => decode,
        }
    }
}

impl SessionRule {
    #[inline]
    #[must_use]
    #[expect(
        clippy::unused_self,
        reason = "the rule's own question: a rule that placed such a request would answer it by its fields"
    )]
    pub(crate) const fn places_a_request_with_no_key(&self) -> bool {
        false
    }

    #[cold]
    #[inline(never)]
    fn sweep_at_or_after(sweep_micros: u64, idle_ends: u64) -> u64 {
        match idle_ends.checked_next_multiple_of(sweep_micros) {
            Some(sweep) if sweep != u64::MAX => sweep,
            _ => idle_ends,
        }
    }
}

/// What a decision under a sessions rule did with its key.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum SessionVerdict {
    #[default]
    None,
    Pinned,
    Respill,
    Claimed(WorkerId),
}

/// A byte, not an enum: any value is valid (unknown ones read as none), so the pick's layout does
/// not change.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DecodeVerdict(u8);

impl DecodeVerdict {
    pub const NONE: Self = Self(0);
    pub const PINNED: Self = Self(1);
    pub const RESPILL: Self = Self(2);
    pub const CLAIMED: Self = Self(3);

    #[must_use]
    pub const fn on(self, worker: WorkerId) -> SessionVerdict {
        match self {
            Self::PINNED => SessionVerdict::Pinned,
            Self::RESPILL => SessionVerdict::Respill,
            Self::CLAIMED => SessionVerdict::Claimed(worker),
            _ => SessionVerdict::None,
        }
    }

    #[must_use]
    pub(crate) const fn of(verdict: SessionVerdict) -> Self {
        match verdict {
            SessionVerdict::None => Self::NONE,
            SessionVerdict::Pinned => Self::PINNED,
            SessionVerdict::Respill => Self::RESPILL,
            SessionVerdict::Claimed(_) => Self::CLAIMED,
        }
    }
}

/// A key's pins: the preferred worker, then the failover; `WorkerId(0)` is an empty slot.
pub type SessionPins = [WorkerId; 2];

/// When a table forgets a key, on the decision clock.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum SessionExpiry {
    At(u64),
    Never,
    Unread,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Claim {
    Made(WorkerId),
    Standing(WorkerId, SessionPins),
    NoRoom,
}

impl Claim {
    /// The worker to follow: `None` if `pins == seen` (the claim is taken); else the first
    /// non-empty pin of `pins` not in `seen`, or `target` when no pin is new.
    #[inline(always)]
    pub(crate) fn standing(
        pins: &SessionPins,
        seen: &SessionPins,
        target: WorkerId,
    ) -> Option<WorkerId> {
        if pins == seen {
            return None;
        }
        Some(
            pins.iter()
                .copied()
                .find(|pin| *pin != WorkerId(0) && !seen.contains(pin))
                .unwrap_or(target),
        )
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum ClaimTie {
    #[default]
    None,
    Replaced,
    #[cfg_attr(
        not(any(test, feature = "in-process")),
        expect(dead_code, reason = "the dating of a claim alone writes it")
    )]
    Own,
    WithdrawnReturnsToFirstPin,
    WithdrawnReturnsToSecondPin,
}

#[derive(Clone, Copy, Debug, Default)]
struct Entry {
    pins: SessionPins,
    /// `u64::MAX` with no TTL; `0` in an entry a dispatch made, until a read that writes the key
    /// starts it over.
    expires_at_micros: u64,
    touched_at_micros: u64,
    recovery: Recovery,
    claim: WorkerId,
    leased: WorkerId,
    /// The low 32 bits of the claim's lease instant, telling a later claim on the same worker apart
    /// ([`Entry::reached_by`]); two such claims a multiple of 2^32 microseconds apart read as one.
    claimed_at: u32,
    /// Never rises within a life; `0`: no date (an entry a claim, dispatch or stated pin made, or a
    /// reader with no instant).
    oldest_reader_micros: u64,
    /// What the claim of record replaced; after a first claim's withdrawal it keeps that slot until
    /// a write fronts or appends a pin or the pin is put back. One byte of the slot's padding.
    tie: ClaimTie,
    hidden_reader: bool,
}

const DEPARTED_SET_THRESHOLD: usize = 8;

enum Departed<'a> {
    Slice(&'a [WorkerId]),
    Set(FxHashSet<WorkerId>),
}

impl<'a> Departed<'a> {
    fn new(workers: &'a [WorkerId]) -> Self {
        if workers.len() > DEPARTED_SET_THRESHOLD {
            Self::Set(workers.iter().copied().collect())
        } else {
            Self::Slice(workers)
        }
    }

    #[inline]
    fn contains(&self, id: WorkerId) -> bool {
        match self {
            Self::Slice(workers) => workers.contains(&id),
            Self::Set(workers) => workers.contains(&id),
        }
    }
}

impl Entry {
    fn touch(&mut self, now_micros: u64, rule: &SessionRule) {
        if now_micros < self.touched_at_micros {
            self.read_behind(now_micros);
            return;
        }
        match rule.ttl_micros {
            Some(ttl) => {
                let idle_ends = now_micros.saturating_add(ttl);
                let ahead = self.expires_at_micros.checked_sub(idle_ends);
                if ahead.is_none_or(|ahead| ahead >= rule.sweep_micros) {
                    self.expires_at_micros =
                        SessionRule::sweep_at_or_after(rule.sweep_micros, idle_ends);
                }
            }
            None => {
                if self.touched_at_micros == now_micros {
                    self.hidden_reader = true;
                }
                self.expires_at_micros = u64::MAX;
            }
        }
        self.touched_at_micros = now_micros;
        self.recovery = rule.recovery;
    }

    #[cfg(feature = "controller")]
    fn restored(&mut self, worker: WorkerId, read: u64, ends: u64, now_micros: u64) -> bool {
        let unexpired = self.expires_at_micros > now_micros;
        // An end of `0` (a dispatch made the entry) has not passed: a claim there is kept.
        let claimed = self.claim != WorkerId(0) && (unexpired || self.expires_at_micros == 0);
        let touched = self.touched_at_micros;
        let later =
            touched > read || (touched == read && (read != 0 || self.expires_at_micros >= ends));
        let kept = unexpired && (self.oldest_reader_micros != 0 || later);
        if claimed || kept {
            return unexpired && self.holds(worker);
        }
        if unexpired && self.holds(worker) {
            self.touched_at_micros = read;
            self.expires_at_micros = self.expires_at_micros.max(ends);
            return true;
        }
        *self = Self {
            pins: [worker, WorkerId(0)],
            expires_at_micros: ends,
            touched_at_micros: read,
            hidden_reader: true,
            ..Self::default()
        };
        true
    }

    fn holds(&self, id: WorkerId) -> bool {
        self.pins.contains(&id)
    }

    fn newcomer(&self, seen: &SessionPins, target: WorkerId) -> Option<WorkerId> {
        Claim::standing(&self.pins, seen, target)
    }

    fn front(&mut self, target: WorkerId) {
        if self.pins[0] != target {
            self.pins = [target, self.pins[0]];
            self.tie = ClaimTie::None;
        }
    }

    fn claimed(&mut self, worker: WorkerId, leased: WorkerId, at: u64) -> Option<(WorkerId, u32)> {
        self.place(worker);
        let replaced = (self.claim != WorkerId(0)).then_some((self.leased, self.claimed_at));
        self.tie = if replaced.is_some() {
            ClaimTie::Replaced
        } else {
            ClaimTie::None
        };
        self.claim = worker;
        self.leased = leased;
        self.claimed_at = at as u32;
        replaced
    }

    fn reached_by(&self, leased: WorkerId, at: u64) -> bool {
        self.claim != WorkerId(0)
            && self.leased == leased
            && (at == 0 || self.claimed_at == at as u32)
    }

    #[cfg(any(test, feature = "in-process"))]
    fn dated(&mut self, leased: WorkerId, at: u64, issued: u64, first: WorkerId, own: bool) {
        if !self.reached_by(leased, at) {
            return;
        }
        if issued != 0 {
            self.claimed_at = issued as u32;
        }
        self.tie = if self.tie == ClaimTie::Replaced
            && own
            && first != WorkerId(0)
            && (self.pins == [first, self.claim] || self.pins == [self.claim, first])
        {
            ClaimTie::Own
        } else {
            ClaimTie::None
        };
    }

    fn dated_at(&self, at: u64) -> bool {
        self.claimed_at == at as u32
    }

    fn started_by_read(now_micros: u64) -> Self {
        Self {
            oldest_reader_micros: now_micros,
            ..Self::default()
        }
    }

    fn made_by_claim(at: u64, rule: &SessionRule) -> Self {
        let mut entry = Self::default();
        entry.touch(at, rule);
        entry
    }

    fn read_under(&mut self, date: u64) {
        if date < self.oldest_reader_micros {
            self.oldest_reader_micros = date;
        }
    }

    fn read_behind(&mut self, date: u64) {
        self.hidden_reader |= self.oldest_reader_micros == 0 || date == 0;
        self.read_under(date);
    }

    fn outlasts_its_claim(&mut self) {
        self.hidden_reader |= self.oldest_reader_micros == 0;
    }

    fn predates_life(&self, at: u64) -> bool {
        at != 0 && at < self.oldest_reader_micros
    }

    fn leased_on(&self, id: WorkerId) -> bool {
        self.claim != WorkerId(0) && self.leased == id
    }

    fn of_record(&self, id: WorkerId) -> WorkerId {
        if self.leased_on(id) {
            self.claim
        } else {
            id
        }
    }

    #[cfg(feature = "in-process")]
    fn settled(&self) -> bool {
        self.claim == WorkerId(0) && self.tie == ClaimTie::None && self.pins != [WorkerId(0); 2]
    }

    fn confirm_claim(&mut self, worker: WorkerId) {
        if self.claim != WorkerId(0) && self.claim == worker {
            self.claim = WorkerId(0);
        }
    }

    fn withdraw_claim(&mut self) {
        let claim = std::mem::replace(&mut self.claim, WorkerId(0));
        self.withdraw(claim);
    }

    fn withdraw(&mut self, pin: WorkerId) {
        if self.pins[0] == pin {
            self.pins = [self.pins[1], WorkerId(0)];
        } else if self.pins[1] == pin {
            self.pins[1] = WorkerId(0);
        }
    }

    fn served(&mut self, worker: WorkerId, verdict: SessionVerdict) {
        if self.pins[0] == worker {
            return;
        }
        let respill = verdict == SessionVerdict::Respill;
        if !respill && self.pins.contains(&worker) {
            return;
        }
        if respill {
            self.front(worker);
        } else {
            self.place(worker);
        }
    }

    fn moved(&mut self, target: WorkerId) {
        if self.tie == ClaimTie::WithdrawnReturnsToFirstPin && self.pins[0] == target {
            self.tie = ClaimTie::WithdrawnReturnsToSecondPin;
        }
        if self.pins[0] == target && matches!(self.tie, ClaimTie::Replaced | ClaimTie::Own) {
            self.tie = ClaimTie::None;
        }
        self.front(target);
    }

    #[cold]
    #[inline(never)]
    fn tied(
        &mut self,
        verdict: SessionVerdict,
        (claimed_here, named): (bool, WorkerId),
        target: WorkerId,
        at: u64,
    ) {
        match self.tie {
            ClaimTie::Own if self.claim != WorkerId(0) => {
                let dated = self.dated_at(at);
                if claimed_here {
                    if at == 0 || dated {
                        self.tie = ClaimTie::None;
                        let target_slot = self.pins.iter().position(|pin| *pin == target);
                        let first = target_slot.map_or(WorkerId(0), |slot| self.pins[1 - slot]);
                        if first != WorkerId(0) {
                            self.withdraw(first);
                            self.leased = first;
                            self.tie = if target_slot == Some(1) {
                                ClaimTie::WithdrawnReturnsToFirstPin
                            } else {
                                ClaimTie::WithdrawnReturnsToSecondPin
                            };
                        }
                    }
                } else if self.claim != target
                    && at != 0
                    && dated
                    && verdict == SessionVerdict::Claimed(named)
                    && self.pins.contains(&target)
                {
                    let pin = std::mem::replace(&mut self.claim, WorkerId(0));
                    self.withdraw(pin);
                    self.tie = ClaimTie::None;
                } else {
                    self.tie = ClaimTie::None;
                }
            }
            ClaimTie::WithdrawnReturnsToFirstPin | ClaimTie::WithdrawnReturnsToSecondPin => {
                if target == self.leased {
                    if verdict == SessionVerdict::Pinned {
                        self.pins = if self.tie == ClaimTie::WithdrawnReturnsToFirstPin {
                            [target, self.pins[0]]
                        } else {
                            [self.pins[0], target]
                        };
                        self.tie = ClaimTie::None;
                    }
                } else if verdict == SessionVerdict::Respill && self.pins[0] == target {
                    self.tie = ClaimTie::WithdrawnReturnsToSecondPin;
                }
            }
            ClaimTie::Replaced | ClaimTie::Own | ClaimTie::None => self.tie = ClaimTie::None,
        }
    }

    fn follow(&mut self, current_id: impl Fn(WorkerId) -> WorkerId) {
        let claim = self.claim;
        let claimed = current_id(claim);
        for pin in &mut self.pins {
            let id = current_id(*pin);
            if id == claimed && *pin != claim {
                self.claim = WorkerId(0);
            }
            if id != *pin {
                *pin = id;
            }
        }
        if self.pins[0] == self.pins[1] {
            self.pins[1] = WorkerId(0);
        }
        if self.claim != WorkerId(0) {
            self.claim = claimed;
        }
        if matches!(
            self.tie,
            ClaimTie::WithdrawnReturnsToFirstPin | ClaimTie::WithdrawnReturnsToSecondPin
        ) {
            let withdrawn = current_id(self.leased);
            if withdrawn == self.pins[0] {
                self.tie = ClaimTie::None;
            } else {
                self.leased = withdrawn;
            }
        }
    }

    fn append(&mut self, target: WorkerId) {
        if self.pins.contains(&target) {
            return;
        }
        self.tie = ClaimTie::None;
        if self.pins[0] == WorkerId(0) {
            self.pins[0] = target;
        } else if self.pins[1] == WorkerId(0) {
            self.pins[1] = target;
        } else {
            self.pins = [self.pins[1], target];
        }
    }

    fn place(&mut self, worker: WorkerId) {
        match self.recovery {
            Recovery::Latest => self.front(worker),
            Recovery::Original => self.append(worker),
        }
    }

    /// `false` if it removed the key's last pin (a key that held none stays).
    fn unpin(&mut self, workers: &Departed<'_>) -> bool {
        let before = self.pins;
        let had_pin = self.pins[0] != WorkerId(0);
        if matches!(
            self.tie,
            ClaimTie::WithdrawnReturnsToFirstPin | ClaimTie::WithdrawnReturnsToSecondPin
        ) && (workers.contains(self.leased) || workers.contains(self.pins[0]))
        {
            self.tie = ClaimTie::None;
        }
        if workers.contains(self.pins[1]) {
            self.pins[1] = WorkerId(0);
        }
        if workers.contains(self.pins[0]) {
            self.pins = [self.pins[1], WorkerId(0)];
        }
        self.hidden_reader |= self.pins != before && self.oldest_reader_micros == 0;
        !had_pin || self.pins[0] != WorkerId(0)
    }

    fn read_again(&mut self) {
        self.hidden_reader = true;
    }

    fn gives_room_back(&self, at: u64, past: impl FnOnce() -> bool) -> bool {
        !self.hidden_reader
            && self.pins == [WorkerId(0); 2]
            && self.claim == WorkerId(0)
            && self.expires_at_micros == u64::MAX
            && at != 0
            && self.touched_at_micros == at
            && ((self.oldest_reader_micros == at && past()) || self.oldest_reader_micros == 0)
    }
}

const SHARDS: usize = 16;

pub(crate) fn shards_for_this_host() -> usize {
    let cores = std::thread::available_parallelism().map_or(1, usize::from);
    cores.saturating_mul(4).next_power_of_two()
}

#[derive(Debug, Default)]
#[repr(align(128))]
struct Shard(Mutex<FxHashMap<u64, Entry>>, LastReplaced);

/// Written and read only under its shard's mutex, which keeps the three values one claim's.
#[derive(Debug, Default)]
struct LastReplaced {
    key: AtomicU64,
    leased: AtomicU64,
    at: AtomicU64,
}

fn empty_shards(count: usize) -> Box<[Shard]> {
    (0..count).map(|_| Shard::default()).collect()
}

const KEYS: usize = 4_194_304;

#[derive(Debug, Default)]
#[repr(align(128))]
struct Room {
    keys: AtomicUsize,
    instant: AtomicU64,
    turned_away: AtomicU64,
}

pub(crate) const ABSENT_WORKER_PIN_TTL_MICROS: u64 = 14_400 * 1_000_000;

pub(crate) const ABSENT_WORKERS: usize = 4_096;

pub(crate) const RENAMED_WORKERS: usize = 4_096;

/// A read of the pins can write (renew the idle time, date the oldest reader, restart an expired
/// key), so it is a mutex, not a read lock.
#[derive(Debug)]
pub struct SessionTable {
    shards: Box<[Shard]>,
    /// Counted before an entry is made, uncounted after removal, under the shard.
    room: Room,
    next_sweep_micros: AtomicU64,
    next_pass_micros: AtomicU64,
    sweep_micros: AtomicU64,
    /// Lock order: the host's membership lock, this, a shard's; never this under a shard's.
    absent: Mutex<Vec<(WorkerId, u64)>>,
    absence_micros: AtomicU64,
    /// Read under a shard's mutex ([`Self::current_id`]); written with no shard held.
    renamed: RwLock<FxHashMap<WorkerId, WorkerId>>,
    renamed_len: AtomicUsize,
    swept_by_pass: AtomicBool,
}

impl SessionTable {
    /// An empty table swept every `sweep_micros`, the shortest interval among the rules using it,
    /// `0` when none sweeps.
    pub fn new(sweep_micros: u64) -> Self {
        Self {
            shards: empty_shards(SHARDS),
            room: Room::default(),
            next_sweep_micros: AtomicU64::new(if sweep_micros == 0 { u64::MAX } else { 0 }),
            next_pass_micros: AtomicU64::new(if sweep_micros == 0 { u64::MAX } else { 0 }),
            sweep_micros: AtomicU64::new(sweep_micros),
            absent: Mutex::new(Vec::new()),
            absence_micros: AtomicU64::new(ABSENT_WORKER_PIN_TTL_MICROS),
            renamed: RwLock::new(FxHashMap::default()),
            renamed_len: AtomicUsize::new(0),
            swept_by_pass: AtomicBool::new(false),
        }
    }

    /// `micros`: the rules' longest TTL, so no absence ends a pin before its idle time ends.
    #[must_use]
    pub fn with_absence(mut self, micros: u64) -> Self {
        *self.absence_micros.get_mut() = micros;
        self
    }

    pub fn absence_micros(&self) -> u64 {
        self.absence_micros.load(Ordering::Relaxed)
    }

    pub(crate) fn sweep_micros(&self) -> u64 {
        self.sweep_micros.load(Ordering::Relaxed)
    }

    #[cfg(any(test, feature = "in-process"))]
    pub(crate) fn set_times(&self, sweep_micros: u64, absence_micros: u64) {
        let _absent = self.absent.lock();
        self.absence_micros.store(absence_micros, Ordering::Relaxed);
        if sweep_micros == 0 {
            return;
        }
        if self.sweep_micros.swap(sweep_micros, Ordering::Relaxed) != sweep_micros {
            self.next_pass_micros.store(0, Ordering::Relaxed);
            self.next_sweep_micros.store(0, Ordering::Relaxed);
        }
    }

    /// `shards` rounded up to a power of two, at least one; only while the table holds no key.
    #[must_use]
    pub fn with_shards(mut self, shards: usize) -> Self {
        debug_assert!(self.is_empty(), "a table is sized before it holds a key");
        self.shards = empty_shards(shards.max(1).next_power_of_two());
        self
    }

    pub fn shards(&self) -> usize {
        self.shards.len()
    }

    /// By bits above the low 32: the session value is mixed over all its bits, and the shard's
    /// map buckets by other bits.
    #[inline]
    fn shard(&self, key: u64) -> &Mutex<FxHashMap<u64, Entry>> {
        &self.shard_of(key).0
    }

    #[inline]
    fn last_replaced(&self, key: u64) -> &LastReplaced {
        &self.shard_of(key).1
    }

    #[inline]
    fn shard_of(&self, key: u64) -> &Shard {
        &self.shards[(key >> 32) as usize & (self.shards.len() - 1)]
    }

    #[cold]
    #[inline(never)]
    fn record_replaced(&self, key: u64, (leased, at): (WorkerId, u32)) {
        let last = self.last_replaced(key);
        last.key.store(key, Ordering::Relaxed);
        last.leased.store(leased.0, Ordering::Relaxed);
        last.at.store(u64::from(at), Ordering::Relaxed);
    }

    /// Racing writers on different shards may each take the last room: at most one key per shard
    /// past [`KEYS`].
    #[inline(always)]
    fn slot<'a>(&self, shard: &'a mut FxHashMap<u64, Entry>, key: u64) -> Option<&'a mut Entry> {
        self.slot_or_make(shard, key, Entry::default)
    }

    #[inline(always)]
    fn slot_or_make<'a>(
        &self,
        shard: &'a mut FxHashMap<u64, Entry>,
        key: u64,
        make: impl FnOnce() -> Entry,
    ) -> Option<&'a mut Entry> {
        match shard.entry(key) {
            hash_map::Entry::Occupied(occupied) => Some(occupied.into_mut()),
            hash_map::Entry::Vacant(free) => {
                if self.room.keys.load(Ordering::Relaxed) >= KEYS {
                    return None;
                }
                self.room.keys.fetch_add(1, Ordering::Relaxed);
                Some(free.insert(make()))
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn note_full(&self, now_micros: u64, count: bool) {
        if count {
            self.room.turned_away.fetch_add(1, Ordering::Relaxed);
        }
        if self.room.instant.load(Ordering::Relaxed) < now_micros {
            self.room.instant.fetch_max(now_micros, Ordering::Relaxed);
        }
    }

    #[inline(always)]
    pub(crate) fn lookup(&self, key: Session, now_micros: u64, rule: &SessionRule) -> SessionPins {
        let mut counted = false;
        self.lookup_once(key, now_micros, rule, &mut counted)
    }

    #[inline(always)]
    pub(crate) fn lookup_once(
        &self,
        key: Session,
        now_micros: u64,
        rule: &SessionRule,
        counted: &mut bool,
    ) -> SessionPins {
        let key = key.get();
        if !self.swept_by_pass.load(Ordering::Relaxed) {
            self.sweep_if_due(now_micros);
        }
        let mut shard = self.shard(key).lock();
        let Some(entry) = self.slot(&mut shard, key) else {
            let count = !std::mem::replace(counted, true);
            self.note_full(now_micros, count);
            return [WorkerId(0); 2];
        };
        if entry.expires_at_micros <= now_micros {
            *entry = Entry::started_by_read(now_micros);
        }
        entry.touch(now_micros, rule);
        entry.pins
    }

    #[inline(always)]
    pub(crate) fn claim(
        &self,
        key: Session,
        seen: SessionPins,
        target: WorkerId,
        at: u64,
        rule: &SessionRule,
    ) -> Claim {
        let key = key.get();
        if key == 0 || target == WorkerId(0) {
            return Claim::Standing(target, seen);
        }
        let mut shard = self.shard(key).lock();
        let make = || Entry::made_by_claim(at, rule);
        let Some(entry) = self.slot_or_make(&mut shard, key, make) else {
            return Claim::NoRoom;
        };
        // A zero date would let every older call through.
        if at != 0 {
            entry.read_under(at);
        }
        let pins_unchanged = entry.pins == seen;
        let current = if pins_unchanged {
            self.current_id(entry, target)
        } else if self.renamed_len.load(Ordering::Relaxed) != 0 {
            self.follow_renames(entry, target)
        } else {
            target
        };
        if (pins_unchanged || entry.pins == seen) && entry.holds(current) {
            return Claim::Standing(target, entry.pins);
        }
        if let Some(owner) = entry.newcomer(&seen, target) {
            entry.read_again();
            return Claim::Standing(owner, entry.pins);
        }
        if let Some(replaced) = entry.claimed(current, target, at) {
            self.record_replaced(key, replaced);
        }
        Claim::Made(target)
    }

    pub(crate) fn respilled(&self, key: Session, target: WorkerId, at: u64) {
        let key = key.get();
        if target == WorkerId(0) {
            return;
        }
        if let Some(entry) = self.shard(key).lock().get_mut(&key) {
            if entry.predates_life(at) {
                return;
            }
            // Ask the renames here: the following dispatch finds the worker pinned and asks none.
            let target = self.current_id(entry, target);
            entry.moved(target);
        }
    }

    pub(crate) fn move_claim(
        &self,
        key: Session,
        claimed: WorkerId,
        target: WorkerId,
        at: u64,
    ) -> SessionVerdict {
        let key = key.get();
        let mut shard = self.shard(key).lock();
        let Some(entry) = shard.get_mut(&key) else {
            return SessionVerdict::Pinned;
        };
        // First: a pending rename step may clear the claim's mark, and then nothing moves.
        let current = self.current_id(entry, target);
        if !entry.reached_by(claimed, at) {
            return SessionVerdict::Pinned;
        }
        entry.withdraw_claim();
        if target == WorkerId(0) || entry.holds(current) {
            if target == WorkerId(0) {
                if self.gives_back(entry, at) {
                    shard.remove(&key);
                    self.uncount(1, &shard);
                } else {
                    entry.outlasts_its_claim();
                }
            }
            return SessionVerdict::Pinned;
        }
        entry.claimed(current, target, at);
        SessionVerdict::Claimed(target)
    }

    /// Callers ask only under a rule without a TTL.
    pub(crate) fn unplaced(&self, key: Session, seen: SessionPins, now_micros: u64) {
        if seen != [WorkerId(0); 2] {
            return;
        }
        let key = key.get();
        let mut shard = self.shard(key).lock();
        if shard
            .get(&key)
            .is_some_and(|entry| self.gives_back(entry, now_micros))
        {
            shard.remove(&key);
            self.uncount(1, &shard);
        }
    }

    fn uncount(&self, removed: usize, shard: &FxHashMap<u64, Entry>) {
        let counted = self.room.keys.fetch_sub(removed, Ordering::Relaxed);
        debug_assert!(
            counted >= removed + shard.len(),
            "the key count is never below the keys held"
        );
    }

    /// Asked under the key's shard mutex, so a walk of that shard is seen after its store.
    fn gives_back(&self, entry: &Entry, at: u64) -> bool {
        entry.gives_room_back(at, || at > self.room.instant.load(Ordering::Relaxed))
    }

    #[cfg(any(test, feature = "in-process"))]
    pub(crate) fn told_under(
        &self,
        key: Session,
        claimed: Option<WorkerId>,
        at: u64,
        issued: u64,
        first: WorkerId,
    ) {
        let key = key.get();
        if key == 0 || (issued == 0 && (claimed.is_none() || first == WorkerId(0))) {
            return;
        }
        if let Some(entry) = self.shard(key).lock().get_mut(&key) {
            if entry.predates_life(at) {
                return;
            }
            if issued != 0 {
                entry.read_under(issued);
            }
            if let Some(leased) = claimed {
                let own = entry.tie == ClaimTie::Replaced && {
                    let last = self.last_replaced(key);
                    last.key.load(Ordering::Relaxed) == key
                        && last.leased.load(Ordering::Relaxed) == first.0
                        && (issued == 0
                            || last.at.load(Ordering::Relaxed) == u64::from(issued as u32))
                };
                entry.dated(leased, at, issued, first, own);
            }
        }
    }

    pub(crate) fn dispatched(
        &self,
        key: Session,
        verdict: SessionVerdict,
        target: WorkerId,
        at: u64,
    ) {
        let key = key.get();
        if key == 0 || target == WorkerId(0) {
            return;
        }
        let mut shard = self.shard(key).lock();
        let Some(entry) = self.slot(&mut shard, key) else {
            return;
        };
        if entry.predates_life(at) {
            return;
        }
        // On a claim's lease id, look up by the claim even if a respill dropped its pin: the key
        // may hold the worker under an id a rename walk has not reached.
        let claimed_here = entry.leased_on(target);
        let named = entry.of_record(target);
        let target = self.current_id(entry, named);
        if entry.tie != ClaimTie::None {
            entry.tied(verdict, (claimed_here, named), target, at);
        }
        entry.confirm_claim(target);
        if let SessionVerdict::Claimed(claimed) = verdict {
            if claimed != WorkerId(0) && entry.reached_by(claimed, at) {
                entry.withdraw_claim();
            }
        }
        entry.served(target, verdict);
        debug_assert!(
            !matches!(
                entry.tie,
                ClaimTie::WithdrawnReturnsToFirstPin | ClaimTie::WithdrawnReturnsToSecondPin
            ) || entry.claim == WorkerId(0),
            "no claim is held beside a withdrawn first claim"
        );
    }

    pub(crate) fn left(&self, worker: WorkerId) {
        if worker == WorkerId(0) || self.is_empty() {
            return;
        }
        let mut absent = self.absent.lock();
        let mut first = None;
        if !absent.iter().any(|(id, _)| *id == worker) {
            if absent.len() >= ABSENT_WORKERS {
                first = Some(absent.remove(0).0);
            }
            absent.push((worker, 0));
        }
        // Under the lock: a sweep in flight stamps this leave or is made due again here.
        self.next_sweep_micros.store(0, Ordering::Relaxed);
        drop(absent);
        if let Some(first) = first {
            self.drop_pins(&Departed::Slice(&[first]));
        }
    }

    pub(crate) fn returned(&self, worker: WorkerId) {
        let mut absent = self.absent.lock();
        if !absent.is_empty() {
            absent.retain(|(id, _)| *id != worker);
        }
    }

    pub(crate) fn returned_all(&self, workers: &[WorkerId]) {
        let mut absent = self.absent.lock();
        if !absent.is_empty() {
            absent.retain(|(id, _)| !workers.contains(id));
        }
    }

    pub(crate) fn rename_worker(&self, old: WorkerId, new: WorkerId) {
        if old == WorkerId(0) || new == WorkerId(0) {
            return;
        }
        self.absent.lock().retain(|(id, _)| *id != old);
        if old == new {
            return;
        }
        // Before the walk: a dispatch on `old` after its shard's walk finds `new` here.
        self.remember(old, new);
        for shard in &self.shards {
            for entry in shard.0.lock().values_mut() {
                entry.follow(|id| if id == old { new } else { id });
            }
        }
    }

    fn remember(&self, old: WorkerId, new: WorkerId) {
        debug_assert!(
            old != WorkerId(0) && new != WorkerId(0),
            "the renamed-worker map holds no empty id"
        );
        let mut renamed = self.renamed.write();
        if renamed.len() >= RENAMED_WORKERS {
            renamed.clear();
        }
        for current in renamed.values_mut() {
            if *current == old {
                *current = new;
            }
        }
        renamed.insert(old, new);
        renamed.remove(&new);
        self.renamed_len.store(renamed.len(), Ordering::Relaxed);
    }

    /// Each write of a worker id asks, under the shard: it may have been renamed.
    #[inline]
    fn current_id(&self, entry: &mut Entry, target: WorkerId) -> WorkerId {
        if !entry.holds(target) && self.renamed_len.load(Ordering::Relaxed) != 0 {
            self.follow_renames(entry, target)
        } else {
            target
        }
    }

    #[cold]
    #[inline(never)]
    fn follow_renames(&self, entry: &mut Entry, target: WorkerId) -> WorkerId {
        let renamed = self.renamed.read();
        let current_id = |id: WorkerId| renamed.get(&id).copied().unwrap_or(id);
        entry.follow(current_id);
        current_id(target)
    }

    pub(crate) fn forget_workers(&self, workers: &[WorkerId]) {
        if workers.iter().all(|&worker| worker == WorkerId(0)) {
            return;
        }
        let departed = Departed::new(workers);
        self.absent.lock().retain(|(id, _)| !departed.contains(*id));
        self.drop_pins(&departed);
    }

    fn drop_pins(&self, workers: &Departed<'_>) {
        for shard in &self.shards {
            self.retain(shard, |entry| entry.unpin(workers));
        }
    }

    fn retain(&self, shard: &Shard, mut keep: impl FnMut(&mut Entry) -> bool) {
        let mut keys = shard.0.lock();
        let before = keys.len();
        let mut left_micros = 0_u64;
        keys.retain(|_, entry| {
            let stays = keep(entry);
            if !stays {
                left_micros = left_micros.max(entry.touched_at_micros);
            }
            stays
        });
        let left = before - keys.len();
        if left != 0 {
            // Under the shard's lock: a give-back of one of its keys reads it after this store.
            self.room.instant.fetch_max(left_micros, Ordering::Relaxed);
            self.uncount(left, &keys);
            let kept = keys.len();
            if kept < keys.capacity() / 4 {
                keys.shrink_to(2 * kept);
            }
        }
    }

    /// After the first call reads never sweep, so keep calling it: expired keys stay (as no pins)
    /// until the next call, and a leave's absence is timed from that call.
    pub fn sweep_due(&self, now_micros: u64) {
        if !self.swept_by_pass.load(Ordering::Relaxed) {
            self.swept_by_pass.store(true, Ordering::Relaxed);
        }
        if now_micros < self.next_sweep_micros.load(Ordering::Relaxed) {
            return;
        }
        self.sweep(self.absent.lock(), now_micros);
    }

    #[inline(always)]
    fn sweep_if_due(&self, now_micros: u64) {
        if now_micros < self.next_sweep_micros.load(Ordering::Relaxed) {
            return;
        }
        self.sweep_as_read(now_micros);
    }

    /// The interval is read before the instant: new times landing between show a new instant beside
    /// the old interval, which fails the check under the lock ([`Self::sweep_where_free`]).
    #[cold]
    #[inline(never)]
    fn sweep_as_read(&self, now_micros: u64) {
        let interval = self.sweep_micros();
        let due = self.next_sweep_micros.load(Ordering::Relaxed);
        self.sweep_where_free((due, interval), now_micros);
    }

    fn sweep_where_free(&self, read: (u64, u64), now_micros: u64) {
        let Some(absent) = self.absent.try_lock() else {
            return;
        };
        let latest = (
            self.next_sweep_micros.load(Ordering::Relaxed),
            self.sweep_micros(),
        );
        if latest == read {
            self.sweep(absent, now_micros);
        }
    }

    fn sweep(&self, mut absent: MutexGuard<'_, Vec<(WorkerId, u64)>>, now_micros: u64) {
        let pass = self.next_pass_micros.load(Ordering::Relaxed);
        let idle = now_micros >= pass;
        let mut next = pass;
        if idle {
            next = now_micros.saturating_add(self.sweep_micros());
            self.next_pass_micros.store(next, Ordering::Relaxed);
        }
        let mut ended: Vec<WorkerId> = Vec::new();
        absent.retain_mut(|(worker, ends)| {
            if *ends == 0 {
                *ends = now_micros.saturating_add(self.absence_micros()).max(1);
            }
            if *ends <= now_micros {
                ended.push(*worker);
                return false;
            }
            next = next.min(*ends);
            true
        });
        self.next_sweep_micros.store(next, Ordering::Relaxed);
        // When an absence ended, walk under the lock: a worker joining again waits, and loses no
        // pin given to it after.
        let walk_lock = (!ended.is_empty()).then_some(absent);
        if walk_lock.is_none() && !idle {
            return;
        }
        let departed = Departed::new(&ended);
        for shard in &self.shards {
            self.retain(shard, |entry| {
                let stays = !idle || entry.expires_at_micros > now_micros;
                stays && entry.unpin(&departed)
            });
        }
        drop(walk_lock);
    }

    pub(crate) fn pins_at(&self, key: Session, now_micros: u64) -> SessionPins {
        let key = key.get();
        match self.shard(key).lock().get(&key) {
            Some(entry) if entry.expires_at_micros > now_micros => entry.pins,
            _ => [WorkerId(0); 2],
        }
    }

    #[cfg(any(test, feature = "controller"))]
    pub(crate) fn pins_and_idle_at(
        &self,
        key: Session,
        now_micros: u64,
    ) -> Option<(SessionPins, u64)> {
        let key = key.get();
        let shard = self.shard(key).lock();
        let entry = shard.get(&key)?;
        let pinned = entry.expires_at_micros > now_micros && entry.pins != [WorkerId(0); 2];
        pinned.then(|| {
            let idle = now_micros.saturating_sub(entry.touched_at_micros);
            (entry.pins, idle)
        })
    }

    #[cfg(feature = "controller")]
    pub(crate) fn restored(
        &self,
        key: Session,
        worker: WorkerId,
        idle_micros: u64,
        now_micros: u64,
        (ttl_micros, sweep_micros): (Option<u64>, u64),
    ) -> bool {
        let key = key.get();
        if key == 0 || worker == WorkerId(0) {
            return false;
        }
        // From `now_micros`: the clock may be younger than `idle_micros`.
        let ends = ttl_micros.map_or(u64::MAX, |ttl| {
            let idle_ends = now_micros.saturating_add(ttl).saturating_sub(idle_micros);
            SessionRule::sweep_at_or_after(sweep_micros, idle_ends)
        });
        if ends <= now_micros {
            return false;
        }
        let read = now_micros.saturating_sub(idle_micros);
        let mut shard = self.shard(key).lock();
        let Some(entry) = self.slot(&mut shard, key) else {
            return false;
        };
        let worker = self.current_id(entry, worker);
        entry.restored(worker, read, ends, now_micros)
    }

    pub(crate) fn pins_renewed(
        &self,
        key: Session,
        now_micros: u64,
        rule: &SessionRule,
    ) -> SessionPins {
        let key = key.get();
        match self.shard(key).lock().get_mut(&key) {
            Some(entry)
                if entry.expires_at_micros > now_micros && entry.pins != [WorkerId(0); 2] =>
            {
                entry.touch(now_micros, rule);
                entry.pins
            }
            _ => [WorkerId(0); 2],
        }
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn pins_settled(&self, key: Session) -> SessionPins {
        let key = key.get();
        match self.shard(key).lock().get(&key) {
            Some(entry) if entry.settled() => entry.pins,
            _ => [WorkerId(0); 2],
        }
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn renew_followed(
        &self,
        key: Session,
        now_micros: u64,
        rule: &SessionRule,
        seen: SessionPins,
    ) -> bool {
        let key = key.get();
        match self.shard(key).lock().get_mut(&key) {
            Some(entry)
                if entry.expires_at_micros > now_micros
                    && entry.settled()
                    && entry.pins == seen =>
            {
                entry.touch(now_micros, rule);
                true
            }
            _ => false,
        }
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn followed_sent(&self, key: Session, worker: WorkerId, at: u64) {
        self.dispatched(key, SessionVerdict::Pinned, worker, at);
    }

    /// Must run with no shard lock held.
    #[inline(always)]
    pub(crate) fn sweep_owed(&self, now_micros: u64) {
        if !self.swept_by_pass.load(Ordering::Relaxed) {
            self.sweep_if_due(now_micros);
        }
    }

    pub fn pins(&self, key: Session) -> Option<SessionPins> {
        let key = key.get();
        self.shard(key).lock().get(&key).map(|e| e.pins)
    }

    pub fn held(&self, key: Session) -> Option<(SessionPins, SessionExpiry)> {
        let key = key.get();
        self.shard(key).lock().get(&key).map(|entry| {
            let forgets = match entry.expires_at_micros {
                0 => SessionExpiry::Unread,
                u64::MAX => SessionExpiry::Never,
                at => SessionExpiry::At(at),
            };
            (entry.pins, forgets)
        })
    }

    /// How many keys the table holds, read from a counter without locking a shard.
    pub fn len(&self) -> usize {
        self.room.keys.load(Ordering::Relaxed)
    }

    /// Keyed decisions a full table turned away at lookup.
    pub fn turned_away(&self) -> u64 {
        self.room.turned_away.load(Ordering::Relaxed)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[cfg(test)]
#[path = "../../tests/unit/engine/sticky_sessions/tests.rs"]
mod tests;
