//! Sticky sessions: a binding's `sessions` rule and the session table it reads.
//!
//! Each session key has two *pins*: the preferred worker, then the failover. A decision carries
//! what it did with the key ([`SessionVerdict`]); the dispatch moves the pins by that alone. A
//! decision for a key with no routable pin first *claims* its worker, so concurrent first requests
//! agree on one; one that found the pin at its cap *fronts* (moves first) its worker. A key's
//! *life* runs from the read that starts its entry to the entry's end.

use std::{
    collections::hash_map,
    sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
};

use parking_lot::{Mutex, MutexGuard, RwLock};
use rustc_hash::FxHashMap;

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
    /// Whether a request the rule alone placed counts as its profile's own ([`RulePlaced`]).
    pub rule_placed: RulePlaced,
    pub sides: SessionSides,
}

/// The sides of a pair a sessions rule covers (its `sides` in a spec). The rule touches no pin of
/// a side it does not cover, unless a binding built in code leaves that side's placement to the
/// rule: a debug build stops at engine build, a release build places that side by the rule.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum SessionSides {
    /// Every side the plan has for a rule (a spec naming no side, or both): the one side under
    /// `single`, both under `pd-pair`, prefill and decode (never encode) under a plan with encode.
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
    /// Whether the rule places a request that states no key of it. No rule in this build does: a
    /// rule pins and counts a key's requests, and an issued session id is one more key source.
    #[inline]
    #[must_use]
    #[expect(
        clippy::unused_self,
        reason = "the rule's own question: a rule that placed such a request would answer it by its fields"
    )]
    pub(crate) const fn places_a_request_with_no_key(&self) -> bool {
        false
    }

    /// The first multiple of `sweep_micros` at or after `idle_ends`, or `idle_ends` with no
    /// interval or if that is `u64::MAX` (read as never) or overflows. Cold: under an interval,
    /// once a sweep at most (with a TTL and no interval, every read).
    #[cold]
    #[inline(never)]
    fn sweep_at_or_after(sweep_micros: u64, idle_ends: u64) -> u64 {
        match idle_ends.checked_next_multiple_of(sweep_micros) {
            Some(sweep) if sweep != u64::MAX => sweep,
            _ => idle_ends,
        }
    }
}

/// What a decision under a sessions rule did with its key. It travels on the pick and the lease,
/// so a dispatch moves the pins by its own decision's verdict, not by another request's read.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum SessionVerdict {
    /// The dispatch pins nothing: no rule governed the decision, the rule placed a request whose
    /// pin was at the cap on another worker at the cap, a full table had no room for the key, the
    /// all-vetoed rule picked, or a shadow decided where a live decision would claim.
    #[default]
    None,
    /// The pin was followed, or the rule placed the key: the dispatch records it by the recovery.
    Pinned,
    /// The pin was at its in-flight cap and the stages chose another worker under the cap: the
    /// decision fronts it, and the dispatch fronts the worker the request lands on.
    Respill,
    /// The key had no routable pin and the decision claimed the worker it chose. Its dispatch there
    /// confirms the claim; its dispatch elsewhere, or a refusal of every target, withdraws it.
    Claimed(WorkerId),
}

/// A [`SessionVerdict`] without a claim's worker, kept for a pair's decode side in a spare byte
/// ([`Pair::decode_verdict`]); [`Self::on`] restores it with the pair's decode. A byte, not an
/// enum: any value is valid (unknown ones read as none), so the pick's layout does not change.
///
/// [`Pair::decode_verdict`]: crate::engine::decision::Pair::decode_verdict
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

    /// A claim's worker is not kept: it is the pair's decode, that side's first target.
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
    /// A dispatch made the entry for a key the table did not hold, with no end. A decision's read
    /// finds no pin there; the first read that writes the key starts it over.
    Unread,
}

/// What [`SessionTable::claim`] did for a decision that found no routable pin.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Claim {
    /// The decision's worker is the claim of record; that decision's dispatch settles it.
    Made(WorkerId),
    /// No claim was written: the pins differ from those read, the worker is already a pin under
    /// one of its ids, or the key or target is empty. Names the worker to follow and the pins.
    Standing(WorkerId, SessionPins),
    /// A full table does not hold the key: nothing is recorded and the placement stays.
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

/// What the claim of record replaced ([`Entry::tie`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum ClaimTie {
    /// No earlier claim, or one no longer tracked: a later write fronted or appended a pin.
    #[default]
    None,
    /// An unconfirmed claim of any decision.
    Replaced,
    /// The same lease's unconfirmed first claim, on the key's other pin. Only dating writes it.
    #[cfg_attr(
        not(any(test, feature = "in-process")),
        expect(dead_code, reason = "the dating of a claim alone writes it")
    )]
    Own,
    /// The lease's dispatch on its decode call's worker withdrew its first claim (`leased` keeps
    /// it): a request that followed it and is sent there puts it back as the first pin.
    WithdrawnReturnsToFirstPin,
    /// As [`Self::WithdrawnReturnsToFirstPin`], put back as the second pin.
    WithdrawnReturnsToSecondPin,
}

#[derive(Clone, Copy, Debug, Default)]
struct Entry {
    pins: SessionPins,
    /// Expiry on the decision clock: the rule's first sweep at or after the end of the idle time,
    /// or an end another interval wrote less than one interval past it; `u64::MAX` with no TTL;
    /// `0` in an entry a dispatch made, until a read that writes the key starts it over.
    expires_at_micros: u64,
    /// The newest decision instant that set expiry and recovery; for an entry a gateway's stated
    /// pin made, until a decision reads it, the instant of the last request stated for the key.
    touched_at_micros: u64,
    recovery: Recovery,
    /// The pin a claim wrote before its dispatch, `WorkerId(0)` if none. Any dispatch of this life
    /// to it confirms it; unconfirmed, the claiming decision's dispatch elsewhere or its release
    /// ([`SessionTable::move_claim`]) withdraws it, no other dispatch elsewhere does.
    claim: WorkerId,
    /// The id the claim's lease names (the id its decision read); differs from `claim` if the
    /// worker was registered again. Under `ClaimTie::WithdrawnReturnsTo*Pin`: the withdrawn worker.
    leased: WorkerId,
    /// The low 32 bits of the claim's lease instant, telling a later claim on the same worker apart
    /// ([`Entry::reached_by`]); two such claims a multiple of 2^32 microseconds apart read as one.
    claimed_at: u32,
    /// The oldest instant a decision that read this life sends its calls under; never rises within
    /// a life. A dispatch, move or decode call dated earlier is dropped ([`Entry::predates_life`]).
    /// `0`: no date (an entry a claim, dispatch or stated pin made, or a reader with no instant).
    oldest_reader_micros: u64,
    /// What the claim of record replaced. Beside its lease's unconfirmed first claim
    /// ([`ClaimTie::Own`]), the lease's dispatch on one of the two may withdraw the other; after
    /// the first claim's withdrawal it keeps that slot until a write fronts or appends a pin or the
    /// pin is put back. One byte of the slot's padding.
    tie: ClaimTie,
    /// Whether another call may have read this life where the dates cannot show it; such a life
    /// gives no room back ([`Entry::gives_room_back`]). One byte of the slot's padding.
    hidden_reader: bool,
}

impl Entry {
    fn touch(&mut self, now_micros: u64, rule: &SessionRule) {
        if now_micros < self.touched_at_micros {
            // Older than the newest reader: only recorded as a reader; expiry stays.
            self.read_behind(now_micros);
            return;
        }
        match rule.ttl_micros {
            Some(ttl) => {
                let idle_ends = now_micros.saturating_add(ttl);
                // An end in [idle_ends, idle_ends + interval) is kept, whichever rule or spec
                // wrote it, and no division runs; otherwise this rule's sweep replaces it.
                let ahead = self.expires_at_micros.checked_sub(idle_ends);
                if ahead.is_none_or(|ahead| ahead >= rule.sweep_micros) {
                    self.expires_at_micros =
                        SessionRule::sweep_at_or_after(rule.sweep_micros, idle_ends);
                }
            }
            None => {
                // A second read at one instant leaves the same dates, so the life records it.
                if self.touched_at_micros == now_micros {
                    self.hidden_reader = true;
                }
                self.expires_at_micros = u64::MAX;
            }
        }
        self.touched_at_micros = now_micros;
        self.recovery = rule.recovery;
    }

    /// `SessionTable::restored` on this entry: `read` is the stated request's instant, `ends` its
    /// expiry. Returns whether the key holds `worker` after.
    #[cfg(feature = "controller")]
    fn restored(&mut self, worker: WorkerId, read: u64, ends: u64, now_micros: u64) -> bool {
        let unexpired = self.expires_at_micros > now_micros;
        // An end of `0` (a dispatch made the entry) has not passed: a claim there is kept.
        let claimed = self.claim != WorkerId(0) && (unexpired || self.expires_at_micros == 0);
        // Read or stated no earlier than this pin; at clock start (both `0`) the later end wins.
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
            // Its readers leave no date: the entry gives no room back.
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

    /// Writes `worker` as the claim of record, joined to the pins by the recovery, under lease id
    /// `leased` issued at `at`. Returns the unconfirmed claim it replaced (lease id, date).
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
        // The low 32 bits: the map's slot keeps its size.
        self.claimed_at = at as u32;
        replaced
    }

    /// Whether a call of the lease naming `leased`, issued at `at`, reaches the current claim;
    /// `at == 0` matches by `leased` alone.
    fn reached_by(&self, leased: WorkerId, at: u64) -> bool {
        self.claim != WorkerId(0)
            && self.leased == leased
            && (at == 0 || self.claimed_at == at as u32)
    }

    /// If `leased` and `at` reach the current claim: re-dates it to `issued` (`0` keeps the date)
    /// and sets [`ClaimTie::Own`] if it replaced an unconfirmed claim that `own` says was this
    /// lease's first, on `first`, the key's other pin; else `tie` becomes `None`.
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

    /// A claim's new entry: the end, recovery and newest reader a read at `at` under `rule` writes,
    /// so the pin lasts an idle time. No oldest reader's date: calls are taken as they come.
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

    /// A read at `date` behind the newest reader. With no reader's date or a `date` of `0` the
    /// dates cannot show it, so it marks `hidden_reader`. Branch-free: the renewing read's path.
    fn read_behind(&mut self, date: u64) {
        self.hidden_reader |= self.oldest_reader_micros == 0 || date == 0;
        self.read_under(date);
    }

    /// The entry stays after a withdrawn claim no worker replaced. With no reader's date the dates
    /// say nothing of earlier readers, so it marks `hidden_reader`: no later call gives its room
    /// back.
    fn outlasts_its_claim(&mut self) {
        self.hidden_reader |= self.oldest_reader_micros == 0;
    }

    /// Whether a call dated `at` is an older life's: dated before the oldest reader's date. Never
    /// for `at == 0` or in an entry with no reader's date.
    fn predates_life(&self, at: u64) -> bool {
        at != 0 && at < self.oldest_reader_micros
    }

    fn leased_on(&self, id: WorkerId) -> bool {
        self.claim != WorkerId(0) && self.leased == id
    }

    /// The id a dispatch on `id` is looked up by: the claim if its lease names `id`, else `id`.
    fn of_record(&self, id: WorkerId) -> WorkerId {
        if self.leased_on(id) {
            self.claim
        } else {
            id
        }
    }

    /// A pin, no claim and nothing tied: a dispatch on one of its pins that is not a respill
    /// writes nothing.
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

    /// The key was served on `worker`. The preferred pin, or the failover under any verdict but a
    /// respill, leaves the pins; a respill fronts the worker; else it joins by the recovery.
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

    /// A move at the cap onto `target`, the worker's current id.
    fn moved(&mut self, target: WorkerId) {
        // Onto the pin that stayed after a first claim's withdrawal: a late request on the
        // withdrawn pin now joins behind it, as after the respill's own dispatch.
        if self.tie == ClaimTie::WithdrawnReturnsToFirstPin && self.pins[0] == target {
            self.tie = ClaimTie::WithdrawnReturnsToSecondPin;
        }
        // Onto the leading pin nothing is written, but the move ends a tie of two claims.
        if self.pins[0] == target && matches!(self.tie, ClaimTie::Replaced | ClaimTie::Own) {
            self.tie = ClaimTie::None;
        }
        self.front(target);
    }

    /// [`SessionTable::dispatched`] for a key whose `tie` is set; `named` is the id looked up by,
    /// `target` its current id. Cold: other keys pay one test.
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
                // A decode call's claim beside its lease's first claim, both unconfirmed.
                let dated = self.dated_at(at);
                if claimed_here {
                    // The lease's own dispatch (no instant, or dated alike in the low 32 bits)
                    // withdraws the first claim. Another request's only confirms the call's.
                    if at == 0 || dated {
                        self.tie = ClaimTie::None;
                        let target_slot = self.pins.iter().position(|pin| *pin == target);
                        let first = target_slot.map_or(WorkerId(0), |slot| self.pins[1 - slot]);
                        if first != WorkerId(0) {
                            self.withdraw(first);
                            // Kept for a request that followed the withdrawn pin.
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
                    // The lease went to its first claim, by that claim's verdict: the call's goes.
                    let pin = std::mem::replace(&mut self.claim, WorkerId(0));
                    self.withdraw(pin);
                    self.tie = ClaimTie::None;
                } else {
                    self.tie = ClaimTie::None;
                }
            }
            ClaimTie::WithdrawnReturnsToFirstPin | ClaimTie::WithdrawnReturnsToSecondPin => {
                // A follower of the withdrawn pin puts it back in its slot; a respill onto the
                // pin that stayed moves that slot behind it.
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

    /// A rename's step for this key: pins and claim take the ids `current_id` gives, and two pins
    /// of one worker become one. If the key also held the claim's worker under another id, the
    /// claim mark goes: it is a plain pin, and a dispatch elsewhere withdraws nothing.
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
        // A withdrawn first claim takes its current id; if that leads the pins, nothing is owed.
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

    /// Unpins `workers`; `false` if it removed the key's last pin (a key that held none stays). An
    /// entry no read began that loses a pin marks `hidden_reader`: followers left no date.
    fn unpin(&mut self, workers: &[WorkerId]) -> bool {
        let before = self.pins;
        let had_pin = self.pins[0] != WorkerId(0);
        // No putting back once the withdrawn worker or the pin that stayed is removed.
        if matches!(
            self.tie,
            ClaimTie::WithdrawnReturnsToFirstPin | ClaimTie::WithdrawnReturnsToSecondPin
        ) && (workers.contains(&self.leased) || workers.contains(&self.pins[0]))
        {
            self.tie = ClaimTie::None;
        }
        if workers.contains(&self.pins[1]) {
            self.pins[1] = WorkerId(0);
        }
        if workers.contains(&self.pins[0]) {
            self.pins = [self.pins[1], WorkerId(0)];
        }
        self.hidden_reader |= self.pins != before && self.oldest_reader_micros == 0;
        !had_pin || self.pins[0] != WorkerId(0)
    }

    fn read_again(&mut self) {
        self.hidden_reader = true;
    }

    /// Whether the call at `at` gives the key's room back: not `hidden_reader`, no pin, claim or
    /// end, `at != 0`, the newest reader at `at`, and either the oldest at `at` with `past()` (no
    /// life begun behind its read) or no reader's date. A life another call read stays.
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

/// Four shards per core, rounded up to a power of two: different keys seldom share a lock.
pub(crate) fn shards_for_this_host() -> usize {
    let cores = std::thread::available_parallelism().map_or(1, usize::from);
    cores.saturating_mul(4).next_power_of_two()
}

/// Own cache lines: a decision in the next shard writes neither its lock nor its map's header.
#[derive(Debug, Default)]
#[repr(align(128))]
struct Shard(Mutex<FxHashMap<u64, Entry>>, LastReplaced);

/// The claim last replaced in this shard (key, lease id, date): an entry keeps only its current
/// claim, so dating a decode call's claim reads here what it replaced. Under the shard's mutex.
#[derive(Debug, Default)]
struct LastReplaced {
    key: AtomicU64,
    leased: AtomicU64,
    at: AtomicU64,
}

fn empty_shards(count: usize) -> Box<[Shard]> {
    (0..count).map(|_| Shard::default()).collect()
}

/// The most keys a table holds; a new key's request then gets no pin until keys leave.
const KEYS: usize = 4_194_304;

/// Key count, give-back instant and full-table refusals, on their own cache lines: a held key's
/// decision reads none of them.
#[derive(Debug, Default)]
#[repr(align(128))]
struct Room {
    keys: AtomicUsize,
    /// The newest instant at or before which a key's life may have begun unseen by a decision
    /// under way: the newest read dated on a key a walk removed, or one a full table refused. A
    /// call at or before it frees no room of a life a read began ([`SessionTable::gives_back`]).
    instant: AtomicU64,
    /// Keyed decisions a full table turned away at [`SessionTable::lookup`].
    turned_away: AtomicU64,
}

/// How long a worker that left keeps its pins where no rule sets a TTL: a rule's default TTL.
pub(crate) const ABSENT_WORKER_PIN_TTL_MICROS: u64 = 14_400 * 1_000_000;

/// The most absent workers kept ([`SessionTable::left`]); past it the first to leave is forgotten.
pub(crate) const ABSENT_WORKERS: usize = 4_096;

/// The most old worker ids kept ([`SessionTable::rename_worker`]); at the bound the map is cleared.
pub(crate) const RENAMED_WORKERS: usize = 4_096;

/// The session table: each key's pins, expired on the decision clock.
///
/// A decision on a key takes its shard's mutex. A read of the pins can write (renew the idle
/// time, date the oldest reader, restart an expired key), so it is a mutex, not a read lock.
#[derive(Debug)]
pub struct SessionTable {
    /// A power of two of shards, picked by the key's bits above the low 32 ([`Self::shard`]).
    shards: Box<[Shard]>,
    /// Counted before an entry is made, uncounted after removal, under the shard.
    room: Room,
    /// The decision clock at the next sweep, of idle keys or a leave; `u64::MAX` if none is owed.
    next_sweep_micros: AtomicU64,
    /// Next pass over idle keys; a leave's sweep skips them until then. `u64::MAX`: no rule sweeps.
    next_pass_micros: AtomicU64,
    /// The shortest interval among the rules of the last spec that had one, so no rule's interval
    /// delays another's expiry; `0` never sweeps.
    sweep_micros: AtomicU64,
    /// Workers that left, in order, each with its forget instant (`0` until a sweep stamps it).
    /// Lock order: the host's membership lock, this, a shard's; never this under a shard's.
    absent: Mutex<Vec<(WorkerId, u64)>>,
    absence_micros: AtomicU64,
    /// Old worker ids, each with its worker's current id ([`Self::rename_worker`]). Read under a
    /// shard's mutex ([`Self::current_id`]); written with no shard held.
    renamed: RwLock<FxHashMap<WorkerId, WorkerId>>,
    /// `renamed`'s length, read before its lock so a table that renamed no worker skips it.
    renamed_len: AtomicUsize,
    /// Set for good by the first [`Self::sweep_due`]; until then reads sweep when one is due and
    /// `absent` is free ([`Self::sweep_where_free`]).
    swept_by_pass: AtomicBool,
}

impl SessionTable {
    /// `sweep_micros`: the shortest interval among the rules using the table, `0` when none sweeps.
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

    /// A new spec's times; keys stay. A changed interval makes a pass due now; `0` keeps the old.
    /// Under `absent`'s lock, which a sweep holds until it stores its instants: no mixed intervals.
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
        // A power of two of shards, so the mask names one of them.
        &self.shards[(key >> 32) as usize & (self.shards.len() - 1)]
    }

    /// Records the claim `key`'s newest claim replaced, under the shard's mutex. Cold: rare.
    #[cold]
    #[inline(never)]
    fn record_replaced(&self, key: u64, (leased, at): (WorkerId, u32)) {
        let last = self.last_replaced(key);
        last.key.store(key, Ordering::Relaxed);
        last.leased.store(leased.0, Ordering::Relaxed);
        last.at.store(u64::from(at), Ordering::Relaxed);
    }

    /// `key`'s entry, made if new and the table has room; `None` when a full table does not hold
    /// the key (nothing is recorded). Racing writers on different shards may each take the last
    /// room: at most one key per shard past [`KEYS`]. Always inlined: on every keyed decision.
    #[inline(always)]
    fn slot<'a>(&self, shard: &'a mut FxHashMap<u64, Entry>, key: u64) -> Option<&'a mut Entry> {
        self.slot_or_make(shard, key, Entry::default)
    }

    /// [`Self::slot`] with `make` making a new key's entry, called only when there is room.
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
                // A full table refuses on a load alone; a key that enters adds once, no retry.
                if self.room.keys.load(Ordering::Relaxed) >= KEYS {
                    return None;
                }
                self.room.keys.fetch_add(1, Ordering::Relaxed);
                Some(free.insert(make()))
            }
        }
    }

    /// Records a keyed decision turned away by a full table at `now_micros`.
    /// Increments [`Room::turned_away`] when `count` is true. Cold: rare.
    #[cold]
    #[inline(never)]
    fn note_full(&self, now_micros: u64, count: bool) {
        if count {
            self.room.turned_away.fetch_add(1, Ordering::Relaxed);
        }
        // No row records this read: a life begun later at this instant is another's.
        if self.room.instant.load(Ordering::Relaxed) < now_micros {
            self.room.instant.fetch_max(now_micros, Ordering::Relaxed);
        }
    }

    /// `key`'s pins for a decision at `now_micros`, renewing the key unless the decision is older
    /// than its newest reader. A new or expired key (restarted here; the sweep only reclaims) and
    /// one a full table refuses have none. Without a host pass, first sweeps if due and `absent` is
    /// free. Always inlined: a second caller would push it out of line.
    #[inline(always)]
    pub(crate) fn lookup(&self, key: Session, now_micros: u64, rule: &SessionRule) -> SessionPins {
        let mut counted = false;
        self.lookup_once(key, now_micros, rule, &mut counted)
    }

    /// [`Self::lookup`], counting a full-table refusal in [`Room::turned_away`] only while
    /// `*counted` is `false`, then marking it `true`. Always updates [`Room::instant`].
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
            // Past its end (or end 0): the key starts over, this decision its first reader.
            *entry = Entry::started_by_read(now_micros);
        }
        entry.touch(now_micros, rule);
        entry.pins
    }

    /// For a decision that found no routable pin: claims `target` by the recovery, dated `at`. No
    /// claim ([`Claim::Standing`]) if the pins differ from `seen` after any pending rename step, or
    /// the worker is a pin already: a mark there would let this decision's dispatch elsewhere
    /// withdraw a served pin. Pin and claim take the current id; lease and answer the id read. The
    /// call is a read: it lowers the oldest reader's date to `at` (unless `0`), and an entry it
    /// makes takes `rule`'s end at `at`. Always inlined: a second caller would push it out of line.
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
        // A zero date would let every older call through. An entry this call made keeps no date:
        // a request that read the key's earlier entry may still send.
        if at != 0 {
            entry.read_under(at);
        }
        // Moved pins take a pending rename step whatever the target: the answer names a pin.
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
            // The call read a life its decision did not.
            entry.read_again();
            return Claim::Standing(owner, entry.pins);
        }
        if let Some(replaced) = entry.claimed(current, target, at) {
            self.record_replaced(key, replaced);
        }
        Claim::Made(target)
    }

    /// A decision found `key`'s pin at its cap and chose `target`: fronts it now, so the next
    /// request follows before this dispatch. No claim; nothing takes it back; no entry is made.
    /// Dated `at` before the oldest reader's date it writes nothing; `0` moves in any life.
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

    /// The decision that claimed `claimed` goes elsewhere: its pair formed on prefill `target`, or
    /// `target` is empty (no pair, a failed dispatch, a late decision). If its claim is current
    /// ([`Entry::reached_by`] with `at`), it is withdrawn and, unless `target` is empty or a pin,
    /// `target` is claimed as [`Self::claim`] writes one (`Claimed`); else `Pinned`. An empty
    /// `target` may give the key's room back ([`Self::gives_back`]). Writes no reader's date.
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

    /// The decision at `now_micros` read `key` and named no worker. If it read no pin and
    /// [`Self::gives_back`] allows, the key gives its room back; one that read a pin takes no lock.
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

    /// Lowers the key count by the `removed` keys `shard` dropped; its keys left are still counted.
    fn uncount(&self, removed: usize, shard: &FxHashMap<u64, Entry>) {
        let counted = self.room.keys.fetch_sub(removed, Ordering::Relaxed);
        debug_assert!(
            counted >= removed + shard.len(),
            "the key count is never below the keys held"
        );
    }

    /// [`Entry::gives_room_back`], where `past` is whether `at` is after [`Room::instant`]. Asked
    /// under the key's shard mutex, so a walk of that shard is seen after its store.
    fn gives_back(&self, entry: &Entry, at: u64) -> bool {
        entry.gives_room_back(at, || at > self.room.instant.load(Ordering::Relaxed))
    }

    /// A decode call read `key` at `at` under its pair's lease issued at `issued`, a reader's date
    /// for the life. Its claim (`claimed`), if current, is dated by it and may be tied to a first
    /// claim on `first` it replaced ([`Entry::dated`]). Nothing is written if the life began after
    /// `at`; with `issued == 0` only the tie. No key, or `issued == 0` with no tie, takes no lock.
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
                // Was the replaced claim the lease's first (by id, and date unless `issued` is
                // 0)? Once another key of the shard replaced one, `LastReplaced` no longer says.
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

    /// `key`'s dispatch went to `target` under `verdict`. It confirms a claim on `target`; the
    /// claiming decision's dispatch elsewhere ([`Entry::reached_by`] with `at`) withdraws it; then
    /// [`Entry::served`]. An old id counts as the worker's current one. Dated before the oldest
    /// reader's date it writes nothing ([`Entry::predates_life`]); a missing entry is made if room.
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

    /// A worker left: its pins stay, unroutable while no row holds its id, until the absence time
    /// passes from the next sweep; back before then, it keeps them ([`Self::returned`]). An empty
    /// table files nothing. At [`ABSENT_WORKERS`] the first to leave is forgotten now.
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
            self.drop_pins(&[first]);
        }
    }

    /// A worker joined under `worker`: if that id had left, its absence ends and its pins stay.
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

    /// `old`'s pins become `new`'s (a worker registered again), in one walk. An unconfirmed claim
    /// keeps its lease's id, so its decision's dispatch on `old` still confirms it.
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

    /// `old`, and every id mapped to `old`, now map to `new`; `new` itself maps to nothing.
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

    /// `target` if it is a pin as written (the write adds no pin) or no worker was renamed, else
    /// its current id. Each write of a worker id asks, under the shard: it may have been renamed.
    #[inline]
    fn current_id(&self, entry: &mut Entry, target: WorkerId) -> WorkerId {
        if !entry.holds(target) && self.renamed_len.load(Ordering::Relaxed) != 0 {
            self.follow_renames(entry, target)
        } else {
            target
        }
    }

    /// `target`'s current id, after the rename step on `entry` ([`Entry::follow`]): a rename maps
    /// ids before it walks, so an entry not yet walked may hold old ids. Cold: rarely asked.
    #[cold]
    #[inline(never)]
    fn follow_renames(&self, entry: &mut Entry, target: WorkerId) -> WorkerId {
        let renamed = self.renamed.read();
        let current_id = |id: WorkerId| renamed.get(&id).copied().unwrap_or(id);
        entry.follow(current_id);
        current_id(target)
    }

    /// Removes `workers` from the absent list and every key in one walk: a key whose preferred
    /// worker goes keeps its failover as preferred, and one that loses its last pin leaves.
    pub(crate) fn forget_workers(&self, workers: &[WorkerId]) {
        // No pin names the empty id: a list of it alone walks nothing.
        if workers.iter().all(|&worker| worker == WorkerId(0)) {
            return;
        }
        self.absent.lock().retain(|(id, _)| !workers.contains(id));
        self.drop_pins(workers);
    }

    fn drop_pins(&self, workers: &[WorkerId]) {
        for shard in &self.shards {
            self.retain(shard, |entry| entry.unpin(workers));
        }
    }

    /// Keeps the entries `keep` accepts and lowers the count by the rest. A map left under a
    /// quarter full shrinks to twice its keys.
    fn retain(&self, shard: &Shard, mut keep: impl FnMut(&mut Entry) -> bool) {
        let mut keys = shard.0.lock();
        let before = keys.len();
        // The newest read that dated a key this walk removes.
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

    /// The due sweep, for a host with its own timer; waits for the lock and reads what is due under
    /// it. After the first call reads never sweep, so keep calling it: expired keys stay (as no
    /// pins) until the next call, and a leave's absence is timed from that call.
    pub fn sweep_due(&self, now_micros: u64) {
        if !self.swept_by_pass.load(Ordering::Relaxed) {
            self.swept_by_pass.store(true, Ordering::Relaxed);
        }
        if now_micros < self.next_sweep_micros.load(Ordering::Relaxed) {
            return;
        }
        self.sweep(self.absent.lock(), now_micros);
    }

    /// A table that owes no sweep never walks. Always inlined: one compare on the pin's path.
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

    /// Never waits: sweeps only if `absent` is free and the instant and interval `read` still match
    /// under it. Otherwise another sweep took the turn, or a leave or new times moved it.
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

    /// Under `absent`'s lock, which leaves and new times also take: stamps new leaves, forgets
    /// ended absences and, if the idle pass is due, expired keys; one walk, none if none is owed.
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
        for shard in &self.shards {
            self.retain(shard, |entry| {
                let stays = !idle || entry.expires_at_micros > now_micros;
                stays && entry.unpin(&ended)
            });
        }
        drop(walk_lock);
    }

    /// The pins a decision at `now_micros` would find, writing nothing (no renewal, no sweep).
    pub(crate) fn pins_at(&self, key: Session, now_micros: u64) -> SessionPins {
        let key = key.get();
        match self.shard(key).lock().get(&key) {
            Some(entry) if entry.expires_at_micros > now_micros => entry.pins,
            _ => [WorkerId(0); 2],
        }
    }

    /// For an operator: [`Self::pins_at`] and microseconds since a decision last read the key (or
    /// its gateway last stated it; at most the clock's age). `None` with no current pin.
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

    /// A gateway states `key`'s requests went to `worker`, the last `idle_micros` ago. Unless the
    /// key has an unexpired claim (an end of `0` never passes), or the current entry was begun by a
    /// decision or read or stated no earlier, the key holds `worker` as its one pin, ending by the
    /// TTL and interval from that request; if held already, only its dates move (its end only
    /// forward). A written entry has no reader's date and is `hidden_reader`. Returns whether the
    /// key then holds `worker` (none past its end).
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
        // The worker may have been registered again since the caller checked its id.
        let worker = self.current_id(entry, worker);
        entry.restored(worker, read, ends, now_micros)
    }

    /// For a decision that follows a pin: an unexpired key with a pin renews as at
    /// [`Self::lookup`]; any other reads as none, unwritten. No sweep ([`Self::sweep_owed`]).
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

    /// The pins of a settled key ([`Entry::settled`]), else none; no write, no clock read (an
    /// expired key is refused by [`Self::renew_followed`]). Its dispatch: [`Self::followed_sent`].
    #[cfg(feature = "in-process")]
    pub(crate) fn pins_settled(&self, key: Session) -> SessionPins {
        let key = key.get();
        match self.shard(key).lock().get(&key) {
            Some(entry) if entry.settled() => entry.pins,
            _ => [WorkerId(0); 2],
        }
    }

    /// Renews as [`Self::pins_renewed`] does; `false`, unwritten, if the key expired or is no
    /// longer settled with the pins `seen`.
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

    /// The dispatch of a request that followed a pin with no lease: a `Pinned` dispatch dated
    /// `at`. If a claim replaced that pin since, the worker rejoins the pins by the recovery.
    #[cfg(feature = "in-process")]
    pub(crate) fn followed_sent(&self, key: Session, worker: WorkerId, at: u64) {
        self.dispatched(key, SessionVerdict::Pinned, worker, at);
    }

    /// The sweep a renewing read owes without a host pass, run with no shard lock held. Always
    /// inlined: one compare on a followed pin's path.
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

    /// By the count: no shard is locked.
    pub fn len(&self) -> usize {
        self.room.keys.load(Ordering::Relaxed)
    }

    /// Keyed decisions a full table turned away at lookup. No shard is locked.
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
